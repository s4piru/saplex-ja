"""Frame-budget simulation of the Japanese agent stream (design-plan Appendix D, docs/reports/M0-07-density.md).

Timing is SYNTHETIC: each mora lasts 1/rate s with +-15% jitter; a comma adds 0.15 to 0.35 s, a full stop 0.35 to
0.6 s. The script estimates token density and the planner's behavior only. Task M1-06 replaces the synthetic timing
with real TTS alignments.

Usage:  python scripts/density_sim.py <tokenizer dir> tests/fixtures/sentences_ja.txt
        <tokenizer dir> holds vocab.json and merges.txt of Qwen/Qwen3-Omni-30B-A3B-Instruct.
Needs:  pip install -e ".[text,tokenizer]"
"""

import random
import sys
from collections import Counter
from pathlib import Path

from saplex.stream import PMAX, Spec, build_agent_turn, plan_groups, planner_stats, replay, to_arrays
from saplex.text.kana import count_morae
from saplex.text.segment import analyse, candidates

FRAME = 0.08  # seconds
FIRST = 10  # the frame the first token of every sentence wants; SE and EPAD come before it
RATES = (6.5, 7.5, 8.5, 9.5)  # morae per second
SEED = 0
SPEC = Spec.from_first_id()
COMMAS, STOPS = set("、,"), set("。？！?!")
# The pre-tokenizer pattern of transformers 5.12.1, models/qwen2/tokenization_qwen2.py.
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
HEADER = (
    "| Rate (morae per second) | Groups per second | Tokens per group | Tokens late by 0 / 1 / 2 frames "
    "| Advance (median / p90 / p99 / max, frames) | Bunsetsu boundaries dropped | Morpheme boundaries used "
    "| Gaps above 13 frames (SS ... SE / chained pauses) | Sentences rejected | Most common pause range |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)


def load_tokenizer(directory):
    """The Qwen tokenizer as transformers builds it from vocab.json and merges.txt in `directory`, without the
    added special tokens (plain text gets the same ids and char offsets with or without them)."""
    from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers  # the `tokenizer` extra
    from tokenizers.models import BPE

    tokenizer = Tokenizer(BPE.from_file(str(directory / "vocab.json"), str(directory / "merges.txt")))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return tokenizer


def mora_count(morph):
    """Morae it takes to say the morpheme: at least one if it is spoken, none for punctuation."""
    return max(1, count_morae(morph.reading)) if morph.reading else 0


def char_onsets(text, morphs, rate, rng):
    """Synthetic onset time in seconds of every char of `text`; one more entry at the end holds the duration."""
    onsets, t = [], 0.0
    for m in morphs:
        onsets += [t] * (m.start - len(onsets))  # a blank the tagger dropped starts with the morpheme after it
        morae = mora_count(m)
        if morae:
            duration = sum(rng.uniform(0.85, 1.15) / rate for _ in range(morae))
        elif m.surface in COMMAS:
            duration = rng.uniform(0.15, 0.35)
        elif m.surface in STOPS:
            duration = rng.uniform(0.35, 0.6)
        else:
            duration = 0.0
        chars = m.end - m.start
        onsets += [t + duration * j / chars for j in range(chars)]
        t += duration
    return onsets + [t] * (len(text) + 1 - len(onsets))


def density(token_spans, lines):
    """(tokens, morae, chars) of `lines`. token_spans(text): the (start, end) char span of every token of `text`."""
    tokens = sum(len(token_spans(text)) for text in lines)
    morae = sum(mora_count(m) for text in lines for m in analyse(text))
    return tokens, morae, sum(len(text) for text in lines)


def simulate(token_spans, lines, rate, rng):
    """Plan every line as one agent turn spoken at `rate` morae per second, with durations drawn from `rng`.
    Returns the counts behind one row of the table of Appendix D. Every key but "rejected" covers the planned
    lines only; "pauses" is {m: gaps declared as pause_m}, with m = 13 for a gap of more than 13 frames."""
    real_all, starts_all, firsts_all = [], [], []
    seconds = rejected = tier1 = tier1_dropped = tier2_used = ss_se = chained = 0
    pauses = Counter()
    for text in lines:
        morphs, spans = analyse(text), token_spans(text)
        onsets = char_onsets(text, morphs, rate, rng)
        real = [round(onsets[start] / FRAME) + FIRST for start, _ in spans]
        cand = candidates(spans, morphs)
        after_punctuation = {m.end for m in morphs if not m.reading}
        silence = [start in after_punctuation for start, _ in spans]  # every punctuation mark counts as a silence
        starts, firsts, _ = plan_groups(real, cand, silence)
        if starts is None:
            rejected += 1
            continue
        rows, _ = build_agent_turn(list(range(len(spans))), real, cand, silence, SPEC)
        assert not replay(*to_arrays(rows, rows[-1][0] + 1, SPEC), SPEC)
        for g in range(1, len(starts)):
            gap = firsts[g] - (firsts[g - 1] + starts[g] - starts[g - 1])
            pauses[min(gap - 1, PMAX + 1)] += 1
            if gap > PMAX + 1:
                ss_se += silence[starts[g]]
                chained += not silence[starts[g]]
        tier1 += sum(tier == 1 for tier in cand.values())
        tier1_dropped += sum(tier == 1 for i, tier in cand.items() if i not in starts)
        tier2_used += sum(cand[i] == 2 for i in starts[1:])
        seconds += onsets[-1]
        # One pool for planner_stats: this plan follows the plans before it, shifted so that its first wanted
        # frame is the largest wanted frame so far (docs/logs/M0-03.md).
        shift = max(real_all, default=real[0]) - real[0]
        starts_all += [i + len(real_all) for i in starts]
        firsts_all += [f + shift for f in firsts]
        real_all += [f + shift for f in real]
    return {
        "rejected": rejected,
        "seconds": seconds,
        "tokens": len(real_all),
        "groups": len(starts_all),
        **planner_stats(real_all, starts_all, firsts_all),
        "tier1": tier1,
        "tier1_dropped": tier1_dropped,
        "tier2_used": tier2_used,
        "pauses": pauses,
        "ss_se": ss_se,
        "chained": chained,
    }


def table_row(rate, s, sentences):
    """One row of the table of Appendix D: `s` is what simulate() returned for `sentences` lines at `rate`."""
    late = " / ".join(f"{100 * s['late'][k] / s['tokens']:.2f}%" for k in (0, 1, 2))
    advance = " / ".join(str(s["advance"][k]) for k in ("p50", "p90", "p99", "max"))
    common = [m for m, _ in s["pauses"].most_common(5)]
    return (
        f"| {rate} | {s['groups'] / s['seconds']:.2f} | {s['tokens'] / s['groups']:.2f} | {late} | {advance} "
        f"| {100 * s['tier1_dropped'] / s['tier1']:.1f}% ({s['tier1_dropped']}/{s['tier1']}) | {s['tier2_used']} "
        f"| {s['ss_se']} / {s['chained']} (of {sum(s['pauses'].values())}) | {s['rejected']}/{sentences} "
        f"| {min(common)} to {max(common)} |"
    )


def report(token_spans, lines):
    """The density line and the table of Appendix D for `lines`, as Markdown."""
    tokens, morae, chars = density(token_spans, lines)
    rows = [table_row(rate, simulate(token_spans, lines, rate, random.Random(SEED)), len(lines)) for rate in RATES]
    return "\n".join(
        [
            f"{len(lines)} sentences, {tokens} tokens, {morae} morae, {chars} characters: "
            f"{tokens / morae:.3f} tokens per mora, {tokens / chars:.3f} tokens per character",
            "",
            HEADER,
            *rows,
        ]
    )


if __name__ == "__main__":
    tokenizer = load_tokenizer(Path(sys.argv[1]))
    sentences = [line.strip() for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(report(lambda text: tokenizer.encode(text).offsets, sentences))
