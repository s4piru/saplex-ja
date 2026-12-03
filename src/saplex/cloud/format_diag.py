"""Format diagnosis on the released model (task M0-11): what the streams of the authors' sessions show.

A session of the authors' engine leaves `stream.json`: per frame the token fed back (`fed`), the token sampled
(`sampled`) and the kind of the frame (`kinds`): `content` for a word piece, `pause`, `ss`, `se`, `pad`, and `pend`
for a forced frame. The tabulations read `kinds`; a turn is an SE with the word pieces up to the next SS.
`tabulate` is step 1 of the task for one session. `align` is step 2: the agent audio is force-aligned, every turn is
built again by `saplex.stream.build_agent_turn` from its tokens and the times of its words, and the first tokens of
the groups are compared. numpy, torch, transformers and qwen_asr are imported inside the functions that need them:
`levels` runs where numpy is, `load` only in the job.
"""

import json
import re
import tempfile
import time
import unicodedata
from collections import Counter
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

from saplex import locks
from saplex.cloud import volume
from saplex.cloud.japanese import share, table
from saplex.stream import IGNORE, build_agent_turn, replay

ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
THINKER = "Qwen/Qwen3-Omni-30B-A3B-Instruct"  # its tokenizer spells the word pieces of a stream
SILENCE = (948, 243, 1178, 546, 1736, 1030, 1978, 2008)  # the codes of a silent frame (the authors' `voice.py`)
QUIET = -60.0  # dBFS: a frame above it sounds; the talker's silence lies near -73 (docs/reports/M0-11-format.md)
SAMPLES = 1920  # of one frame at 24 kHz
SECONDS = 0.08  # of one frame
LEAD = 3  # frames from a token to its sound (spec 02, "Where the text lead is applied")
# The histograms of step 1: the key of `tabulate`, and the line above its table.
STEP_1 = {
    "pause": "The size m of every declared pause_m",
    "before_pause": "The last decision before a pause (`content`: a word piece, `pause`: a chained pause, `se`: none)",
    "before_ss": "The last decision before an SS after frame 0",
    "gaps": "Frames without a word piece between two word pieces of one turn",
    "se_to_word": "Frames from an SE to the first word piece of its turn",
    "user_end_to_se": "Frames from the end of the user's last word to the SE (`none`: no word since the SE before)",
    "token_to_sound": "Frames from the first word piece of a turn to its first sounding frame (`none`: not measurable)",
    "level": "Frames of `agent.wav` by their level in dBFS (the column -80: from -80 up to -70)",
}
STEP_2 = {
    "diff": "Built frame minus observed frame, over the tokens that head a group in both",
    "first": "Frames from the first token of a turn to the start of its word in the audio",
    "later": "The same for the other observed heads on a word start",
}
CUT = "sequence ends inside a forced run"  # what `replay` says of a session that was stopped inside a pause


def to_label_fed(stream):
    """The `stream.json` of a session as `(label, fed)` of spec 02: a forced frame and frame 0 carry no label."""
    rows = enumerate(zip(stream["sampled"], stream["kinds"], strict=True))
    return [IGNORE if t == 0 or kind == "pend" else y for t, (y, kind) in rows], stream["fed"]


def turns(kinds):
    """`(frame of the SE, frames of its word pieces)` for every turn of a stream."""
    out = []
    for t, kind in enumerate(kinds):
        if kind == "se":
            out.append((t, []))
        elif kind == "content":
            out[-1][1].append(t)
    return out


def before(kinds, kind):
    """`{kind: count}` of the last decision before every frame of the kind `kind`: forced frames are no decisions."""
    out, last = Counter(), None
    for k in kinds:
        if k == kind and last:
            out[last] += 1
        if k != "pend":
            last = k
    return out


def gaps(kinds):
    """`{frames: count}` of the frames without a word piece between two word pieces of one turn."""
    return Counter(b - a - 1 for _, words in turns(kinds) for a, b in pairwise(words) if b - a > 1)


def silences(kinds, user):
    """`(frames from the SS to the SE, words of the user in between)` for every SS after frame 0 that an SE follows.

    `user` holds `(first frame, last frame)` of every word of the user. A silence without a word of the user is one
    that the agent ended by itself.
    """
    out, ss = [], None
    for t, kind in enumerate(kinds):
        if kind == "ss":
            ss = t
        elif kind == "se" and ss:
            out.append((t - ss, sum(last >= ss and first <= t for first, last in user)))
    return out


def se_to_word(kinds):
    """`{frames: count}` from the SE of every turn to its first word piece; 2 is SE, the forced EPAD, the word."""
    return Counter(words[0] - se for se, words in turns(kinds) if words)


def user_end_to_se(kinds, user):
    """For every SE, the frames since the last frame of the last word that the user ended before it.

    None where the user ended no word since the SE before: there the agent starts by itself.
    """
    out, answered = [], None
    for se, _ in turns(kinds):
        end = max((last for _, last in user if last < se), default=None)
        out.append(None if end == answered else se - end)
        answered = end
    return out


def levels(pcm):
    """The level of every whole frame of `pcm` (samples at 24 kHz, full scale 1.0) in dBFS: the RMS of its 1,920
    samples, to a tenth and at least -120."""
    import numpy as np

    frames = np.asarray(pcm, np.float64)[: len(pcm) // SAMPLES * SAMPLES].reshape(-1, SAMPLES)
    return (10 * np.log10(np.maximum((frames**2).mean(axis=1), 1e-12))).round(1).tolist()


def token_to_sound(kinds, sound):
    """For every turn with a word piece, the frames from its first word piece to the first sounding frame after its SE.

    `sound` says of every agent frame whether it sounds. None where the turn before still sounds on the frame of the
    SE, or where nothing sounds after it.
    """
    out = []
    for se, words in turns(kinds):
        if words:
            first = next((j for j in range(se + 1, len(sound)) if sound[j]), None)
            out.append(None if sound[se] or first is None else first - words[0])
    return out


def tabulate(stream, violations, level, codes, user, spec):
    """Step 1 for one session: what its stream shows of every convention.

    `violations` is the count of the authors' own check of the stream (`meta.json`), `level` what `levels` returns
    for `agent.wav`, `codes` the talker's eight codes of every agent frame and `user` the `(first frame, last frame)`
    of the words of the user. A frame sounds if its level is above QUIET; `level` counts the frames by the 10 dB
    they lie in (-80: from -80 up to -70 dBFS), `silence_codes` those with the codes of silence.
    """
    kinds = stream["kinds"]
    declared = zip(stream["sampled"], kinds, strict=True)
    return {
        "frames": len(kinds),
        "kinds": Counter(kinds),
        "replay": [reason for _, reason in replay(*to_label_fed(stream), spec)],
        "violations": violations,
        "pause": Counter(spec.pause.index(y) for y, kind in declared if kind == "pause"),
        "before_pause": before(kinds, "pause"),
        "before_ss": before(kinds, "ss"),
        "gaps": gaps(kinds),
        "silences": silences(kinds, user),
        "se_to_word": se_to_word(kinds),
        "user_end_to_se": Counter(user_end_to_se(kinds, user)),
        "token_to_sound": Counter(token_to_sound(kinds, [db > QUIET for db in level])),
        "level": Counter(int(db // 10) * 10 for db in level),
        "quiet": sum(db <= QUIET for db in level),
        "silence_codes": sum(tuple(row) == SILENCE for row in codes),
    }


def histogram(first, rows):
    """A table with a line for every name of `rows` (`{name: {value: count}}`) and one for their sum; a column per
    value, None last."""
    rows = rows | {"all": sum(map(Counter, rows.values()), Counter())}
    values = sorted(rows["all"], key=lambda value: (value is None, value))
    head = [first, *("none" if value is None else value for value in values)]
    return table(head, [[name, *(counts.get(value, 0) for value in values)] for name, counts in rows.items()])


def render(sessions):
    """The tables of step 1 as Markdown. `sessions` maps the name of a session to what `tabulate` returned."""
    head = ["Session", "Frames", "Turns", "Word pieces", "Pauses", "Forced frames", "`replay`", "Authors' check"]
    rows = []
    for name, s in sessions.items():
        bad = [reason for reason in s["replay"] if reason != CUT]
        legal = (f"{len(bad)} violations" if bad else "legal") + (", cut in a pause" if CUT in s["replay"] else "")
        counts = (s["kinds"][kind] for kind in ("se", "content", "pause", "pend"))
        rows.append([name, s["frames"], *counts, legal, s["violations"]])
    lines = ["Sessions:", "", table(head, rows)]
    for key, title in STEP_1.items():
        lines += [f"{title}:", "", histogram("Session", {name: s[key] for name, s in sessions.items()})]
    head = ["Session", "SS ... SE silences", "With words of the user", "Without: frames from the SS to the SE"]
    rows = []
    for name, s in sessions.items():
        alone = sorted(frames for frames, words in s["silences"] if not words)
        rows.append([name, len(s["silences"]), len(s["silences"]) - len(alone), ", ".join(map(str, alone)) or "-"])
    lines += ["Silences between an SS and the next SE:", "", table(head, rows)]
    head = ["Session", "Frames of `agent.wav`", f"At or below {QUIET:.0f} dBFS", "With the codes of silence"]
    rows = [[name, sum(s["level"].values()), s["quiet"], s["silence_codes"]] for name, s in sessions.items()]
    return "\n".join([*lines, "Frames that do not sound:", "", table(head, rows)])


def clean(text):
    """`text` as the aligner reads English: what is no letter, digit or apostrophe becomes a space, U+2019 an
    apostrophe. The length stays, so an offset in one is an offset in the other."""
    keep = (ch if ch == "'" or unicodedata.category(ch)[0] in "LN" else "'" if ch == "’" else " " for ch in text)
    return "".join(keep)


def wanted(pieces, clock):
    """`(real, cand, sil_before)` of one turn for `build_agent_turn`.

    `pieces` is the cleaned text of each of its tokens and `clock` the aligned `(start, end)` seconds of each of its
    words. A token wants the frame LEAD before its sound; its sound starts as far into the time of its word as its
    first character lies in the word. What follows a word (a full stop) sounds at its end, and what stands before
    the first word at its start. The token with the first character of a word is a tier-1 candidate unless it is
    token 0, and a silence precedes it if 0.6 s lie between the two words.
    """
    spans = [m.span() for m in re.finditer(r"\S+", "".join(pieces))]
    times = dict(zip(spans, clock, strict=True))
    real, cand, sil, offset, ended = [], {}, [], 0, None
    for i, piece in enumerate(pieces):
        at = offset + len(piece) - len(piece.lstrip())  # of the first character of the token that is no space
        offset += len(piece)
        a, b = max((span for span in spans if span[0] <= at), default=spans[0])
        start, end = times[a, b]
        real.append(round((start + (end - start) * min(1, max(0, (at - a) / (b - a)))) / SECONDS) - LEAD)
        head = at == a and bool(piece.strip())
        sil.append(head and ended is not None and start - ended >= 0.6)
        if head:
            ended = end
            if i:
                cand[i] = 1
    return real, cand, sil


def heads(rows, spec):
    """`{index among the tokens of the turn: frame}` of the first token of every group in the rows
    `(frame, label, fed)` of one turn: a token that follows an EPAD."""
    out, n = {}, 0
    for (_, _, last), (t, y, x) in pairwise(rows):
        if y == x and y not in (spec.ss, spec.se, spec.pad):
            if last == spec.epad:
                out[n] = t
            n += 1
    return out


def round_trip(stream, pieces, times, spec):
    """Build every turn of a stream again from its tokens and the times of its words; compare the group heads.

    `pieces[k]` and `times[k]` are the arguments of `wanted` for turn k. Returns counts over the turns with a word:
    `turns`, `reasons` (why `build_agent_turn` built none), `observed` (group heads of the stream), `word_start`
    (those on the first token of a word), `punctuation` (those on a token without a letter or digit), `built`
    (group heads of the built turns), `both` (tokens that head a group in both), `diff`
    (`{built frame - observed frame: count}` over them), and the frames from a token to the sound of its word for
    the observed heads: `first` for the first token of a turn, `later` for the others that start a word.
    """
    label, fed = to_label_fed(stream)
    out = {name: 0 for name in ("turns", "observed", "word_start", "punctuation", "built", "both")}
    out |= {name: Counter() for name in ("reasons", "diff", "first", "later")}
    for (se, frames), text, clock in zip(turns(stream["kinds"]), pieces, times, strict=True):
        if not clock:
            continue
        real, cand, sil = wanted(text, clock)
        seen = heads([(t, label[t], fed[t]) for t in range(se, frames[-1] + 1)], spec)
        out["turns"] += 1
        out["observed"] += len(seen)
        out["word_start"] += sum(i == 0 or i in cand for i in seen)
        out["punctuation"] += sum(not text[i].strip() for i in seen)
        for i, t in seen.items():
            if i == 0 or i in cand:
                out["later" if i else "first"][real[i] + LEAD - t] += 1
        rows, why = build_agent_turn([label[t] for t in frames], real, cand, sil, spec)
        if rows is None:
            out["reasons"][why] += 1
            continue
        made = heads(rows, spec)
        out["built"] += len(made)
        out["both"] += len(seen.keys() & made.keys())
        out["diff"] += Counter(made[i] - t for i, t in seen.items() if i in made)
    return out


def verify(lock):
    """Raise unless the files that `load` reads are the ones the lock file `lock` pins: the aligner, and of the
    thinker everything but its weights (spec 01, Locks)."""
    aligner, thinker = (str(volume.snapshot(repo).relative_to(volume.MOUNT)) for repo in (ALIGNER, THINKER))
    records = {
        name: record
        for name, record in json.loads(Path(lock).read_text(encoding="utf-8")).items()
        if name.startswith(aligner) or (name.startswith(thinker) and not name.endswith(".safetensors"))
    }
    mine = Path(tempfile.mkdtemp(), "models.json")
    mine.write_text(json.dumps(records), encoding="utf-8")
    if problems := locks.verify({mine: volume.MOUNT}) if records else [f"{lock} has no record of {ALIGNER}"]:
        raise RuntimeError("\n".join(problems))


def load():
    """The aligner and the tokenizer of the thinker from the cache on the model volume, and where the aligner
    runs: on the GPU in bf16 if there is one, else on the CPU in float32."""
    import torch
    from qwen_asr import Qwen3ForcedAligner
    from transformers import AutoTokenizer

    gpu = torch.cuda.is_available()
    where = {"dtype": torch.bfloat16, "device_map": "cuda:0"} if gpu else {}
    aligner = Qwen3ForcedAligner.from_pretrained(str(volume.snapshot(ALIGNER)), **where)
    tok = AutoTokenizer.from_pretrained(str(volume.snapshot(THINKER)))
    names = {name: version(name) for name in ("torch", "transformers", "qwen-asr")}
    return aligner, tok, names | {"device": torch.cuda.get_device_name(0) if gpu else "cpu"}


def align(stream, pcm, tok, aligner, spec):
    """Step 2 for one session: `round_trip` with the times that the aligner gives the words of the agent.

    `pcm` is `agent.wav` (24 kHz) and `tok` spells the word pieces. Every turn with a word is aligned by itself, on
    the audio from its SE to the SE of the next turn. Adds to what `round_trip` returns: `words` (`[word, start,
    end]` in seconds of the session), `repaired` (the words whose start is no multiple of 80 ms: the aligner rewrote
    a time that ran backwards), `audio_s` and `align_s`.
    """
    label, _ = to_label_fed(stream)
    found = turns(stream["kinds"])
    pieces = [[clean(tok.decode([label[t]])) for t in frames] for _, frames in found]
    cuts = [se * SAMPLES for se, _ in found] + [len(pcm)]
    began, times, repaired = time.time(), [], 0
    for k, text in enumerate(pieces):
        words, audio = "".join(text).split(), (pcm[cuts[k] : cuts[k + 1]], 24000)
        items = list(aligner.align(audio=audio, text=" ".join(words), language="English")[0]) if words else []
        if [item.text for item in items] != words:
            raise RuntimeError(f"turn {k}: the aligner returned {len(items)} words for the {len(words)} it was given")
        times.append([(cuts[k] / 24000 + item.start_time, cuts[k] / 24000 + item.end_time) for item in items])
        repaired += sum(round(1000 * item.start_time) % 80 != 0 for item in items)
    seconds = time.time() - began
    spoken = [word for text in pieces for word in "".join(text).split()]
    return round_trip(stream, pieces, times, spec) | {
        "words": [[word, *clock] for word, clock in zip(spoken, sum(times, []), strict=True)],
        "repaired": repaired,
        "audio_s": len(pcm) / 24000,
        "align_s": seconds,
    }


def estimate(result, sessions):
    """The seconds of a job with `sessions` sessions, by the seconds per session of `result`; what `result` spent
    outside the aligner stays as it is."""
    spent = [session["align_s"] for session in result["sessions"].values()]
    return result["seconds"]["job"] - sum(spent) + sessions * sum(spent) / len(spent)


def render_round_trip(result, usd_per_second, whole):
    """The tables of step 2 as Markdown, for what the job returned. A run with fewer than `whole` sessions gets a
    last line with the time and the list price of a run with all of them."""
    seconds, sessions = result["seconds"], result["sessions"]
    head = ["Session", "Audio s", "Aligner s", "Words", "Repaired", "Turns", "Not built", "Observed heads"]
    head += ["On a word start", "On punctuation", "Built heads", "Heads in both", "Within 1 frame"]
    rows = []
    for name, s in sessions.items():
        close = sum(count for diff, count in s["diff"].items() if abs(diff) <= 1)
        why = ", ".join(f"{count} {reason}" for reason, count in s["reasons"].items()) or 0
        row = [name, f"{s['audio_s']:.1f}", f"{s['align_s']:.1f}", len(s["words"]), s["repaired"], s["turns"], why]
        row += [s["observed"], s["word_start"], s["punctuation"], s["built"], s["both"]]
        rows.append([*row, share(close, s["observed"])])
    lines = [
        f"Run `{result['run']}` on `{result['versions']['device']}` with torch {result['versions']['torch']}, "
        f"transformers {result['versions']['transformers']} and qwen-asr {result['versions']['qwen-asr']}: "
        f"{seconds['verify']:.1f} s for the hashes, {seconds['load']:.1f} s for the load, {seconds['job']:.1f} s in "
        f"the job, ${seconds['job'] * usd_per_second:.3f} at list price.",
        "",
        table(head, rows),
    ]
    for key, title in STEP_2.items():
        lines += [f"{title}:", "", histogram("Session", {name: s[key] for name, s in sessions.items()})]
    if len(sessions) < whole:
        needs = estimate(result, whole)
        lines.append(f"A run with {whole} sessions takes about {needs:.0f} s: ${needs * usd_per_second:.3f}.\n")
    return "\n".join(lines)
