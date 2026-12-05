"""The quality gates (docs/spec/03-data-pipeline.md, "Quality gates"): what is wrong with a clip, with a record and
with a set of records. Every check returns its findings as a list; an empty list passes."""

import math

import numpy as np

from saplex.datagen.manifest import check_splits
from saplex.datagen.readings import fold
from saplex.stream import replay
from saplex.text.mask import invalid_sequences

CER = {"a": 0.10, "u": 0.20}  # by the role of a voice: the kana CER above which a clip is made again
TRIES = 3  # times a clip is made before its utterance is dropped
SHORT = 1.0  # s: a user's clip under it is judged by its word, its CER is unstable on a few characters
QUIET = -40.0  # dBFS: a short clip below it is too quiet to be the word
SILENT = -45.0  # dBFS: the part of a clip before its first word is louder only if something sounds there
MARGIN = 0.08  # s before the first word that belong to it: the aligner places a word to about a frame
FRAMES = 2  # frames by which the codes of a record may differ from its streams
LATE = 0.01  # of the tokens of a set may be more than one frame late
OVERALL, SLICE, JUDGED = 0.05, 0.10, 20  # rejected utterances: of all, and of a kind or voice with JUDGED or more
KINDS = {"backchannel": "backchannel", "stop_phrase": "stop phrase"}  # every other kind is ordinary


def dbfs(pcm) -> float | None:
    """The level of the samples `pcm` in dB below full scale (RMS), -120 at the least; None for no samples."""
    return 10 * math.log10(max(float(np.mean(np.square(pcm, dtype=np.float64))), 1e-12)) if len(pcm) else None


def levels(pcm, words, rate) -> dict:
    """`level`, of the whole clip `pcm`, and `before`, of what comes more than MARGIN before the first of its
    `words` (`[word, start, end]` in seconds): None if nothing does."""
    lead = max(0, round((words[0][1] - MARGIN) * rate)) if words else 0
    return {"level": dbfs(pcm), "before": dbfs(pcm[:lead])}


def plain(kana) -> str:
    """`kana` without its long vowels: ああ and あ, ねえ and ね, ほんとう and ほんと are one word."""
    return fold(kana).replace("ー", "")


def check_clip(clip) -> list[str]:
    """What is wrong with a clip, by its numbers (`saplex.cloud.tts_bakeoff.numbers`). A user's clip under SHORT
    seconds is judged by its length, its level and its word; every other clip by its kana CER and its end."""
    by_word = clip["voice"][0] == "u" and clip["seconds"] < SHORT
    distance, chars = clip["kana"]
    found = {
        "the synthesis ran to its cap": clip["capped"],
        "under 0.1 s a mora": clip["short"],
        "not its word": by_word and not clip["word"],
        "too quiet": by_word and clip["level"] is not None and clip["level"] < QUIET,
        "kana CER above the gate": not by_word and distance > CER[clip["voice"][0]] * chars,
        "its end is not heard": not by_word and not clip["ends"],
        "sound before its first word": clip["before"] is not None and clip["before"] > SILENT,
    }
    return [problem for problem, there in found.items() if there]


def check_record(record, spec, tokens) -> list[str]:
    """What is wrong with a record of a shard: its streams against the grammar, the frames of its codes against
    those of its streams, and the text of its tokens (`tokens`: their bytes by id, `saplex.text.mask.token_bytes`)."""
    label, frames = [int(y) for y in record["label"]], record["meta"].frames
    problems = [f"grammar: frame {at}, {why}" for at, why in replay(label, [int(x) for x in record["fed"]], spec)[:1]]
    coded = [len(record[name]) for name in ("user_codes", "agent_codes")]
    if len(label) != frames or max(abs(n - frames) for n in coded) > FRAMES:
        problems.append(f"codes of {coded} frames and a label of {len(label)} for {frames} frames")
    if invalid_sequences(b"".join(tokens.get(y, b"") for y in label)):
        problems.append("its tokens do not spell UTF-8")
    return problems


def late(metas) -> tuple[int, int]:
    """The tokens of the records with `metas` that are fed more than one frame late, and all their tokens."""
    turns = [event for meta in metas for event in meta.events if event["type"] == "agent_turn"]
    return sum(turn["late"] for turn in turns), sum(turn["tokens"] for turn in turns)


def rates(items) -> dict:
    """`[rejected, utterances]` of `items`, `(kind, voice, rejected)` for every utterance: under `all`, and by
    kind (backchannel, stop phrase, ordinary) and by voice."""
    found = {"all": [0, 0]}
    for kind, voice, rejected in items:
        for name in ("all", KINDS.get(kind, "ordinary"), voice):
            one = found.setdefault(name, [0, 0])
            one[0], one[1] = one[0] + bool(rejected), one[1] + 1
    return found


def check_set(counted, manifest, items) -> list[str]:
    """What is wrong with a set of records: late tokens (`counted`: what `late` gives for the records), leaks
    between the splits of `manifest` (`saplex.datagen.manifest.Entry`), and the rejected utterances of `items`
    (see `rates`). A kind or a voice with fewer than JUDGED utterances is not judged alone: one rejection is
    more than SLICE of it."""
    behind, tokens = counted
    problems = [f"{behind} of {tokens} tokens are more than one frame late"] if behind > LATE * tokens else []
    problems += check_splits(manifest)
    for name, (rejected, count) in rates(items).items():
        limit = OVERALL if name == "all" else SLICE
        if rejected > limit * count and (name == "all" or count >= JUDGED):
            problems.append(f"{rejected} of {count} utterances rejected ({name}), above {limit:.0%}")
    return problems
