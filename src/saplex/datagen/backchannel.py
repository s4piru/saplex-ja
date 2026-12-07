"""Backchannels of stage 4b (docs/spec/03-data-pipeline.md, "Backchannels"): the agent's in a monologue of the
user, the user's over an answer of the agent. The rules of their places; the composer lays the clips of the bank
(`configs/backchannels.json`)."""

import numpy as np

from saplex.datagen.encode import RATE, SAMPLES
from saplex.datagen.schema import TokenTiming, Utterance
from saplex.datagen.streams import build_stream

SPACING = 1.0  # s from the end of a backchannel of the agent to the sound of its next one, at least
EDGE = 1.0  # s at the start and at the end of an answer in which the user says none
QUIET = 0.05  # of the peak of a clip of the bank: where it is louder, it sounds


def sound(pcm) -> tuple[int, int]:
    """The samples at which a clip of the bank starts and stops to sound."""
    loud = np.flatnonzero(np.abs(pcm) > QUIET * np.abs(pcm).max())
    return int(loud[0]), int(loud[-1]) + 1


def spread(pcm, ends, rng, gap_s) -> tuple[np.ndarray, list[int]]:
    """The clip of a monologue with a silence of `gap_s` (lowest, highest) behind each of its clauses, which end
    at the seconds `ends`, and the samples at which they end in that clip."""
    cuts = [round(second * RATE) for second in ends]
    gaps = [round(rng.uniform(*gap_s) * RATE) for _ in cuts]
    parts = [pcm[a:b] for a, b in zip([0, *cuts], [*cuts, len(pcm)], strict=True)]
    quiet = [np.zeros(gap, pcm.dtype) for gap in [*gaps, 0]]
    marks = [cut + sum(gaps[:k]) for k, cut in enumerate(cuts)]
    return np.concatenate([piece for pair in zip(parts, quiet, strict=True) for piece in pair]), marks


def lay(ends, bank, rng, cfg, spec, first, last) -> list[tuple]:
    """The backchannels of the agent in a monologue whose clauses end at the samples `ends` of the timeline: for
    each its rows `(frame, y, x, cls)` (SE, EPAD, one or two tokens, SS), the sample at which its clip starts, the
    clip and the item.

    `share` of the ends (lowest, highest of `cfg`) have one, with its SE `after_s` behind the end: the agent has
    heard the clause, and its sound follows five frames later. `bank` has `(item, token ids, clip)` to draw from.
    None begins before the frame `first` or ends less than two frames before the frame `last`, in which the
    monologue ends and behind which the agent takes its turn, and the sound of one starts SPACING s behind the
    one before it, or later.
    """
    if not bank or not ends:
        return []
    count = round(len(ends) * rng.uniform(*cfg["share"]))
    out, free = [], 0
    for end in sorted(rng.choice(ends, size=count, replace=False).tolist()):
        item, ids, pcm = bank[rng.integers(len(bank))]
        start, stop = sound(pcm)
        said = Utterance("agent", item, "", ids, "backchannel", "")
        timing = TokenTiming([start / RATE] * len(ids), [], [], [], 1.0)
        label, fed, cls, stats = build_stream(said, timing, spec, {})
        se = (end + round(rng.uniform(*cfg["after_s"]) * RATE)) // SAMPLES
        clip = (se + stats["clip"]) * SAMPLES
        if se < first or clip + start < free or max(se + len(label) + 1, -(-(clip + stop) // SAMPLES)) > last:
            continue
        rows = [(se + k, *row) for k, row in enumerate(zip(label, fed, cls, strict=True))]
        out.append((rows, clip, pcm, item))
        free = clip + stop + round(SPACING * RATE)
    return out


def over(onsets, starts, speech, bank, rng, cfg) -> tuple | None:
    """The backchannel of the user over an answer of the agent: the second in the clip of the answer at which
    its clip starts, the clip and the item; None if the answer has none.

    An answer whose speech (`speech`: its start and its end in the clip) lasts `user_min_s` or more has one with
    the probability `user_prob`. It sounds `after_s` behind the start of a group of the answer (`starts`: their
    first tokens, `onsets`: the seconds of the tokens), a boundary of its phrases, and neither in the first nor in
    the last EDGE s of the speech. `bank` has `(item, clip)` of the user's voice to draw from.
    """
    if not bank or speech[1] - speech[0] < cfg["user_min_s"] or rng.random() >= cfg["user_prob"]:
        return None
    item, pcm = bank[rng.integers(len(bank))]
    start, stop = sound(pcm)
    after = rng.uniform(*cfg["after_s"])
    spots = [onsets[k] + after for k in starts[1:]]
    spots = [spot for spot in spots if speech[0] + EDGE <= spot and spot + (stop - start) / RATE <= speech[1] - EDGE]
    return (spots[rng.integers(len(spots))] - start / RATE, pcm, item) if spots else None
