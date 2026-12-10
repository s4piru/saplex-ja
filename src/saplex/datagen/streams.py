"""The stream of one agent turn from the real times of its tokens (docs/spec/02-stream-format.md)."""

from dataclasses import dataclass
from itertools import accumulate

from saplex.serve.engines.script import DELEGATE
from saplex.stream import IGNORE, build_agent_turn

FRAME = 0.08  # s
LEAD = 3  # frames from a token to its sound (spec 02, "Where the text lead is applied")
CONFIDENCE = 0.9  # of a timing: below it the utterance is rejected (a starting value; every reply of M1-05 has 1)


@dataclass(frozen=True)
class Rejection:
    reason: str


def classes(label, spec) -> list[int]:
    """`cls` of a label stream (spec 03): 0 no loss, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE, 6 DELEGATE (the
    mouth asks its head, in a head record alone)."""
    known = {IGNORE: 0, spec.pad: 1, spec.ss: 4, spec.se: 5, DELEGATE: 6} | dict.fromkeys(spec.pause, 3)
    return [known.get(token, 2) for token in label]


def build_stream(utterance, timing, spec, cfg):
    """The stream of the agent turn that says `utterance` with the times `timing`: `(label, fed, cls, stats)`, or a
    `Rejection` with the reason.

    Frame 0 is the SE of the turn and the last frame its SS; the composer moves the turn as a whole. `cfg` holds
    keyword arguments of `plan_groups`, and under `confidence` the lowest confidence of a timing that is taken
    (CONFIDENCE without it). A token wants the frame LEAD before its sound. A token with the onset of the token
    before it (the rest of a split character, of a word whose reading cannot be divided) wants the frame after
    that token: fed right behind it, it is not late (docs/decisions/0032-units-of-placement.md).

    `stats`: `clip`, the frame at which the audio of the utterance starts (below 0: before the SE); `starts`, the
    first token of every group; `offset`, the frame of every token minus the frame it wants (above 0 late).
    """
    cfg = dict(cfg)
    if timing.confidence < cfg.pop("confidence", CONFIDENCE):
        return Rejection("alignment confidence")
    tokens, onsets = utterance.token_ids, timing.onset_s
    if len(tokens) != len(onsets):
        raise ValueError(f"{len(onsets)} onsets for the {len(tokens)} tokens of {utterance.display!r}")
    if not tokens:
        return Rejection("empty")
    real = []
    for k, onset in enumerate(onsets):
        real.append(real[-1] + 1 if k and onset == onsets[k - 1] else round(onset / FRAME) - LEAD)
    first = real[0]
    real = [frame - first + 3 for frame in real]  # SE on frame 1, the first frame a turn may use
    cand = dict.fromkeys(timing.bunsetsu_starts, 1) | dict.fromkeys(timing.morph_starts, 2)
    silence = [k in timing.pauses for k in range(len(tokens))]
    rows, reason = build_agent_turn(tokens, real, cand, silence, spec, **cfg)
    if rows is None:
        return Rejection(reason)
    label, fed = ([spec.pad] * (rows[-1][0]) for _ in range(2))
    for frame, y, x in rows:
        label[frame - 1], fed[frame - 1] = y, x
    special = {IGNORE, spec.pad, spec.epad, spec.ss, spec.se, *spec.pause}
    frames = [frame for frame, y, _ in rows if y not in special]
    stats = {
        "clip": 2 - first,
        "starts": [k for k, frame in enumerate(frames) if not k or frame != frames[k - 1] + 1],
        "offset": [frame - wanted for frame, wanted in zip(frames, accumulate(real, max), strict=True)],
    }
    return label, fed, classes(label, spec), stats
