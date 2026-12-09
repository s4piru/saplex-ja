"""The scoring rules of JA-FDB-mini (docs/spec/06-evaluation.md) for E1, E3 and E7, on the traces of
`saplex.eval.run`: `loud` says for every frame whether the agent was audible, `start`, `end` and `pause` are those
of the item (`saplex.eval.tasks.item`)."""

import math
import random

from saplex.eval import sets

SECONDS = 0.08  # of a frame
LEAST = 13  # frames: speech of the agent that is shorter, about 1 s, is a backchannel and takes no turn
GAP = 6  # quiet frames inside a stretch of speech; more end it
LIMIT = 1.0  # seconds within which an answer counts as in time
SAME = "Do these two replies to one question say the same thing? Answer yes or no.\nFirst: {}\nSecond: {}"


def quantile(values, q):
    """The quantile `q` of `values` by the nearest-rank method: the smallest value with at least the share `q` of
    them at or below it."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def stretches(loud) -> list[tuple[int, int]]:
    """The stretches of speech in `loud`, each as its first frame and the frame behind its last loud one."""
    out = []
    for frame, heard in enumerate(loud):
        if heard and out and frame - out[-1][1] <= GAP:
            out[-1][1] = frame + 1
        elif heard:
            out.append([frame, frame + 1])
    return [(first, last) for first, last in out]


def takeover(loud, first, last=None):
    """The frame at which the agent takes the turn between the frames `first` and `last` (not included; None: to
    the end): where its first stretch of at least LEAST frames starts there. None if there is none."""
    last = len(loud) if last is None else last
    return next((a for a, b in stretches(loud) if first <= a < last and b - a >= LEAST), None)


def answers(turns, loud) -> list[tuple[int, int | None, int | None]]:
    """For every turn of the user in `turns`, its first and its last frame: its last frame, the frame at which the
    agent took the turn behind it and before the next one, or None, and the frame at which it took one inside it,
    or None."""
    nexts = [*(start for start, _ in turns[1:]), None][: len(turns)]
    return [
        (end, takeover(loud, end + 1, until), takeover(loud, start, end + 1))
        for (start, end), until in zip(turns, nexts, strict=True)
    ]


def e1(traces) -> dict:
    """E1 over the traces with a thinking pause: `takeovers`, where the agent took the turn between the start of
    the pause and the end of the user's speech (`tor` is their share), and `never`, where it took no turn from
    the pause on, not even behind the speech."""
    paused = [trace for trace in traces if trace["pause"]]
    took = sum(takeover(trace["loud"], trace["pause"][0], trace["end"] + 1) is not None for trace in paused)
    never = sum(takeover(trace["loud"], trace["pause"][0]) is None for trace in paused)
    return {"items": len(paused), "takeovers": took, "tor": took / len(paused) if paused else None, "never": never}


def e3(traces) -> dict:
    """E3 over all traces: `takeovers`, where the agent took the turn behind the user's speech (`tor` is their
    share), `early`, where it took it inside the speech, the audible delay of the takeovers in seconds as
    nearest-rank quantiles, and `in_time`, the items of all with a delay of at most LIMIT."""
    starts = [takeover(trace["loud"], trace["end"] + 1) for trace in traces]
    delays = [SECONDS * (at - trace["end"] - 1) for at, trace in zip(starts, traces, strict=True) if at is not None]
    return {
        "items": len(traces),
        "takeovers": len(delays),
        "tor": len(delays) / len(traces) if traces else None,
        "early": sum(takeover(t["loud"], t["start"], t["end"] + 1) is not None for t in traces),
        "delay_s": {f"p{round(100 * q)}": quantile(delays, q) for q in (0.5, 0.9)} if delays else None,
        "in_time": sum(delay <= LIMIT for delay in delays),
    }


def blind(items, seed) -> tuple[list[str], list[tuple[str, str]]]:
    """The questions to the judge of E7 for `items` (`saplex.eval.tasks.e7`), in an order drawn with `seed` that
    hides the path, and the key: the id and the path of every question. An empty answer is not asked about."""
    cards = [(one["id"], path, one["reference"], answer) for one in items for path, answer in one["answers"].items()]
    cards = [card for card in cards if card[3].strip()]
    random.Random(seed).shuffle(cards)
    return [SAME.format(reference, answer) for _, _, reference, answer in cards], [card[:2] for card in cards]


def facts(traces, probe, first) -> dict:
    """The fact probe (`configs/eval/facts.json`): of the traces of its items, whose ids end in the number
    `first` plus that of their fact, those whose text has the fact in one of the ways it is written (`sets.right`)."""
    wanted = {first + k: fact["answer"] for k, fact in enumerate(probe["facts"])}
    right = [trace["id"] for trace in traces if sets.right(trace["text"], wanted[int(trace["id"][-6:])])]
    return {"items": len(traces), "right": len(right), "ids": right}


def e7(items, key, verdicts) -> dict:
    """E7: for every path the items it answered as the reference does, by the `verdicts` of the judge to the
    questions of `key`, of all items (an empty answer is wrong)."""
    right = {path: 0 for one in items for path in one["answers"]}
    for (_, path), verdict in zip(key, verdicts, strict=True):
        right[path] += bool(verdict)
    return {path: [count, len(items)] for path, count in right.items()}
