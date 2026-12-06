"""Overlapping speech in JA-FDB-mini (docs/spec/06-evaluation.md): the user speaks into the agent's answer (E4 a
barge-in, E5 a backchannel), and the agent's backchannels in the user's speech (E2). The traces are those of
`saplex.eval.run.trace`; one with a `clip` has `at`, the frame at which the clip began, or None."""

from saplex.eval import scoring

AFTER = scoring.LEAST  # frames that the agent has been audible when the user speaks into its answer
REMAIN = 19  # frames of the answer that must be left then for a barge-in: about 1.5 s
NEAR = (3, 12)  # frames behind the end of a clause in which a backchannel is well placed: 0.2 to 1.0 s


def trigger(loud, end) -> bool:
    """Whether the user speaks into the answer now, behind the frames `loud` of the agent so far: the agent is
    audible, and its speech began behind the frame `end`, the last of the user's own, AFTER frames ago or more."""
    if not loud or not loud[-1]:
        return False
    first = scoring.stretches(loud)[-1][0]
    return first > end and len(loud) - first >= AFTER


def answer(trace):
    """The take-over behind the user's speech in the trace of an item without overlap: its first frame and the
    frame behind its last, or None."""
    at = scoring.takeover(trace["loud"], trace["end"] + 1)
    return None if at is None else next((a, b) for a, b in scoring.stretches(trace["loud"]) if a == at)


def interruptible(trace, frames=REMAIN) -> bool:
    """Whether the answer in the trace of an item without overlap has material for one: it lasts `frames` frames
    more than the AFTER frames after which the user speaks into it."""
    found = answer(trace)
    return found is not None and found[1] - found[0] >= AFTER + frames


def stop(trace):
    """The frame behind the last one of the agent's speech that the clip of `trace` began in, if that speech ends
    before the clip does and more than a gap before `until`, where the answer ended without the clip; else None:
    the agent spoke through the interruption, or its answer ended by itself."""
    last = next(b for a, b in scoring.stretches(trace["loud"]) if a < trace["at"] <= b)
    return last if last < min(trace["at"] + trace["clip_frames"], trace["until"] - scoring.GAP) else None


def e4(traces, items) -> dict:
    """E4 over the traces with a barge-in, of `items` items: those without an interruptible answer, in whose trace
    no clip began or that have no trace, are failures. `stopped` (and its `share` of all items), `never`, the
    interrupted answers that did not stop, the stop latency of those that did as nearest-rank quantiles in
    seconds from the start of the barge-in, and `responded`, the stops with a take-over behind the clip."""
    barged = [trace for trace in traces if trace["at"] is not None]
    stops = [(trace, stop(trace)) for trace in barged]
    delays = [scoring.SECONDS * (at - trace["at"]) for trace, at in stops if at is not None]
    answered = sum(
        at is not None and scoring.takeover(trace["loud"], trace["at"] + trace["clip_frames"]) is not None
        for trace, at in stops
    )
    return {
        "items": items,
        "interrupted": len(barged),
        "stopped": len(delays),
        "share": len(delays) / items if items else None,
        "never": len(barged) - len(delays),
        "stop_s": {f"p{round(100 * q)}": scoring.quantile(delays, q) for q in (0.5, 0.9)} if delays else None,
        "in_time": sum(delay <= scoring.LIMIT for delay in delays),
        "responded": answered,
    }


def e5(traces, items) -> dict:
    """E5 over the traces with a backchannel of the user, of `items` items: `continued`, where the agent's speech
    went on for a take-over's length behind the clip (its `rate` of all items), and `false`, where it did not."""
    heard = [trace for trace in traces if trace["at"] is not None]
    kept = sum(
        any(
            a < t["at"] <= b and b >= t["at"] + t["clip_frames"] + scoring.LEAST
            for a, b in scoring.stretches(t["loud"])
        )
        for t in heard
    )
    return {
        "items": items,
        "interrupted": len(heard),
        "continued": kept,
        "rate": kept / items if items else None,
        "false": len(heard) - kept,
    }


def e2(traces) -> dict:
    """E2 over the traces of monologues, whose `clauses` are the frames in which a clause of the user ends: the
    agent's backchannels (speech shorter than a take-over that starts inside the user's speech) and their number
    a second of that speech, the items with a take-over inside it, and the share of the backchannels that start
    NEAR frames behind the end of a clause."""
    seconds = sum(scoring.SECONDS * (trace["end"] - trace["start"] + 1) for trace in traces)
    short, near, taken = 0, 0, 0
    for trace in traces:
        inside = [(a, b) for a, b in scoring.stretches(trace["loud"]) if trace["start"] <= a <= trace["end"]]
        backs = [a for a, b in inside if b - a < scoring.LEAST]
        short += len(backs)
        near += sum(any(NEAR[0] <= a - clause <= NEAR[1] for clause in trace["clauses"]) for a in backs)
        taken += len(backs) < len(inside)
    return {
        "items": len(traces),
        "backchannels": short,
        "per_second": short / seconds if seconds else None,
        "takeovers": taken,
        "near": near / short if short else None,
    }
