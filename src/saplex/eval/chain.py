"""E11, conversations of several turns (docs/spec/06-evaluation.md): the user asks one question after the other, and
every one of them is to be answered.

What the engine hears is what a browser sends: the questions as clean clips, and digital silence between them, as
behind a noise suppression. The engine is the one that is served, which lays its own room tone under them.
"""

import numpy as np

from saplex.eval import scoring
from saplex.serve.relay import SPEECH_PEAK

LEAD = 13  # frames of silence before the first question, about 1 s
QUIET = 19  # closed loop: the next question starts this long, about 1.5 s, behind the last sound of the agent
WAIT = 88  # or this long, about 7 s, behind a question that the agent said nothing to
LONG = 250  # and at the latest this long, 20 s, behind a question whose answer does not end
TAIL = 100  # frames behind the last question, 8 s
LIMIT = 2200  # frames of a conversation at most: a session that is served has 176 s


def due(loud, start, end, gap=None) -> bool:
    """Whether the next question starts at the frame `len(loud)`. The last one was spoken from the frame `start`
    to the frame `end`, and `loud` says for every frame so far whether the agent was audible. `gap` are the frames
    of silence between two questions; None is the closed loop: QUIET frames behind the last sound of the agent
    since the question began, WAIT frames behind the question if there was none, LONG frames at the latest."""
    now = len(loud)
    if gap is not None:
        return now > end + gap
    heard = [frame for frame in range(start, now) if loud[frame]]
    return now > end + LONG or now > (heard[-1] + QUIET if heard else end + WAIT)


def converse(engine, clips, gap=None, seed=0, lead=LEAD) -> dict:
    """One conversation of the open `engine`: the user says the `clips`, float samples at 24 kHz, one after the
    other, the first one after `lead` frames of silence and the next one when it is `due`. Returns `turns`, the
    first and the last frame of every question, `loud`, whether the agent's frame was audible (1 or 0), `user`,
    the peak of the user's frame in 16-bit steps, `said`, the text of the agent's tokens by the turn they came
    behind (the first entry: before the first question), and `frames`, the frame log of an engine that keeps one
    (`saplex.serve.engines.paper_ja.FRAME`)."""
    n, text = engine.frame_samples, getattr(engine, "token_text", str)
    engine.start(seed)
    waiting, speaking, at = list(clips), None, 0
    turns, loud, user, said = [], [], [], [""]
    while len(loud) < LIMIT and (waiting or speaking is not None or len(loud) <= turns[-1][1] + TAIL):
        frame, heard = len(loud), np.zeros(n, np.float32)
        if speaking is None and waiting and (due(loud, *turns[-1], gap) if turns else frame >= lead):
            speaking, at = waiting.pop(0), 0
            turns.append([frame, None])
            said.append("")
        if speaking is not None:
            part = speaking[at : at + n]
            heard[: part.size] = part
            at += n
            if at >= speaking.size:
                speaking, turns[-1][1] = None, frame
        user.append(round(32768 * float(np.abs(heard).max())))
        out = engine.step(heard)
        loud.append(int(np.abs(out.pcm).max() > SPEECH_PEAK))
        said[-1] += "" if out.token is None else text(out.token)
    turns = [turn for turn in turns if turn[1] is not None]  # a question that the limit cut off was not asked
    found = {"turns": turns, "loud": loud, "user": user, "said": said[: len(turns) + 1]}
    return found | {"frames": getattr(engine, "frames", None)}


def answers(turns, loud) -> list[tuple[int, int | None, int | None]]:
    """For every question of `turns`: its last frame, the frame at which the agent took the turn behind it and
    before the next question, or None, and the frame at which it took one inside the question, or None."""
    nexts = [start for start, _ in turns[1:]] + [None]
    return [
        (end, scoring.takeover(loud, end + 1, until), scoring.takeover(loud, start, end + 1))
        for (start, end), until in zip(turns, nexts, strict=True)
    ]


def e11(traces) -> dict:
    """E11 over the traces of `converse`: for every turn of a conversation, the first one first, `asked`, the
    conversations that have it, `answered`, those in which the agent took the turn behind the question and before
    the next one (`rate` is their share), `early`, those in which it took it inside the question, and the audible
    delay of the answers in seconds as nearest-rank quantiles. `all_answered` counts the conversations with an
    answer to every question."""
    found = [answers(trace["turns"], trace["loud"]) for trace in traces]
    rows = []
    for index in range(max(map(len, found), default=0)):
        asked = [one[index] for one in found if index < len(one)]
        delays = [scoring.SECONDS * (at - end - 1) for end, at, _ in asked if at is not None]
        row = {"asked": len(asked), "answered": len(delays), "rate": len(delays) / len(asked)}
        row |= {"early": sum(early is not None for _, _, early in asked)}
        row |= {"delay_s": {f"p{round(100 * q)}": scoring.quantile(delays, q) for q in (0.5, 0.9)} if delays else None}
        rows.append(row)
    whole = sum(bool(one) and all(at is not None for _, at, _ in one) for one in found)
    return {"conversations": len(traces), "all_answered": whole, "turns": rows}
