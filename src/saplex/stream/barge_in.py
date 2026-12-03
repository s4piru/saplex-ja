"""Barge-in cut: the agent yields the floor when the user starts to speak over its turn."""

from saplex.stream.spec import IGNORE


def cut_for_barge_in(rows, u0_f, c_f, spec):
    """Yield at the first decision frame in speech at or after max(c_f, u0_f + 2).
    rows: one turn from build_agent_turn. u0_f: frame where the user starts. c_f: earliest frame the agent may yield.
    Returns (rows, kept_tokens, ss_frame); (None, 0, None) if the agent would not have started;
    (rows, all its tokens, None) if the turn ends before the cut."""
    lo = max(c_f, u0_f + 2)
    if lo <= rows[0][0]:
        return None, 0, None  # the user spoke first: no agent turn, not a barge-in
    silence = None  # index of the SS that opened the silence the turn is in; None while the agent speaks
    for i, (t, y, _) in enumerate(rows):
        if y == spec.ss:
            silence = i
        elif y == spec.se:
            if t >= lo:  # inside a long silence (the SE of row 0 is before lo): simply do not resume
                return rows[: silence + 1], _count_tokens(rows[:silence], spec), rows[silence][0]
            silence = None
        elif y != IGNORE and silence is None and t >= lo:  # a decision frame in speech
            return rows[:i] + [(t, spec.ss, spec.ss)], _count_tokens(rows[:i], spec), t
    return rows, _count_tokens(rows, spec), None


def _count_tokens(rows, spec):
    special = {IGNORE, spec.pad, spec.se, spec.ss, *spec.pause}  # every label that is not a word piece
    return sum(y not in special for _, y, _ in rows)
