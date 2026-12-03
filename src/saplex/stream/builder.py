"""Stream builder: one agent turn as (frame, label, fed) rows, and rows as label and fed sequences.

One turn = SE, EPAD, then groups of tokens on consecutive frames, each group followed by a declared gap, then SS."""

from saplex.stream.planner import plan_groups
from saplex.stream.spec import IGNORE, PMAX


def pause_run(d, m, spec):
    """pause_m declared at frame d. It occupies m + 1 frames: d .. d + m."""
    if m == 0:
        return [(d, spec.pause[0], spec.epad)]
    return (
        [(d, spec.pause[m], spec.pad)] + [(d + j, IGNORE, spec.pad) for j in range(1, m)] + [(d + m, IGNORE, spec.epad)]
    )


def gap_fill(d, G, spec):
    """G >= 1 non-token frames starting at d while the agent keeps the floor: legal pauses of at most 13 frames."""
    out = []
    while G > 0:
        g = min(G, PMAX + 1)
        out += pause_run(d, g - 1, spec)
        d, G = d + g, G - g
    return out


def build_agent_turn(tokens, real, cand, sil_before, spec, *, lo=1, long_gap="ss_se", **planner_kw):
    """Returns ([(frame, label, fed)], None) or (None, reason). lo: the first frame this turn may use."""
    starts, firsts, why = plan_groups(real, cand, sil_before, **planner_kw)
    if starts is None:
        return None, why
    if firsts[0] - 2 < lo:
        return None, "turn starts too early"
    n = len(tokens)
    out = [(firsts[0] - 2, spec.se, spec.se), (firsts[0] - 1, IGNORE, spec.epad)]
    for gi, a in enumerate(starts):
        b = starts[gi + 1] if gi + 1 < len(starts) else n
        f = firsts[gi]
        out += [(f + j, tokens[a + j], tokens[a + j]) for j in range(b - a)]
        d = f + (b - a)
        if b == n:
            out.append((d, spec.ss, spec.ss))
            break
        G = firsts[gi + 1] - d
        if G > PMAX + 1 and sil_before[b] and long_gap == "ss_se":  # long silence as an SS .. SE event
            out += [(d, spec.ss, spec.ss)] + [(t, spec.pad, spec.pad) for t in range(d + 1, d + G - 2)]
            out += [(d + G - 2, spec.se, spec.se), (d + G - 1, IGNORE, spec.epad)]
        else:
            out += gap_fill(d, G, spec)
    return out, None


def to_arrays(rows, T, spec):
    """Place one or more turns on a T-frame timeline. Outside turns: label PAD, fed PAD. Frame 0: (IGNORE, SS)."""
    label, fed = [spec.pad] * T, [spec.pad] * T
    label[0], fed[0] = IGNORE, spec.ss
    for t, y, x in rows:
        label[t], fed[t] = y, x
    return label, fed
