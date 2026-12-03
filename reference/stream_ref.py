"""saplex-ja agent-stream builder, reference implementation (pure Python, CPU only).

One turn = SE, EPAD, then groups of tokens on consecutive frames, each group followed by a declared gap, then SS.
`real[i]` is the desired frame of token i: round(audio onset of token i / 80 ms) - LEAD. The lead is applied here and
nowhere else."""

from dataclasses import dataclass

IGNORE, PMAX = -100, 12


@dataclass(frozen=True)
class Spec:
    pad: int
    epad: int
    ss: int
    se: int
    pause: tuple  # pause[m] is the id of pause_m, m = 0..12


class Feed:
    """The contract of the released EventFeed (commit / next_pending / legal_ids, events_in_input=True), restated."""

    def __init__(self, spec, silent=True):
        self.s, self.silent, self.pending = spec, silent, []

    def legal(self, a):
        s = self.s
        return a in (s.se, s.pad) if self.silent else a not in (s.pad, s.epad, s.se)

    def commit(self, a):
        s = self.s
        if a == s.ss:
            self.silent = True
            return s.ss
        if a == s.se:
            self.silent, self.pending = False, [s.epad]
            return s.se
        if a in s.pause:
            m = s.pause.index(a)
            if m == 0:
                return s.epad
            self.pending = [s.pad] * (m - 1) + [s.epad]
            return s.pad
        return a


def replay(label, fed, spec):
    """Forward-replay a whole sequence through the grammar. Returns a list of (frame, reason); empty means legal.
    Checks every frame: forced frames, legality under the state mask, and fed == commit(label)."""
    bad, fe = [], Feed(spec, silent=True)
    for t, (y, x) in enumerate(zip(label, fed, strict=True)):
        if t == 0:  # frame 0: SS is forced, no loss
            if y != IGNORE or x != spec.ss:
                bad.append((t, "frame 0 must be (IGNORE, SS)"))
            continue
        if fe.pending:  # forced frame: nothing is sampled
            want = fe.pending.pop(0)
            if y != IGNORE or x != want:
                bad.append((t, f"forced frame must be (IGNORE, {want})"))
            continue
        if y == IGNORE:
            bad.append((t, "sampling frame without a label"))
        elif not fe.legal(y):
            bad.append((t, f"label {y} is masked in this state"))
        elif fe.commit(y) != x:
            bad.append((t, "fed != commit(label)"))
    if fe.pending:
        bad.append((len(label), "sequence ends inside a forced run"))
    return bad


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


def plan_groups(
    real,
    cand,
    sil_before,
    *,
    lag_head=1,
    lag_tok=2,
    adv_soft=6,
    adv_hard=25,
    w_late=8.0,
    w_adv=1.0,
    w_drop=2.0,
    w_split=3.0,
    w_chain=4.0,
):
    """Choose group starts by dynamic programming. Always terminates.
    real: desired frame per token. cand: {token index: tier}, tier 1 = bunsetsu start, tier 2 = morpheme start.
    sil_before[i]: a real silence of 0.6 s or more precedes token i.
    Returns (starts, first_frames, cost) or (None, None, reason)."""
    n = len(real)
    if n == 0:
        return None, None, "empty"
    real = list(real)
    for i in range(1, n):  # a later token never wants an earlier frame
        real[i] = max(real[i], real[i - 1])
    pts = [0] + sorted(i for i in cand if 0 < i < n) + [n]
    best = {(0, real[0]): (0.0, None)}
    final, reason = None, "lag"
    for bi, p in enumerate(pts[:-1]):
        for (_, f), (c0, _) in [(k, v) for k, v in best.items() if k[0] == p]:
            skipped = 0.0
            for s in pts[bi + 1 :]:
                k = s - p
                late = [max(0, f + j - real[p + j]) for j in range(k)]
                adv = [max(0, real[p + j] - (f + j)) for j in range(k)]
                if max(late) > lag_tok or max(adv) > adv_hard:
                    reason = "token lag" if max(late) > lag_tok else "token too early"
                    break  # any longer group contains the same tokens
                c = c0 + skipped + w_late * sum(late) + w_adv * sum(max(0, a - adv_soft) for a in adv)
                if s == n:
                    if final is None or c < final[0]:
                        final = (c, (p, f))
                else:
                    d = f + k
                    f2 = max(real[s], d + 1)
                    if f2 - real[s] <= lag_head:
                        G = f2 - d
                        c2 = c + (w_split if cand.get(s, 1) == 2 else 0.0)
                        if G > PMAX + 1 and not sil_before[s]:
                            c2 += w_chain * ((G - 1) // (PMAX + 1))
                        if (s, f2) not in best or c2 < best[(s, f2)][0]:
                            best[(s, f2)] = (c2, (p, f))
                    else:
                        reason = "group head lag"
                    skipped += w_drop if cand.get(s, 1) == 1 else 0.0
    if final is None:
        return None, None, reason
    cost, node = final
    starts, firsts = [], []
    while node is not None:
        starts.append(node[0])
        firsts.append(node[1])
        node = best[node][1]
    return starts[::-1], firsts[::-1], cost


def build_agent_turn(tokens, real, cand, sil_before, spec, *, lo=1, long_gap="ss_se", **kw):
    """Returns ([(frame, label, fed)], None) or (None, reason). lo: the first frame this turn may use."""
    starts, firsts, why = plan_groups(real, cand, sil_before, **kw)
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


def to_arrays(turn, T, spec):
    """Place one or more turns on a T-frame timeline. Outside turns: label PAD, fed PAD. Frame 0: (IGNORE, SS)."""
    label, fed = [spec.pad] * T, [spec.pad] * T
    label[0], fed[0] = IGNORE, spec.ss
    for t, y, x in turn:
        label[t], fed[t] = y, x
    return label, fed


def cut_for_barge_in(turn, u0_f, c_f, spec):
    """Yield at the first legal decision frame at or after max(c_f, u0_f + 2).
    turn: output of build_agent_turn. u0_f: frame where the user starts. c_f: earliest frame the agent may yield.
    Returns (new_turn, kept_token_count, ss_frame); (None, 0, None) if the agent would not have started;
    (turn, all, None) if the turn ends before the cut."""
    lo = max(c_f, u0_f + 2)
    se_f = turn[0][0]
    if lo <= se_f:
        return None, 0, None  # the user spoke first: no agent turn, not a barge-in
    silent, last_ss = False, None
    for i, (t, y, _x) in enumerate(turn):
        if y == spec.ss:
            if i == len(turn) - 1:
                break
            silent, last_ss = True, i
        elif y == spec.se:
            if silent and t >= lo:  # inside a long silence: simply do not resume
                n_tok = _count_tokens(turn[:last_ss], spec)
                return turn[: last_ss + 1], n_tok, turn[last_ss][0]
            silent = False
        decision_in_speech = y != IGNORE and not silent and y not in (spec.se, spec.ss)
        if decision_in_speech and t >= lo:
            return turn[:i] + [(t, spec.ss, spec.ss)], _count_tokens(turn[:i], spec), t
    return turn, _count_tokens(turn, spec), None


def _count_tokens(rows, spec):
    special = {IGNORE, spec.se, spec.ss, spec.pad, spec.epad, *spec.pause}
    return sum(1 for (_, y, _) in rows if y not in special)
