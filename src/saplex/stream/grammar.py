"""Grammar of the agent stream: the feed state machine and the frame-by-frame replay check."""

from saplex.stream.spec import IGNORE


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
