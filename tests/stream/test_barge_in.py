"""Tests of the barge-in cut (docs/spec/02-stream-format.md, "Barge-in cut"). Deterministic, CPU only."""

import random
from collections import Counter

from saplex.stream import IGNORE, Spec, build_agent_turn, cut_for_barge_in, replay, to_arrays

SPEC = Spec(pad=1, epad=2, ss=3, se=4, pause=tuple(range(10, 23)))
EPAD, SS, SE, P = SPEC.epad, SPEC.ss, SPEC.se, SPEC.pause
W = list(range(100, 130))  # word pieces

# Two turns of three tokens with 19 frames between W[1] and W[2]. Both have SE on frame 8, the forced EPAD on 9,
# W[0] on 10, W[1] on 11, W[2] on 31 and the SS that ends the turn on 32, so row i is frame 8 + i.
QUEUE, _ = build_agent_turn(W[:3], [10, 11, 31], {2: 1}, [False] * 3, SPEC)  # pause_12 on 12, pause_5 on 25
SILENCE, _ = build_agent_turn(W[:3], [10, 11, 31], {2: 1}, [False, False, True], SPEC)  # SS on 12, SE on 29


def cut(rows, lo):
    """The cut whose SS may come on frame `lo` at the earliest, whether the user's start or the cut time sets
    that frame. What is left of the turn replays without a violation (I10)."""
    result = cut_for_barge_in(rows, lo - 2, lo - 1, SPEC)  # lo = u0_f + 2, one frame after c_f
    assert cut_for_barge_in(rows, lo - 3, lo, SPEC) == result  # lo = c_f, one frame after u0_f + 2
    if result[0] is not None:
        assert replay(*to_arrays(result[0], result[0][-1][0] + 1, SPEC), SPEC) == []
    return result


def test_user_starting_before_se_is_not_a_barge_in():
    for lo in range(9):  # up to the frame of SE
        assert cut(QUEUE, lo) == (None, 0, None)


def test_zero_tokens_kept():
    for lo in (9, 10):  # the forced EPAD, then the frame of W[0]
        assert cut(QUEUE, lo) == ([(8, SE, SE), (9, IGNORE, EPAD), (10, SS, SS)], 0, 10)
    assert cut(QUEUE, 11) == (QUEUE[:3] + [(11, SS, SS)], 1, 11)  # one frame later W[0] is kept


def test_cut_inside_a_pause_queue_waits_for_the_next_decision_frame():
    assert cut(QUEUE, 12) == (QUEUE[:4] + [(12, SS, SS)], 2, 12)  # a pause is declared on a decision frame
    for lo in range(13, 26):  # the 12 forced frames of pause_12, then the frame that declares pause_5
        assert cut(QUEUE, lo) == (QUEUE[:17] + [(25, SS, SS)], 2, 25)
    for lo in range(26, 32):  # the 5 forced frames of pause_5, then the frame of W[2]
        assert cut(QUEUE, lo) == (QUEUE[:23] + [(31, SS, SS)], 2, 31)


def test_cut_inside_an_ss_se_silence_does_not_resume():
    for lo in range(12, 30):  # from the SS that opens the silence to the SE that would end it
        assert cut(SILENCE, lo) == (SILENCE[:5], 2, 12)
    for lo in (30, 31):  # the agent has taken the floor again: the forced EPAD, then the frame of W[2]
        assert cut(SILENCE, lo) == (SILENCE[:23] + [(31, SS, SS)], 2, 31)


def test_cut_after_the_turn_ended_leaves_it_unchanged():
    for rows in (QUEUE, SILENCE):
        for lo in (32, 33, 100):  # from the frame of the SS that ends the turn
            assert cut(rows, lo) == (rows, 3, None)


def test_i10_fuzz_of_random_cut_points_on_random_turns():
    rng = random.Random(0)
    outcomes = Counter()
    for _ in range(3000):
        n = rng.randint(1, 12)
        real = [rng.randint(3, 20)]
        for _ in range(n - 1):
            real.append(real[-1] + rng.choice([1, 1, 2, 3, 5, 9, 14, 15, 20, 30]))
        cand = {i: rng.choice([1, 2]) for i in range(1, n)}  # with every boundary a candidate, every turn is built
        silence = [rng.random() < 0.5 for _ in range(n)]
        rows, _ = build_agent_turn(W[:n], real, cand, silence, SPEC, long_gap=rng.choice(["ss_se", "chain"]))
        first, last = rows[0][0], rows[-1][0]
        label, _ = to_arrays(rows, last + 1, SPEC)
        lo = rng.randint(first - 2, last + 2)
        left, kept, ss_frame = cut(rows, lo)
        if lo <= first:
            outcome = "no turn"
            assert (left, kept, ss_frame) == (None, 0, None)
        elif lo >= last:
            outcome = "unchanged"
            assert (left, kept, ss_frame) == (rows, n, None)
        else:
            assert left[-1] == (ss_frame, SS, SS) and left[:-1] == rows[: ss_frame - first]
            assert kept == sum(y in W for _, y, _ in left)
            if label[ss_frame] == SS:  # the SS that opened the silence in which the cut falls
                outcome = "no resume"
                assert ss_frame <= lo <= label.index(SE, ss_frame)
            else:  # I10: the first frame at or after lo that is not forced, and the agent holds the floor there
                outcome = "ss on the cut frame" if ss_frame == lo else "ss after forced frames"
                assert lo <= ss_frame and label[ss_frame] in W + list(P) and set(label[lo:ss_frame]) <= {IGNORE}
        outcomes[outcome] += 1
    assert len(outcomes) == 5 and min(outcomes.values()) > 100, outcomes
