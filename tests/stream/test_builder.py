"""Tests of the stream builder (docs/spec/02-stream-format.md, "One turn"). Deterministic, CPU only."""

import random
from collections import Counter

import pytest

from saplex.stream import IGNORE, PMAX, Feed, Spec, build_agent_turn, gap_fill, pause_run, replay, to_arrays

SPEC = Spec(pad=1, epad=2, ss=3, se=4, pause=tuple(range(10, 23)))
PAD, EPAD, SS, SE, P = SPEC.pad, SPEC.epad, SPEC.ss, SPEC.se, SPEC.pause
W = list(range(100, 130))  # word pieces


def check(rows):
    """A built turn uses contiguous frames (I5) and replays without a violation (I1). Returns its labels."""
    frames = [t for t, _, _ in rows]
    assert frames == list(range(frames[0], frames[-1] + 1))
    label, fed = to_arrays(rows, frames[-1] + 2, SPEC)
    assert replay(label, fed, SPEC) == []
    return label


@pytest.mark.parametrize("m", range(PMAX + 1))
def test_pause_run_matches_the_state_machine(m):
    feed = Feed(SPEC, silent=False)
    fed = [feed.commit(P[m]), *feed.pending]
    assert pause_run(50, m, SPEC) == list(zip(range(50, 51 + m), [P[m]] + [IGNORE] * m, fed, strict=True))


def test_the_example_of_spec_02_is_built_frame_by_frame():
    rows, why = build_agent_turn(W[:6], [22, 23, 30, 31, 32, 37], {2: 1, 5: 1}, [False] * 6, SPEC)
    assert why is None
    label, fed = to_arrays(rows, 40, SPEC)
    quiet, forced = [PAD] * 19, [IGNORE] * 5
    assert label == [IGNORE, *quiet, SE, IGNORE, *W[:2], P[5], *forced, *W[2:5], P[3], *forced[:3], W[5], SS, PAD]
    assert fed == [SS, *quiet, SE, EPAD, *W[:2], *[PAD] * 5, EPAD, *W[2:5], *[PAD] * 3, EPAD, W[5], SS, PAD]


@pytest.mark.parametrize("silence", [False, True])
@pytest.mark.parametrize("mode", [{}, {"long_gap": "chain"}])  # the default is long_gap="ss_se"
def test_i8_gaps_of_1_to_60_frames_are_legal_in_both_encodings(silence, mode):
    for gap in range(1, 61):
        rows, why = build_agent_turn(W[:2], [10, 11 + gap], {1: 1}, [False, silence], SPEC, **mode)
        assert why is None
        label = check(rows)
        assert label[8:11] == [SE, IGNORE, W[0]] and label[11 + gap :] == [W[1], SS, PAD], gap
        declared = [(t, label[t]) for t in range(11, 11 + gap) if label[t] != IGNORE]
        if gap > 13 and silence and not mode:  # a real silence as an event: SS, PAD ..., SE, forced EPAD
            assert declared == [(11, SS), *((t, PAD) for t in range(12, 9 + gap)), (9 + gap, SE)], gap
        else:  # a pause every 13 frames, the last one for the frames that remain
            assert declared == [(t, P[min(11 + gap - t, 13) - 1]) for t in range(11, 11 + gap, 13)], gap
            assert rows[3:-2] == gap_fill(11, gap, SPEC)


def test_i9_empty_input_and_a_turn_before_its_first_frame_are_rejected_with_a_reason():
    assert build_agent_turn([], [], {}, [], SPEC) == (None, "empty")
    assert build_agent_turn(W[:1], [2], {}, [False], SPEC) == (None, "turn starts too early")  # SE on frame 0
    first, _ = build_agent_turn(W[:1], [3], {}, [False], SPEC)
    assert first == [(1, SE, SE), (2, IGNORE, EPAD), (3, W[0], W[0]), (4, SS, SS)]
    # The next turn may use the frames after that SS (lo = 5), so its SE cannot be on frame 4.
    assert build_agent_turn(W[1:2], [6], {}, [False], SPEC, lo=5) == (None, "turn starts too early")
    second, _ = build_agent_turn(W[1:2], [7], {}, [False], SPEC, lo=5)
    label, fed = to_arrays(first + second, 10, SPEC)
    assert label == [IGNORE, SE, IGNORE, W[0], SS, SE, IGNORE, W[1], SS, PAD] and replay(label, fed, SPEC) == []


def test_options_are_keywords_and_limits_and_weights_go_to_the_planner():
    crowded = (W[:4], [10, 10, 10, 10], {}, [False] * 4, SPEC)
    assert build_agent_turn(*crowded) == (None, "token lag")
    assert check(build_agent_turn(*crowded, lag_tok=3)[0])[10:14] == W[:4]
    with pytest.raises(TypeError):
        build_agent_turn(*crowded, 1)


def test_i1_i5_i6_fuzz_of_4000_random_turns():
    rng = random.Random(0)
    outcomes = Counter()
    for _ in range(4000):
        n = rng.randint(1, 30)
        real = [rng.randint(0, 40)]
        for _ in range(n - 1):
            real.append(real[-1] + rng.choice([0, 0, 1, 1, 2, 3, 4, 6, 9, 15, 30]))
        cand = {i: rng.choice([1, 1, 2]) for i in range(1, n) if rng.random() < 0.5}
        silence = [rng.random() < 0.2 for _ in range(n)]
        rows, why = build_agent_turn(W[:n], real, cand, silence, SPEC, long_gap=rng.choice(["ss_se", "chain"]))
        outcomes[why] += 1
        if rows is not None:
            label = check(rows)  # I1 and I5
            frames = [t for t, y in enumerate(label) if y in W]
            assert [label[t] for t in frames] == W[:n]  # I5: every token once, in its order
            assert all(t - r <= 2 for t, r in zip(frames, real, strict=True))  # I6
            assert rows[0] == (frames[0] - 2, SE, SE) and rows[-1] == (frames[-1] + 1, SS, SS)
    # Every rejection carries a known reason, and each reason occurs.
    assert outcomes[None] > 1500 and set(outcomes) == {None, "token lag", "token too early", "turn starts too early"}
