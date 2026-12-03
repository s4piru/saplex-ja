"""Tests of the reference stream builder. Deterministic, CPU only."""

import random

import pytest
from stream_ref import (
    IGNORE,
    Feed,
    Spec,
    build_agent_turn,
    cut_for_barge_in,
    pause_run,
    replay,
    to_arrays,
)

SPEC = Spec(pad=1, epad=2, ss=3, se=4, pause=tuple(range(10, 23)))


def word(i):
    return 100 + i


def check(turn, total=None):
    """A built turn must use contiguous frames and replay without violations (I1, I5)."""
    frames = [t for t, _, _ in turn]
    assert frames == list(range(frames[0], frames[-1] + 1))
    label, fed = to_arrays(turn, total or frames[-1] + 2, SPEC)
    assert replay(label, fed, SPEC) == []
    return label, fed


@pytest.mark.parametrize("m", range(13))
def test_pause_expansion_matches_the_state_machine(m):
    run = pause_run(50, m, SPEC)
    feed = Feed(SPEC, silent=False)
    expected = [feed.commit(SPEC.pause[m])] + feed.pending
    assert len(run) == m + 1
    assert [x for _, _, x in run] == expected
    assert run[-1][2] == SPEC.epad


def test_planner_terminates_on_the_v11_oscillation_case():
    turn, why = build_agent_turn([word(0), word(1), word(2)], [10, 11, 32], {2: 1, 1: 2}, [False] * 3, SPEC)
    assert why is None
    check(turn)


@pytest.mark.parametrize("gap", [1, 2, 12, 13, 14, 18, 26, 27, 40, 60])
@pytest.mark.parametrize("silence,mode", [(False, "ss_se"), (True, "ss_se"), (True, "chain")])
def test_every_gap_is_legal_in_both_encodings(gap, silence, mode):
    turn, why = build_agent_turn([word(0), word(1)], [10, 11 + gap], {1: 1}, [False, silence], SPEC, long_gap=mode)
    assert why is None
    label, _ = check(turn)
    assert label[10] == word(0) and label[11 + gap] == word(1)


def test_empty_and_too_early_turns_are_rejected_with_a_reason():
    assert build_agent_turn([], [], {}, [], SPEC) == (None, "empty")
    assert build_agent_turn([word(0)], [1], {}, [False], SPEC) == (None, "turn starts too early")


def test_missing_epad_is_caught_by_replay_only():
    label = [IGNORE, SPEC.se, word(0), SPEC.ss]
    fed = [SPEC.ss, SPEC.se, word(0), SPEC.ss]
    assert replay(label, fed, SPEC)


def test_cut_with_no_token_kept():
    turn, _ = build_agent_turn([word(0), word(1)], [20, 21], {}, [False] * 2, SPEC)
    cut, kept, ss_frame = cut_for_barge_in(turn, 17, 19, SPEC)
    check(cut)
    assert kept == 0 and ss_frame == 20


def test_user_speaking_before_se_is_not_a_barge_in():
    turn, _ = build_agent_turn([word(0)], [20], {}, [False], SPEC)
    assert cut_for_barge_in(turn, 5, 6, SPEC) == (None, 0, None)


def test_random_turns_and_cuts_stay_legal():
    rng = random.Random(0)
    built = 0
    for _ in range(4000):
        n = rng.randint(1, 30)
        t = rng.randint(3, 40)
        real = []
        for _ in range(n):
            real.append(t)
            t += rng.choice([0, 0, 1, 1, 2, 3, 4, 6, 9, 15, 30])
        cand = {i: rng.choice([1, 1, 2]) for i in range(1, n) if rng.random() < 0.5}
        silence = [rng.random() < 0.2 for _ in range(n)]
        mode = rng.choice(["ss_se", "chain"])
        turn, why = build_agent_turn([word(i) for i in range(n)], real, cand, silence, SPEC, long_gap=mode)
        if turn is None:
            assert why in {"token lag", "token too early", "group head lag", "turn starts too early"}
            continue
        built += 1
        label, _ = check(turn)
        position = {y: t for t, y, _ in turn if y >= 100}
        assert all(position[word(i)] - real[i] <= 2 for i in range(n))  # I6
        assert [position[word(i)] for i in range(n)] == sorted(position.values())
        u0 = rng.randint(turn[0][0] - 5, turn[-1][0] + 2)
        c = u0 + rng.randint(0, 20)
        cut, _, ss_frame = cut_for_barge_in(turn, u0, c, SPEC)
        if cut is None:
            assert max(c, u0 + 2) <= turn[0][0]
        else:
            check(cut)
            if ss_frame is not None:
                assert cut[-1][1] == SPEC.ss
                assert ss_frame >= max(c, u0 + 2) or label[ss_frame] == SPEC.ss  # I10
    assert built > 1000
