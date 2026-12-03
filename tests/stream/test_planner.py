"""Tests of the group planner (docs/spec/02-stream-format.md, "Group planning"). Deterministic, CPU only."""

import pytest

from saplex.stream import plan_groups, planner_stats


def plan(real, cand, silence=(), **limits_and_weights):
    """plan_groups with a real silence before the tokens listed in `silence` only."""
    return plan_groups(real, cand, [i in silence for i in range(len(real))], **limits_and_weights)


def test_i7_the_planner_terminates_on_the_v11_oscillation_case():
    # Tokens 0 and 1 share a group; the 20-frame gap before token 2 needs one extra chained pause (4.0).
    assert plan([10, 11, 32], {2: 1, 1: 2}) == ([0, 2], [10, 32], 4.0)


def test_i9_empty_input_is_rejected_with_a_reason():
    assert plan([], {}) == (None, None, "empty")


@pytest.mark.parametrize(
    "real, cand, options, expected",
    [
        ([10, 11, 12], {}, {}, ([0], [10], 0.0)),  # no candidate: one group that starts on its wanted frame
        ([10, 11], {0: 1, 2: 1, 5: 2, -1: 1}, {}, ([0], [10], 0.0)),  # only token indices 1 .. n-1 are boundaries
        # Hard limit: any token at most lag_tok = 2 frames late.
        ([10, 10, 10], {}, {}, ([0], [10], 24.0)),
        ([10, 10, 10, 10], {}, {}, (None, None, "token lag")),
        ([10, 10, 10], {}, {"lag_tok": 1}, (None, None, "token lag")),
        ([10, 10, 10, 10], {}, {"lag_tok": 3}, ([0], [10], 48.0)),
        # Hard limit: any token at most adv_hard = 25 frames early.
        ([10, 36], {}, {}, ([0], [10], 19.0)),
        ([10, 37], {}, {}, (None, None, "token too early")),
        ([10, 36], {}, {"adv_hard": 24}, (None, None, "token too early")),
        ([10, 37], {}, {"adv_hard": 26}, ([0], [10], 20.0)),
        ([10, 10, 10, 40], {}, {}, (None, None, "token too early")),  # 2 frames late is allowed, 27 frames early is not
        ([10, 37, 37], {}, {}, (None, None, "token too early")),  # token 1 is 26 frames early, the last token only 25
        # A group stops growing at the first token that breaks a limit: token 1 is 26 frames early. (With 30 more
        # tokens in that group one of them would be late as well.)
        ([10] + [37] * 31, {2: 1}, {}, (None, None, "token too early")),
        # Hard limit: a group head at most lag_head = 1 frame late (token 1 after a 1-frame gap: frame 12).
        ([10, 11, 38], {1: 1}, {}, ([0, 1], [10, 12], 27.0)),
        ([10, 10, 38], {1: 1}, {}, (None, None, "token too early")),  # no split, so token 2 is 26 frames early
        ([10, 11, 38], {1: 1}, {"lag_head": 0}, (None, None, "token too early")),
        ([10, 10, 38], {1: 1}, {"lag_head": 2}, ([0, 1], [10, 12], 35.0)),
        # w_late = 8.0 per late frame.
        ([10, 10], {}, {}, ([0], [10], 8.0)),
        ([10, 10], {}, {"w_late": 5.0}, ([0], [10], 5.0)),
        # w_adv = 1.0 per frame of advance beyond adv_soft = 6.
        ([10, 17], {}, {}, ([0], [10], 0.0)),
        ([10, 18], {}, {}, ([0], [10], 1.0)),
        ([10, 20], {}, {"w_adv": 0.5}, ([0], [10], 1.5)),
        ([10, 12], {}, {"adv_soft": 0}, ([0], [10], 1.0)),
        ([10, 18, 19], {}, {}, ([0], [10], 2.0)),  # every early token pays: 1 + 1 frames beyond adv_soft
        # w_drop = 2.0 per dropped tier-1 boundary: cheaper than a head that is 1 frame late.
        ([10, 11], {1: 1}, {}, ([0], [10], 2.0)),
        ([10, 12], {1: 1}, {}, ([0, 1], [10, 12], 0.0)),
        ([10, 11], {1: 1}, {"w_drop": 9.0}, ([0, 1], [10, 12], 8.0)),
        ([10, 11, 12], {1: 1, 2: 1}, {}, ([0], [10], 4.0)),  # two dropped boundaries
        # w_split = 3.0 per tier-2 boundary used; at equal cost the group stays whole.
        ([10, 19], {1: 2}, {}, ([0], [10], 2.0)),
        ([10, 20], {1: 2}, {}, ([0], [10], 3.0)),
        ([10, 21], {1: 2}, {}, ([0, 1], [10, 21], 3.0)),
        ([10, 20], {1: 2}, {"w_split": 2.0}, ([0, 1], [10, 20], 2.0)),
        # w_chain = 4.0 per extra chained pause (gaps of 13, 14, 26, 27 and 40 frames), not before a real silence.
        ([10, 24], {1: 1}, {}, ([0, 1], [10, 24], 0.0)),
        ([10, 25], {1: 1}, {}, ([0, 1], [10, 25], 4.0)),
        ([10, 37], {1: 1}, {}, ([0, 1], [10, 37], 4.0)),
        ([10, 38], {1: 1}, {}, ([0, 1], [10, 38], 8.0)),
        ([10, 51], {1: 1}, {}, ([0, 1], [10, 51], 12.0)),
        ([10, 25], {1: 1}, {"w_chain": 7.0}, ([0, 1], [10, 25], 7.0)),
        ([10, 25], {1: 1}, {"silence": {1}}, ([0, 1], [10, 25], 0.0)),
        ([10, 10, 30], {2: 1}, {}, ([0, 2], [10, 30], 12.0)),  # gap of 18: 4.0 added to the 8.0 of the late token 1
        # Two ways to start a group at token 2 on frame 40: at equal cost the first one found (the longer group)
        # stays, a cheaper one found later replaces it.
        ([10, 20, 40], {1: 2, 2: 1}, {"silence": {2}}, ([0, 2], [10, 40], 3.0)),
        ([10, 20, 40], {1: 1, 2: 1}, {"silence": {2}}, ([0, 1, 2], [10, 20, 40], 0.0)),
        # Token 2 can start on frame 13 (after the group 0-1) or on frame 14 (after token 1 alone on frame 12): both
        # starts are kept. Only the dearer start on 14 leaves token 3 at most 25 frames early; without token 3 the
        # cheaper start on 13 wins.
        ([10, 11, 13, 40], {1: 1, 2: 1}, {}, ([0, 1, 2], [10, 12, 14], 35.0)),
        ([10, 11, 13], {1: 1, 2: 1}, {}, ([0, 2], [10, 13], 2.0)),
    ],
)
def test_limits_prices_and_reasons(real, cand, options, expected):
    assert plan(real, cand, **options) == expected


def test_limits_and_weights_are_keyword_only():
    with pytest.raises(TypeError):
        plan_groups([10], {}, [False], 1)


def test_a_later_token_never_wants_an_earlier_frame():
    real = [10, 8, 12]
    assert plan(real, {}) == ([0], [10], 8.0)  # token 1 wants frame 10 like token 0, so frame 11 is 1 frame late
    assert real == [10, 8, 12]
    assert plan([10, 8, 9], {}) == ([0], [10], 24.0)  # tokens 1 and 2 both want frame 10


def test_planner_stats_counts_late_tokens_and_takes_nearest_rank_quantiles_of_the_advance():
    real = [10, 15, 40, 38, 39, 41]
    starts, firsts, _ = plan(real, {2: 1})
    assert (starts, firsts) == ([0, 2], [10, 40])
    # Frames 10 11 | 40 41 42 43 against the wanted frames 10 15 | 40 40 40 41: late by 0 0 | 0 1 2 2 frames, early
    # by 0 4 | 0 0 0 0 (a late token is 0 frames early). Of 6 values, rank 3 is the 50% quantile and rank 6 the 90%
    # and 99% quantiles.
    stats = planner_stats(real, starts, firsts)
    assert stats == {"late": {0: 3, 1: 1, 2: 2}, "advance": {"p50": 0, "p90": 4, "p99": 4, "max": 4}}
    # One group of 110 tokens, token i is i frames early: ranks 55, 99 and 109 of the values 0 .. 109.
    stats = planner_stats([2 * i for i in range(110)], [0], [0])
    assert stats == {"late": {0: 110}, "advance": {"p50": 54, "p90": 98, "p99": 108, "max": 109}}


@pytest.mark.parametrize("starts, firsts", [([0], [10, 12]), ([0, 1], [10]), ([1], [10])])
def test_planner_stats_refuses_a_plan_that_does_not_fit_the_tokens(starts, firsts):
    with pytest.raises(ValueError):
        planner_stats([10, 11], starts, firsts)
