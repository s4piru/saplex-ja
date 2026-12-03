"""Tests of the token spec and the grammar (docs/spec/02-stream-format.md). Deterministic, CPU only."""

from dataclasses import FrozenInstanceError

import pytest

from saplex.stream import IGNORE, PMAX, Feed, Spec, replay

SPEC = Spec(pad=1, epad=2, ss=3, se=4, pause=tuple(range(10, 23)))
WORD = 100

# One frame as (label, fed).
PAD = (SPEC.pad, SPEC.pad)
SE = (SPEC.se, SPEC.se)
SS = (SPEC.ss, SPEC.ss)
W = (WORD, WORD)
FORCED_PAD = (IGNORE, SPEC.pad)
FORCED_EPAD = (IGNORE, SPEC.epad)


def violations(*frames):
    """Replay frame 0 followed by `frames`."""
    label, fed = zip((IGNORE, SPEC.ss), *frames, strict=True)
    return replay(label, fed, SPEC)


def pause_frames(m, k):
    """pause_m declared on a run of k + 1 frames that feeds PAD x k, then EPAD."""
    fed = [SPEC.pad] * k + [SPEC.epad]
    return [(SPEC.pause[m], fed[0])] + [(IGNORE, x) for x in fed[1:]]


def test_from_first_id_yields_17_distinct_consecutive_ids():
    spec = Spec.from_first_id()
    ids = [spec.pad, spec.epad, *spec.pause, spec.ss, spec.se]  # the order in which the tokens were added
    assert len(ids) == 17 and ids == list(range(151676, 151693))
    assert len(spec.pause) == PMAX + 1
    assert Spec.from_first_id(first=1) == Spec(pad=1, epad=2, pause=tuple(range(3, 16)), ss=16, se=17)


def test_ignore_is_minus_100_and_spec_is_frozen_with_fields_in_the_declared_order():
    assert IGNORE == -100  # the value spec 02 declares; label.npy stores it
    spec = Spec(1, 2, 3, 4, (5,))
    assert spec == Spec(pad=1, epad=2, ss=3, se=4, pause=(5,))
    with pytest.raises(FrozenInstanceError):
        spec.pad = 0


def test_i2_frame_0_is_ignore_ss():
    assert replay([IGNORE], [SPEC.ss], SPEC) == []
    for label0, fed0 in [SS, PAD, FORCED_PAD]:
        assert replay([label0], [fed0], SPEC) == [(0, "frame 0 must be (IGNORE, SS)")]


def test_i3_se_is_followed_by_one_forced_epad_frame():
    feed = Feed(SPEC)
    assert [feed.commit(SPEC.se), *feed.pending] == [SPEC.se, SPEC.epad]
    assert violations(SE, FORCED_EPAD, W, SS) == []
    no_epad = [(2, f"forced frame must be (IGNORE, {SPEC.epad})")]
    assert violations(SE, FORCED_PAD, W, SS) == no_epad
    assert violations(SE, (SPEC.epad, SPEC.epad), W, SS) == no_epad  # the forced frame carries a label
    assert violations(SE, FORCED_EPAD, FORCED_EPAD, W, SS) == [(3, "sampling frame without a label")]
    assert violations(SE) == [(2, "sequence ends inside a forced run")]


@pytest.mark.parametrize("m", range(PMAX + 1))
def test_i4_pause_m_occupies_m_plus_1_frames(m):
    feed = Feed(SPEC, silent=False)
    assert [feed.commit(SPEC.pause[m]), *feed.pending] == [SPEC.pad] * m + [SPEC.epad]
    # Between two words, replay accepts pause_m with a run of exactly m + 1 frames.
    legal = [k for k in range(PMAX + 2) if not violations(SE, FORCED_EPAD, W, *pause_frames(m, k), W, SS)]
    assert legal == [m]


def test_i11_a_turn_without_epad_is_rejected_by_replay():
    label = [IGNORE, SPEC.se, WORD, SPEC.ss]
    fed = [SPEC.ss, SPEC.se, WORD, SPEC.ss]
    assert replay(label, fed, SPEC) == [(2, f"forced frame must be (IGNORE, {SPEC.epad})")]


def test_legal_samples_per_state():
    every = [SPEC.pad, SPEC.epad, SPEC.ss, SPEC.se, *SPEC.pause, WORD]
    assert [a for a in every if Feed(SPEC).legal(a)] == [SPEC.pad, SPEC.se]  # SILENCE
    assert [a for a in every if not Feed(SPEC, silent=False).legal(a)] == [SPEC.pad, SPEC.epad, SPEC.se]  # SPEECH


def test_replay_applies_the_state_mask():
    assert violations(PAD, SE, FORCED_EPAD, W, SS, PAD, SE, FORCED_EPAD, W, SS) == []
    assert violations(W) == [(1, f"label {WORD} is masked in this state")]
    assert violations(SE, FORCED_EPAD, PAD) == [(3, f"label {SPEC.pad} is masked in this state")]
    assert violations(SE, FORCED_EPAD, W, SS, W) == [(5, f"label {WORD} is masked in this state")]  # SS ends the turn


def test_replay_checks_fed_against_commit():
    assert violations(SE, FORCED_EPAD, (WORD, WORD + 1), SS) == [(3, "fed != commit(label)")]
    assert violations(SE, FORCED_EPAD, W, (SPEC.pause[0], SPEC.pad), W, SS) == [(4, "fed != commit(label)")]


def test_replay_rejects_label_and_fed_of_different_lengths():
    with pytest.raises(ValueError):
        replay([IGNORE, SPEC.pad], [SPEC.ss], SPEC)
