import numpy as np
import pytest
from test_streams import REPLY, SPEC

from saplex.datagen import basis
from saplex.datagen.schema import DialogueMeta, TokenTiming, Utterance
from saplex.datagen.streams import FRAME, build_stream
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.stream import replay

# A made-up conversation of 120 s with the speakers 0, 1 and 2.
BY = {
    0: [(2.0, 5.0), (20.0, 24.0), (30.0, 31.0)],
    1: [(5.4, 12.0), (24.5, 29.0), (40.0, 52.0), (70.0, 75.0), (100.0, 102.0)],
    2: [(50.0, 54.0)],
}


def test_six_of_the_fifty_one_conversations_are_held_out_and_never_reach_the_builder():
    assert [n for n in range(51) if basis.held(n)] == [3, 11, 19, 27, 35, 43]
    basis.refuse(4)
    with pytest.raises(ValueError, match="held out"):
        basis.refuse(11)


def test_the_weight_is_one_for_short_turns_and_falls_for_long_ones():
    assert [basis.weight(n) for n in (1, 2, 8)] == [1.0, 1.0, 1.0]
    assert basis.weight(16) == 0.5 and basis.weight(400) == basis.FLOOR


def test_turns_merge_close_segments():
    assert basis.turns([(5.0, 6.0), (1.0, 2.0), (2.3, 3.0)]) == [(1.0, 3.0), (5.0, 6.0)]


def test_stretches_are_two_party_and_cut_at_a_third_speaker_and_at_idle_time():
    found, used = basis.windows(BY, 0, 1, 120.0)
    # 2-12 s and 20-31 s are 8 s apart (idle); the user's turn at 40-52 s meets a third speaker's at 50-54 s
    assert found == [(12, 163), (237, 400)]
    assert used["used"] == pytest.approx(25.0, abs=0.2)
    assert used["too short or one-sided"] > 0 and used["three speakers or an overlap"] > 0


def test_a_long_overlap_and_the_cuts_end_a_stretch():
    both = {0: [(2.0, 10.0)], 1: [(5.0, 14.0)], 2: []}  # 5 s at once, both long
    assert basis.windows(both, 0, 1, 30.0) == ([], {"three speakers or an overlap": 17.0, **UNUSED})
    two = {0: [(2.0, 5.0), (14.0, 16.0)], 1: [(5.5, 9.0), (10.0, 13.0)], 2: []}
    assert len(basis.windows(two, 0, 1, 30.0)[0]) == 1
    assert len(basis.windows(two, 0, 1, 30.0, cuts=[(9.2, 9.8)])[0]) == 0  # the parts are under MIN_S


UNUSED = {"too short or one-sided": 0.0, "used": 0.0}


def spoken(frame, built, seconds, end):
    pcm = np.full(round(seconds * RATE), 0.5, np.float32)
    return {"frame": frame, "stream": built[0], "pcm": pcm, "onsets": built[1], "end": end}


# The same reply with no long silence: the groups are 一人で, 東京に and 行く。
TIMES = TokenTiming([0.16, 0.56, 0.9, 0.9, 1.4, 1.8, 2.2], [2, 5], [1, 4], [], 1.0)
STREAM = (build_stream(REPLY, TIMES, SPEC, {}), TIMES.onset_s)
AH = (
    build_stream(
        Utterance("agent", "うん", "ウン", [21], "backchannel", "x"), TokenTiming([0.16], [], [], [], 1.0), SPEC, {}
    ),
    [0.16],
)


def test_lay_makes_a_legal_stream_with_a_backchannel_a_barge_in_and_the_weights():
    frames = 300
    user = np.zeros(frames * SAMPLES, np.float32)
    # the user speaks from 2.3 s over the agent's turn (it sounds from 1.76 s): the agent yields at a later group
    one = basis.lay(
        frames,
        user,
        [spoken(20, STREAM, 3.0, 2.8), spoken(75, AH, 0.6, 0.5)],
        [(2.3, 8.0), (14.0, 14.5)],
        SPEC,
    )
    assert not replay(one["label"], one["fed"], SPEC) and one["dropped"] == []
    kinds = [event["type"] for event in one["events"]]
    assert kinds == ["agent_turn", "barge_in", "user_turn", "agent_backchannel", "user_turn"]
    turn, barge, _, back, _ = one["events"]
    assert (
        turn["yielded"] and turn["tokens"] < 7 and turn["weight"] == 1.0 and one["heard"] == {"0": [turn["tokens"]] * 2}
    )
    assert (
        barge["user_f"] == int(2.3 / FRAME) and barge["cut_f"] == turn["ss_f"] and turn["ss_f"] - barge["user_f"] >= 4
    )
    assert back["weight"] == 1.0 and back["se_f"] > barge["cut_f"]
    assert one["agent"][: 20 * SAMPLES].max() == 0.0 and one["agent"][turn["ss_f"] * SAMPLES + 4 * SAMPLES :].max() > 0
    assert sum(one["cls"][t] == 5 for t in range(frames)) == 2  # one SE for each turn


def test_a_short_user_turn_over_the_agent_is_an_aizuchi_and_a_turn_too_close_is_dropped():
    user = np.zeros(300 * SAMPLES, np.float32)
    one = basis.lay(300, user, [spoken(20, STREAM, 3.0, 2.8), spoken(24, STREAM, 3.0, 2.8)], [(3.0, 3.6)], SPEC)
    assert one["dropped"] == [24] and not replay(one["label"], one["fed"], SPEC)
    assert [event["type"] for event in one["events"]] == ["agent_turn", "user_aizuchi"]
    assert not one["events"][0]["yielded"] and one["events"][0]["tokens"] == 7 and one["heard"] == {}


def test_the_events_of_a_stretch_are_those_of_the_schema():
    user = np.zeros(300 * SAMPLES, np.float32)
    one = basis.lay(300, user, [spoken(20, STREAM, 3.0, 2.8)], [(2.3, 8.0)], SPEC)
    args = ("bs-001-000", "train", ["4a"], 1, 300, "persona_ja", "bs-001a", "bs-001b", -60.0)
    assert DialogueMeta(*args, one["events"], one["heard"], {}, basis.RIGHTS).events == one["events"]
