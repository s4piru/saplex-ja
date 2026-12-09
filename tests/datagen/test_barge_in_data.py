import dataclasses

import numpy as np
import pytest
from test_streams import REPLY, SPEC, TIMING
from test_timeline import CFG, STREAM, clip, dialogue

from saplex.datagen.barge_in import FADE, cut, place
from saplex.datagen.encode import RATE, SAMPLES
from saplex.datagen.streams import LEAD, Rejection
from saplex.datagen.timeline import compose
from saplex.stream import replay

ROWS = [(10 + k, y, x) for k, (y, x) in enumerate(zip(STREAM[0], STREAM[1], strict=True))]  # the SE on frame 10
CLIP = (10 + STREAM[3]["clip"]) * SAMPLES  # the sample at which the clip of the reply starts
PCM = clip(2.9, 0.5)


def test_a_cut_at_a_group_boundary_feeds_what_is_heard():
    # 一人 | で | 東京 | に | 行く | 。 with the groups 一人で, 東京に and 行く。: the user is to hear one token.
    u0, over = place(TIMING.onset_s, STREAM[3]["starts"], 1, CLIP, 0.8)
    c = CLIP + round(0.72 * RATE)  # the sound of 東, the first token of the next group
    assert (u0, over) == (c - round(0.8 * RATE), (u0 // SAMPLES, round(c / SAMPLES) - LEAD))
    rows, pcm, counts = cut(ROWS, PCM, CLIP, TIMING.onset_s, 2.8, SPEC, over)
    assert counts == [2, 2] and rows[-1] == (over[1], SPEC.ss, SPEC.ss) and rows[:-1] == ROWS[: len(rows) - 1]
    assert len(pcm) == round(0.72 * RATE) and pcm[-1] == 0.0 and np.all(pcm[: -round(FADE * RATE)] == 0.5)
    assert place(TIMING.onset_s, STREAM[3]["starts"], 6, CLIP, 0.8) is None  # no group starts behind 。


def test_more_than_two_tokens_that_are_fed_and_not_heard_reject_the_example():
    # 東, 京 and に are fed on the frames 19 to 21 and sound from 0.72 s on: a cut on frame 22 ends the clip there.
    late = dataclasses.replace(TIMING, onset_s=[0.16, 0.56, 0.72, 0.9, 1.2, 2.08, 2.4]).onset_s
    assert cut(ROWS, PCM, CLIP, late, 2.8, SPEC, (12, 22))[2] == [5, 3]  # 京 and に are not heard to their end
    found = cut(ROWS, PCM, CLIP, [0.16, 0.56, 0.9, 1.05, 1.2, 2.08, 2.4], 2.8, SPEC, (12, 22))
    assert isinstance(found, Rejection) and found.reason == "3 tokens fed and not heard"
    assert cut(ROWS, PCM, CLIP, TIMING.onset_s, 2.8, SPEC, (5, 8)).reason == "the user starts before the turn"
    assert cut(ROWS, PCM, CLIP, TIMING.onset_s, 2.8, SPEC, (60, 62)).reason == "the turn ends before the cut"


def test_controls_and_positives_take_the_same_path():
    rows, pcm, counts = cut(ROWS, PCM, CLIP, TIMING.onset_s, 2.8, SPEC)  # a control: no cut
    assert rows == ROWS and counts == [len(REPLY.token_ids)] * 2 and len(pcm) == len(PCM)
    fade = round(FADE * RATE)
    assert pcm[-1] == 0.0 and np.all(np.diff(pcm[-fade:]) < 0) and np.all(pcm[:-fade] == 0.5)
    positive = cut(ROWS, PCM, CLIP, TIMING.onset_s, 2.8, SPEC, place(TIMING.onset_s, [0, 2], 1, CLIP, 0.8)[1])[1]
    assert np.allclose(positive[-fade:], pcm[-fade:])  # the same end, whatever the label


@pytest.mark.parametrize("seed", range(10))
def test_compose_lets_the_user_speak_over_a_turn_and_the_agent_yield(seed):
    turns = dialogue()
    turns[1] = dataclasses.replace(turns[1], heard=2)
    turns[5] = dataclasses.replace(turns[5], heard=1)  # the last turn: nobody speaks over it
    if seed % 2:
        turns[2] = dataclasses.replace(turns[2], kind="stop_phrase", pcm=clip(0.6, 0.25), speech=(0.1, 0.5))
    line = compose(turns, np.random.default_rng(seed), CFG, SPEC, "stage4a")
    assert not replay(line.label, line.fed, SPEC) and line.heard == {"1": [2, 2]}
    kinds = ["user_turn", "agent_turn", "barge_in", "user_turn", "agent_turn", "user_turn", "agent_turn"]
    assert [event["type"] for event in line.events] == kinds
    first, over, user, later = line.events[1:5]
    assert (first["yielded"], first["tokens"], later["yielded"], later["tokens"]) == (True, 2, False, 7)
    assert over["cut_f"] == first["ss_f"] and line.label[first["ss_f"]] == SPEC.ss and later["se_f"] > first["ss_f"]
    low, high = CFG["barge_in"]["overlap_s"]
    cut_at = (first["ss_f"] + LEAD) * SAMPLES  # where the agent's clip ends
    assert low - 0.08 <= (cut_at - user["start_f"] * SAMPLES) / RATE <= high + 0.08 == pytest.approx(1.38)
    assert over["user_f"] == user["start_f"] and np.all(line.agent[cut_at : later["se_f"] * SAMPLES] == 0.0)
    assert line.agent[cut_at - round(FADE * RATE) - 1] == 0.5
    assert CFG["room_tone_dbfs"]["stage4a"][0] <= line.noise_dbfs <= CFG["room_tone_dbfs"]["stage4a"][1]


@pytest.mark.parametrize("seed", range(20))
def test_a_shorter_overlap_of_the_build_is_kept_and_none_is_under_five_frames(seed):
    turns = dialogue()
    turns[1] = dataclasses.replace(turns[1], heard=2)
    spans = []  # frames from the one in which the user starts to the end of the agent's clip
    for asked in ([0.3, 0.8], [0.3, 0.4], [0.0, 0.3]):
        cfg = CFG | {"barge_in": {"overlap_s": asked}}
        line = compose(turns, np.random.default_rng(seed), cfg, SPEC, "stage4a")
        assert not replay(line.label, line.fed, SPEC)
        over = line.events[2] if len(line.events) > 2 else None  # none: the answer is said to its end
        spans.append(over and over["cut_f"] + LEAD - over["user_f"])
        if over:
            fed, heard = line.heard["1"]
            assert fed - heard <= 2 and line.label[over["cut_f"]] == SPEC.ss and over["cut_f"] >= over["user_f"] + 2
            assert np.all(line.agent[(over["cut_f"] + LEAD) * SAMPLES : line.events[4]["se_f"] * SAMPLES] == 0.0)
    # 0.3 to 0.8 s are 4 to 10 frames. The SS is no earlier than two frames behind the user's start and the clip
    # ends LEAD frames behind it: an overlap under 0.4 s becomes one of five frames (the agent says a token or two
    # more), or the cut would leave more than two tokens unheard and nobody speaks over the answer.
    assert 5 <= spans[0] <= 10 and spans[1] == 5 and spans[2] in (5, None)


def test_compose_ends_the_dialogue_where_the_user_cannot_speak_over_the_turn():
    turns = dialogue()
    turns[1] = dataclasses.replace(turns[1], heard=6)  # no group starts behind the sixth token
    line = compose(turns, np.random.default_rng(0), CFG, SPEC)
    assert [event["type"] for event in line.events] == ["user_turn", "agent_turn"] and line.heard == {}
    assert (line.events[1]["yielded"], line.events[1]["tokens"]) == (False, 7)
    turns[1] = dataclasses.replace(turns[1], heard=5)  # 行く comes behind a silence: no place to yield
    assert len(compose(turns, np.random.default_rng(0), CFG, SPEC).events) == 2
