import dataclasses

import numpy as np
import pytest
from test_streams import REPLY, SPEC, TIMING
from test_timeline import CFG, NARROW, STREAM, clip, dialogue

from saplex.datagen.barge_in import FADE, LEFT, cut, place
from saplex.datagen.encode import RATE, SAMPLES
from saplex.datagen.schema import TokenTiming
from saplex.datagen.streams import LEAD, Rejection, build_stream
from saplex.datagen.timeline import Turn, compose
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
    # The draws of these seeds with the delay table of main (NARROW): the wide one draws the overlap from another
    # state, and a short one may feed a token more (0.308 s with seed 0: `test_a_shorter_overlap_...` below).
    line = compose(turns, np.random.default_rng(seed), CFG | NARROW, SPEC, "stage4a")
    assert not replay(line.label, line.fed, SPEC) and line.heard == {"1": [2, 2]}
    kinds = ["user_turn", "agent_turn", "barge_in", "user_turn", "agent_turn", "user_turn", "agent_turn"]
    assert [event["type"] for event in line.events] == kinds
    first, over, user, later = line.events[1:5]
    assert (first["yielded"], first["tokens"], later["yielded"], later["tokens"]) == (True, 2, False, 7)
    assert over["cut_f"] == first["ss_f"] and line.label[first["ss_f"]] == SPEC.ss and later["se_f"] > first["ss_f"]
    low, high = CFG["barge_in"]["overlap_s"]
    cut_at = (first["ss_f"] + LEAD) * SAMPLES  # where the agent's clip ends
    assert low - 0.08 <= (cut_at - user["start_f"] * SAMPLES) / RATE <= high + 0.08 == pytest.approx(0.88)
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


ONSETS = [0.16 + 0.24 * k for k in range(14)]  # a reply of 14 tokens, a group behind every second one
LONG = build_stream(
    dataclasses.replace(REPLY, token_ids=list(range(11, 25))),
    TokenTiming(ONSETS, [2, 4, 6, 8, 10, 12], [1, 3, 5, 7, 9, 11, 13], [], 1.0),
    SPEC,
    {},
)
RULES = CFG["barge_in"]
OPENING = np.concatenate([clip(0.05, 0.0), clip(0.3, 0.4), clip(0.1, 0.0)])  # 0.05 s before its sound


def long(turns, cut=None):
    """`turns` with every reply of 14 tokens, 3.7 s of sound, whose continuation fits, and the silence `cut` in every
    user turn."""
    answer = Turn("agent", "statement", clip(3.7, 0.5), (0.16, 3.5), stream=LONG, onsets=ONSETS, fits=True)
    return [answer if turn.role == "agent" else dataclasses.replace(turn, cut=cut) for turn in turns]


def test_a_drawn_place_lies_in_its_share_of_the_answer_leaves_its_end_unsaid_and_keeps_its_lead():
    starts = LONG[3]["starts"]
    for seed in range(40):
        u0, (u0_f, c_f) = place(ONSETS, starts, None, CLIP, 0.5, np.random.default_rng(seed), RULES["start"])
        said = sum(CLIP + round(onset * RATE) < u0 for onset in ONSETS) / len(ONSETS)
        group = ONSETS.index(next(o for o in ONSETS if CLIP + round(o * RATE) == u0 + round(0.5 * RATE)))
        assert RULES["start"][0] <= said <= RULES["start"][1] and group <= len(ONSETS) - LEFT and u0_f == u0 // SAMPLES
        wide = [
            place(ONSETS, starts, None, CLIP, 0.5, np.random.default_rng(seed), (0.0, 1.0), lead) for lead in (0, 0.3)
        ]
        assert wide[0][0] - wide[1][0] == round(0.3 * RATE) and wide[0][1][1] == wide[1][1][1]  # earlier, same cut
    assert place(ONSETS, starts, None, CLIP, 0.5, np.random.default_rng(0), (0.95, 1.0)) is None
    assert place(TIMING.onset_s, [0, 2, 5], None, CLIP, 0.3, np.random.default_rng(0), RULES["start"]) is None


def test_compose_speaks_over_about_prob_of_the_answers_never_before_a_short_turn_and_goes_on_after_a_failure():
    always = CFG | {"thinking_pause": {"prob": 1.0, "dur_s": [1.0, 1.0]}}
    over, behind, starts = 0, 0, []
    for seed in range(300):
        turns = long(dialogue(4), [(0.9, 1.1)])
        turns[4] = dataclasses.replace(turns[4], kind="short", cut=None)
        line = compose(turns, np.random.default_rng(seed), always, SPEC, "stage4a", None, True)
        assert not replay(line.label, line.fed, SPEC)
        events, behind = line.events, behind + 3
        for k, event in enumerate(events):
            if event["type"] != "barge_in":
                continue
            answer, user, n = events[k - 1], events[k + 1], sum(e["type"] == "agent_turn" for e in events[:k])
            assert n != 2 and user["pause"] == [] and answer["yielded"] and answer["tokens"] < len(ONSETS) - 2
            fed, heard = line.heard[str(k - 1)]
            assert fed - heard <= 2 and line.label[event["cut_f"]] == SPEC.ss and user["start_f"] == event["user_f"]
            low, high = RULES["overlap_s"]
            assert low - 0.08 <= (event["cut_f"] + LEAD - event["user_f"]) * SAMPLES / RATE <= high + 0.08
            over, starts = over + 1, [*starts, event["start"]]
        users = [(e, events[k - 1]["type"]) for k, e in enumerate(events) if e["type"] == "user_turn"]
        assert all(e["pause"] for e, before in users if before != "barge_in" and e["kind"] != "short")  # prob 1
    assert abs(over / behind - RULES["prob"]) < 0.05 and min(starts) >= 0.35 and max(starts) <= 0.70
    turns = long(dialogue(3))
    turns[1] = dataclasses.replace(dialogue(1)[1], fits=True)  # 7 tokens: nowhere to speak over it; said whole
    line = compose(
        turns, np.random.default_rng(1), CFG | {"barge_in": RULES | {"prob": 1.0}}, SPEC, "stage4a", None, True
    )
    answers = [event for event in line.events if event["type"] == "agent_turn"]
    assert len(answers) == 3 and not answers[0]["yielded"] and answers[1]["yielded"] and not answers[2]["yielded"]
    assert (
        compose(turns, np.random.default_rng(1), CFG, SPEC, "stage4a").events
        == compose(turns, np.random.default_rng(1), CFG | {"barge_in": RULES | {"prob": 1.0}}, SPEC, "stage4a").events
    )  # without `barge` nothing is drawn


def test_a_recorded_pause_of_a_turn_that_speaks_over_an_answer_holds_only_frames_where_the_agent_is_silent():
    held = 0
    for seed in range(40):
        plain = long(dialogue(4))
        if seed % 2:  # a barge-in that the text planned, on the first answer
            plain[1] = dataclasses.replace(dialogue(1)[1], heard=2)
        turns = [dataclasses.replace(turn, natural=(0.3, 1.0)) if turn.role == "user" else turn for turn in plain]
        line, before = (
            compose(said, np.random.default_rng(seed), CFG, SPEC, "stage4a", None, True) for said in (turns, plain)
        )
        for k, event in enumerate(line.events):
            if event["type"] == "barge_in":  # the pause begins once the agent is silent again
                assert all(first >= event["cut_f"] + 2 for first, _ in line.events[k + 1]["pause"])
                held += bool(line.events[k + 1]["pause"])
            for first, last in event.get("pause", []):
                assert line.label[first:last] == [SPEC.pad] * (last - first)
        assert [{k: v for k, v in event.items() if k != "pause"} for event in line.events] == [
            {k: v for k, v in event.items() if k != "pause"} for event in before.events
        ] and line.label == before.label  # the same draws: only the pauses are new
    assert held > 10  # the part of a pause behind the agent's SS is kept


@pytest.mark.parametrize("seed", range(10))
def test_the_halves_of_a_pair_have_the_opening_in_one_place_and_only_one_yields(seed):
    quiet = CFG | {"room_tone_dbfs": {"stage4a": [-120.0, -120.0]}, "barge_in": RULES | {"prob": 1.0}}
    turns = long(dialogue(2))
    y, k = (
        compose(turns, np.random.default_rng(seed), quiet, SPEC, "stage4a", None, True, (half, "うん", OPENING))
        for half in ("yield", "keep")
    )
    barge, words = y.events[2], y.events[3]
    assert barge["opening"] == words["opening"] == "うん" and barge["pair"] and words["pair"]
    assert words["start_f"] == barge["user_f"] and y.events[1]["yielded"]
    sound = np.flatnonzero(np.abs(y.user - 0.4) < 0.01)[0]  # the opening sounds from u0
    assert sound // SAMPLES == barge["user_f"]
    follows = sound + round(0.4 * RATE)  # the clip of the next turn right behind the opening, its words 0.1 s later
    assert np.all(np.abs(y.user[follows : follows + RATE // 2] - 0.25) < 0.01)
    cut_at = (y.events[1]["ss_f"] + LEAD) * SAMPLES
    assert RULES["overlap_s"][0] - 0.08 <= (cut_at - follows - round(0.1 * RATE)) / RATE <= RULES["overlap_s"][1] + 0.08
    answer, aside = k.events[1], k.events[2]
    assert not answer["yielded"] and answer["tokens"] == len(ONSETS)
    assert aside == {
        "type": "user_aizuchi",
        "start_f": aside["start_f"],
        "end_f": aside["end_f"],
        "item": "うん",
        "pair": True,
    }
    assert np.flatnonzero(np.abs(k.user - 0.4) < 0.01)[0] == sound and y.events[0] == k.events[0]
    assert "barge_in" not in [event["type"] for event in k.events[:3]]


def test_a_share_stop_of_the_drawn_barge_ins_opens_with_a_stop_phrase_and_the_overlap_counts_from_it():
    quiet = CFG | {"room_tone_dbfs": {"stage4a": [-120.0, -120.0]}}
    bank = {"a": [], "u": [], "stop": [("ちょっと待って", OPENING)]}
    drawn, opened = 0, 0
    for seed in range(400):
        line = compose(long(dialogue(2)), np.random.default_rng(seed), quiet, SPEC, "stage4a", bank, True)
        for k, event in enumerate(line.events):
            if event["type"] == "barge_in":
                drawn += 1
                if "opening" in event:
                    opened += 1
                    sound = np.flatnonzero(np.abs(line.user - 0.4) < 0.01)[0]
                    assert sound // SAMPLES == event["user_f"] == line.events[k + 1]["start_f"]
                    assert line.events[k + 1]["opening"] == "ちょっと待って" and "pair" not in event
                    behind = sound + round(0.4 * RATE)  # the next turn right behind it
                    assert np.all(np.abs(line.user[behind : behind + RATE // 2] - 0.25) < 0.01)
    assert abs(opened / drawn - RULES["stop"]) < 0.05


def test_a_drawn_barge_in_comes_only_on_an_answer_whose_continuation_fits():
    every = CFG | {"barge_in": RULES | {"prob": 1.0}}
    yielded = []
    for seed in range(20):
        turns = long(dialogue(3))
        turns[1] = dataclasses.replace(turns[1], fits=False)  # what the script says behind it needs the whole answer
        line = compose(turns, np.random.default_rng(seed), every, SPEC, "stage4a", None, True)
        yielded.append([event["yielded"] for event in line.events if event["type"] == "agent_turn"])
    assert {first for first, *_ in yielded} == {False} and sum(second for _, second, _ in yielded) >= 15


@pytest.mark.parametrize("seed", range(10))
def test_a_pair_goes_on_to_the_next_drawn_answer_where_the_first_cannot_be_placed(seed):
    quiet = CFG | {"room_tone_dbfs": {"stage4a": [-120.0, -120.0]}, "barge_in": RULES | {"prob": 1.0}}
    turns = long(dialogue(3))
    turns[1] = dataclasses.replace(dialogue(1)[1], fits=True)  # 7 tokens: no place for the opening
    y, k = (
        compose(turns, np.random.default_rng(seed), quiet, SPEC, "stage4a", None, True, (half, "うん", OPENING))
        for half in ("yield", "keep")
    )
    assert not y.events[1]["yielded"] and y.events[3]["yielded"] and y.events[:3] == k.events[:3]
    assert y.events[4]["type"] == "barge_in" and y.events[4]["pair"] and y.events[4]["opening"] == "うん"
    assert k.events[3]["tokens"] == len(ONSETS) and k.events[4]["type"] == "user_aizuchi" and k.events[4]["pair"]


def test_the_halves_of_a_pair_have_the_same_room_tone_up_to_the_place():
    every = CFG | {"barge_in": RULES | {"prob": 1.0}}  # the room tone of the table
    for seed in range(10):
        y, k = (
            compose(
                long(dialogue(2)),
                np.random.default_rng(seed),
                every,
                SPEC,
                "stage4a",
                None,
                True,
                (half, "うん", OPENING),
            )
            for half in ("yield", "keep")
        )
        start = y.events[2]["user_f"] * SAMPLES
        assert y.noise_dbfs == k.noise_dbfs and len(y.user) != len(k.user)
        np.testing.assert_allclose(y.user[:start], k.user[:start], atol=1e-4)  # it is scaled over the whole record


def test_a_drawn_barge_in_leaves_left_tokens_unsaid_where_its_ss_comes_behind_the_place():
    onsets = [0.183, 0.361, 0.635, 0.715, 0.84, 1.233, 1.398, 1.598]  # groups from the tokens 0, 5, 6 and 7
    reply = dataclasses.replace(REPLY, token_ids=list(range(11, 19)))
    stream = build_stream(reply, TokenTiming(onsets, [5, 6, 7], [], [], 1.0), SPEC, {})
    answer = Turn("agent", "statement", clip(1.9, 0.5), (0.183, 1.8), stream=stream, onsets=onsets, fits=True)
    yielded = {}
    for overlap in ([0.31, 0.31], RULES["overlap_s"]):  # the SS two frames behind the user's start feeds token 5
        every = CFG | {"barge_in": RULES | {"prob": 1.0, "overlap_s": overlap}}
        yielded[overlap[1]] = 0
        for seed in range(100):
            turns = [answer if turn.role == "agent" else turn for turn in dialogue(2)]
            first = compose(turns, np.random.default_rng(seed), every, SPEC, "stage4a", None, True).events[1]
            assert len(onsets) - first["tokens"] >= LEFT or not first["yielded"]
            yielded[overlap[1]] += first["yielded"]
    assert yielded[0.31] == 0 and yielded[RULES["overlap_s"][1]] >= 30
