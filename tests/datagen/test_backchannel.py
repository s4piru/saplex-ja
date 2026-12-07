import dataclasses

import numpy as np
import pytest
from test_streams import REPLY, SPEC
from test_timeline import CFG, clip, dialogue

from saplex.datagen.backchannel import EDGE, SPACING, lay, over, sound, spread
from saplex.datagen.encode import RATE, SAMPLES
from saplex.datagen.timeline import compose
from saplex.stream import replay

RULES = CFG["backchannel"]


def said(seconds, before=0.05, level=0.4):
    """A clip of the bank: `seconds` of sound behind `before` s without one, and 0.1 s without one at its end."""
    return np.concatenate([clip(before, 0.0), clip(seconds, level), clip(0.1, 0.0)])


BANK = {"a": [("うん", REPLY.token_ids[:1], said(0.3)), ("はい", REPLY.token_ids[:2], said(0.4))], "u": []}
ENDS = [3.0, 6.5, 9.0, 12.0, 15.5, 18.0, 21.0]  # s at which the clauses of the monologue end, but the last


def monologue():
    """A monologue of 24 s (speech from 0.1 to 23.9 s) with eight clauses, and the reply of the stream tests."""
    ask, answer = dialogue(1, "monologue")
    return [dataclasses.replace(ask, pcm=clip(24.0, 0.25), speech=(0.1, 23.9), ends=ENDS), answer]


def test_sound_is_where_a_clip_is_loud_and_spread_puts_silence_behind_the_clauses():
    assert sound(said(0.3)) == (round(0.05 * RATE), round(0.35 * RATE))
    pcm, marks = spread(clip(3.0, 0.25), [1.0, 2.0], np.random.default_rng(0), [0.5, 0.5])
    assert marks == [RATE, 2 * RATE + RATE // 2] and len(pcm) == 4 * RATE
    assert np.all(pcm[:RATE] == 0.25) and np.all(pcm[RATE : RATE + RATE // 2] == 0.0)
    assert np.all(pcm[marks[1] : marks[1] + RATE // 2] == 0.0) and np.all(pcm[-RATE:] == 0.25)


@pytest.mark.parametrize("seed", range(20))
def test_the_agent_says_backchannels_behind_clauses_and_never_into_its_own_turn(seed):
    line = compose(monologue(), np.random.default_rng(seed), CFG, SPEC, "stage4b", BANK)
    assert not replay(line.label, line.fed, SPEC)  # the label sequence replays cleanly
    user, *backs, answer = line.events
    assert (user["type"], answer["type"]) == ("user_turn", "agent_turn") and len(user["clauses"]) == len(ENDS)
    assert {event["type"] for event in backs} == {"agent_backchannel"}
    low, high = (round(len(ENDS) * share) for share in RULES["share"])
    assert 1 <= len(backs) <= high and low <= high
    quiet = np.ones(len(line.agent), bool)
    for event in backs:
        se, ss = event["se_f"], event["ss_f"]
        tokens = {"うん": 1, "はい": 2}[event["item"]]
        assert line.label[se] == SPEC.se and line.label[ss] == SPEC.ss and ss - se == tokens + 2
        assert line.label[se + 2 : ss] == REPLY.token_ids[:tokens]
        behind = min(se - clause for clause in user["clauses"] if clause <= se)  # frames behind a clause
        assert RULES["after_s"][0] * RATE // SAMPLES <= behind <= RULES["after_s"][1] * RATE // SAMPLES + 1
        assert ss + 2 <= user["end_f"] <= answer["se_f"]  # never into the agent's own turn
        start = (se + 4) * SAMPLES + round(0.05 * RATE)  # the sound: five frames behind the SE
        assert np.all(line.agent[start : start + round(0.3 * RATE)] == 0.4) and line.agent[start - 1] == 0.0
        quiet[start : start + round(0.4 * RATE)] = False
    starts = [(event["se_f"] + 4) * SAMPLES for event in backs]
    assert all(b - a >= (0.3 + SPACING) * RATE for a, b in zip(starts, starts[1:], strict=False))  # spacing
    assert np.all(line.agent[: answer["se_f"] * SAMPLES][quiet[: answer["se_f"] * SAMPLES]] == 0.0)
    gaps = [np.abs(line.user[(clause + 1) * SAMPLES : (clause + 2) * SAMPLES]).max() for clause in user["clauses"]]
    assert max(gaps) < 0.01  # behind every clause the user is silent for the gap, 0.2 s at least
    assert CFG["room_tone_dbfs"]["stage4b"][0] <= line.noise_dbfs <= CFG["room_tone_dbfs"]["stage4b"][1]


def test_backchannels_keep_their_spacing_and_their_bounds():
    rng, every = np.random.default_rng(0), RULES | {"share": [1.0, 1.0], "after_s": [0.1, 0.1]}
    ends = [round(second * RATE) for second in (2.0, 2.5, 3.0, 5.0, 9.6)]
    found = lay(ends, BANK["a"][:1], rng, every, SPEC, 0, 125)
    assert [rows[0][0] for rows, _, _, _ in found] == [26, 63]  # 2.5 and 3.0 s are too near, 9.6 s is too late
    assert [(len(rows), item) for rows, _, _, item in found] == [(4, "うん")] * 2
    rows, start, pcm, _ = found[0]
    se, epad, ss = (SPEC.se, SPEC.se, 5), (-100, SPEC.epad, 0), (SPEC.ss, SPEC.ss, 4)
    assert [row[1:] for row in rows] == [se, epad, (11, 11, 2), ss]
    assert start == (26 + 4) * SAMPLES and pcm is BANK["a"][0][2]
    assert lay(ends, BANK["a"][:1], rng, every, SPEC, 27, 125)[0][0][0][0] == 32  # not before the frame `first`
    assert lay(ends, [], rng, every, SPEC, 0, 125) == [] and lay([], BANK["a"], rng, every, SPEC, 0, 125) == []


def test_the_user_says_a_backchannel_over_an_answer_that_goes_on_unchanged():
    always = RULES | {"user_prob": 1.0, "user_min_s": 2.0, "after_s": [0.45, 0.5]}
    turns, bank = dialogue(1), {"a": [], "u": [("うん", said(0.3, level=0.2))]}
    plain = compose(turns, np.random.default_rng(3), CFG, SPEC, "stage4b")
    line = compose(turns, np.random.default_rng(3), CFG | {"backchannel": always}, SPEC, "stage4b", bank)
    assert line.label == plain.label and np.array_equal(line.agent, plain.agent)  # the answer continues unchanged
    user, answer, aside = line.events
    assert aside["type"] == "user_aizuchi" and aside["item"] == "うん" and [user, answer] == plain.events
    start = (answer["se_f"] + turns[1].stream[3]["clip"]) * SAMPLES  # the clip of the answer
    first, last = (start + round(second * RATE) for second in turns[1].speech)
    begins = aside["start_f"] * SAMPLES
    assert first + EDGE * RATE <= begins + SAMPLES and aside["end_f"] * SAMPLES <= last - EDGE * RATE + 0.1 * RATE
    assert np.abs(line.user[begins + SAMPLES : begins + 2 * SAMPLES]).max() > 0.15  # it sounds on the user's channel
    # An answer that is too short, a bank without the voice, an answer that the user speaks over: none.
    onsets, starts, speech = turns[1].onsets, turns[1].stream[3]["starts"], turns[1].speech
    rng = np.random.default_rng(0)
    assert over(onsets, starts, speech, bank["u"], rng, always | {"user_min_s": 3.0}) is None
    assert over(onsets, starts, speech, [], rng, always) is None
    assert over(onsets, starts, speech, bank["u"], rng, always | {"user_prob": 0.0}) is None
    spoken = dialogue(2)
    spoken[1] = dataclasses.replace(spoken[1], heard=2)
    line = compose(spoken, np.random.default_rng(3), CFG | {"backchannel": always}, SPEC, "stage4a", bank)
    assert [event["type"] for event in line.events][:3] == ["user_turn", "agent_turn", "barge_in"]
