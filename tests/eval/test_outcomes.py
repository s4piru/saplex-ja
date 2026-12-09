"""Tests of `saplex.eval.outcomes`: the row of every item and turn, by the rules of the scores."""

import pytest

from saplex.eval import outcomes


def log(frames, ended):
    """A frame log of `frames` rows in which the ear heard a turn end at the frames `ended`."""
    return [["pad", 9, True, 0.0, 0.0, 0.0, 22, 0.0, int(frame in ended)] for frame in range(frames)]


def conversation(**more):
    # An answer 0.56 s behind the first question, none to the second, and the third one is taken inside it.
    loud = [0] * 28 + [1] * 20 + [0] * 77 + [1] * 20 + [0] * 55
    said = ["", "３時ですね。", "", "はい。"]
    return {"id": "c-0", "turns": [[13, 20], [60, 70], [120, 130]], "loud": loud, "said": said} | more


def test_a_conversation_has_a_row_for_every_question_that_was_to_be_asked():
    rows = outcomes.turns(conversation(frames=log(200, {27, 28, 150})), 4)
    assert [row["turn"] for row in rows] == [0, 1, 2, 3] and {row["id"] for row in rows} == {"c-0"}
    assert [row["answered"] for row in rows] == [True, False, False, False]
    assert rows[0]["delay_s"] == pytest.approx(0.56) and [row["delay_s"] for row in rows[1:]] == [None] * 3
    assert [row["early"] for row in rows] == [False, False, True, False]
    assert [row["text"] for row in rows] == ["３時ですね。", "", "はい。", ""]  # the limit cut the fourth one off
    # The ear heard the turn end behind the first and the third question: there a nudge can act.
    assert [row["nudge"] for row in rows] == [True, False, True, None]
    assert [row["nudge"] for row in outcomes.turns(conversation(frames=None), 3)] == [None] * 3


def test_a_fact_is_right_if_the_text_of_its_turn_has_an_accepted_spelling_after_folding():
    check = {"turn": 0, "type": "time", "answer": ["三時", "3時"], "distance": "same"}
    rows = outcomes.turns(conversation(), 3, [check])
    assert rows[0] | {"delay_s": 0} == {
        "id": "c-0",
        "turn": 0,
        "answered": True,
        "delay_s": 0,
        "early": False,
        "text": "３時ですね。",
        "nudge": None,
        "right": True,  # the digit of full width is the one of the answer
        "type": "time",
        "distance": "same",
    }
    assert all("right" not in row for row in rows[1:])
    late = outcomes.turns(conversation(), 3, [check | {"turn": 2, "distance": "later"}])
    assert late[2]["right"] is False and late[2]["distance"] == "later"
    cut = outcomes.turns(conversation(), 4, [check | {"turn": 3}])
    assert cut[3]["right"] is False  # a question that was not asked has no right answer


def test_the_fact_test_is_scored_by_type_and_by_distance():
    def row(right, kind, distance):
        return {"id": "f", "right": right, "type": kind, "distance": distance}

    rows = [row(True, "number", "same"), row(False, "number", "later"), row(True, "name", "later"), {"id": "f"}]
    assert outcomes.facts(rows) == {
        "items": 3,
        "right": 2,
        "rate": 2 / 3,
        "type": {"name": [1, 1], "number": [1, 2]},
        "distance": {"later": [1, 2], "same": [1, 1]},
    }
    assert outcomes.facts([]) == {"items": 0, "right": 0, "rate": None, "type": {}, "distance": {}}


def test_an_item_with_one_turn_has_the_outcome_of_e3_or_with_a_pause_of_e1():
    trace = {
        "id": "s-1",
        "start": 5,
        "end": 20,
        "pause": None,
        "loud": [0] * 23 + [1] * 20 + [0] * 17,
        "text": "はい。",
    }
    assert outcomes.single(trace) == {
        "id": "s-1",
        "text": "はい。",
        "answered": True,
        "delay_s": pytest.approx(0.16),
        "early": False,
    }
    silent = outcomes.single(trace | {"loud": [0] * 60, "text": ""})
    assert (silent["answered"], silent["delay_s"], silent["early"]) == (False, None, False)
    paused = trace | {"pause": [10, 20], "end": 30}
    assert outcomes.single(paused | {"loud": [0] * 12 + [1] * 20 + [0] * 28}) == {
        "id": "s-1",
        "text": "はい。",
        "taken": True,
        "never": False,
    }
    assert outcomes.single(paused | {"loud": [0] * 60}) == {
        "id": "s-1",
        "text": "はい。",
        "taken": False,
        "never": True,
    }


def test_an_item_of_e4_says_whether_it_was_answered_interruptible_and_stopped():
    plain = {"id": "s-1", "start": 5, "end": 20, "loud": [0] * 25 + [1] * 50 + [0] * 25, "text": "長い答えです。"}
    clip = {"id": "s-1", "at": 38, "clip_frames": 20, "until": 75, "text": "長い"}
    stopped = clip | {"loud": [0] * 25 + [1] * 20 + [0] * 30 + [1] * 20 + [0] * 5}
    assert outcomes.barged(plain, stopped) == {
        "id": "s-1",
        "answered": True,
        "interruptible": True,
        "stopped": True,
        "stop_s": pytest.approx(0.56),
        "responded": True,
        "text": "長い",
    }
    through = outcomes.barged(plain, clip | {"loud": plain["loud"]})
    assert (through["interruptible"], through["stopped"], through["stop_s"], through["responded"]) == (
        True,
        False,
        None,
        False,
    )
    short = plain | {"loud": [0] * 25 + [1] * 20 + [0] * 55}
    assert outcomes.barged(short, None) == {
        "id": "s-1",
        "answered": True,
        "interruptible": False,
        "stopped": False,
        "stop_s": None,
        "responded": False,
        "text": "長い答えです。",
    }
    assert outcomes.barged(plain | {"loud": [0] * 100}, None)["answered"] is False
    assert outcomes.barged(plain, clip | {"at": None, "loud": plain["loud"]})["interruptible"] is False


def test_an_item_of_e5_says_whether_the_answer_continued_behind_the_backchannel():
    plain = {"id": "s-1", "start": 5, "end": 20, "loud": [0] * 25 + [1] * 50 + [0] * 25}
    clip = {"id": "s-1", "at": 38, "clip_frames": 5}
    assert outcomes.backed(plain, clip | {"loud": plain["loud"]}) == {
        "id": "s-1",
        "interruptible": True,
        "continued": True,
    }
    stopped = outcomes.backed(plain, clip | {"loud": [0] * 25 + [1] * 20 + [0] * 55})
    assert stopped == {"id": "s-1", "interruptible": True, "continued": False}
    assert outcomes.backed(plain, None) == {"id": "s-1", "interruptible": False, "continued": False}


def test_an_item_of_e2_counts_its_backchannels_and_those_behind_a_clause():
    loud = [0] * 45 + [1] * 5 + [0] * 50 + [1] * 5 + [0] * 20
    trace = {"id": "m-1", "start": 12, "end": 111, "clauses": [40, 80], "loud": loud}
    assert outcomes.monologue(trace) == {
        "id": "m-1",
        "seconds": pytest.approx(8.0),
        "backchannels": 2,
        "placed": 1,  # 0.4 s behind the first clause; the other one 1.6 s behind the second
        "takeover": False,
    }
    taken = outcomes.monologue(trace | {"loud": [0] * 45 + [1] * 30 + [0] * 50})
    assert (taken["backchannels"], taken["placed"], taken["takeover"]) == (0, 0, True)
