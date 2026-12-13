"""Tests of `saplex.eval.chain`, E11: when the next question is due, a conversation, and the scores by turn."""

import numpy as np
import pytest

from saplex.eval import chain
from saplex.serve.engines.base import StepOut

FRAME = 1920


class Engine:
    """Says for every frame what `script` has for it: 1 for speech with a token, 0 for the noise of a codec."""

    name, frame_samples = "scripted", FRAME

    def __init__(self, script=()):
        self.script, self.heard, self.seeds = list(script), [], []

    def start(self, seed):
        self.seeds.append(seed)

    def step(self, pcm):
        speaks = len(self.heard) < len(self.script) and self.script[len(self.heard)]
        self.heard.append(float(np.abs(pcm).max()))
        return StepOut(np.full(FRAME, 0.5 if speaks else 0.01, np.float32), 7 if speaks else None, "none")

    def token_text(self, token):
        return "あ"


def test_a_fixed_gap_counts_the_frames_of_silence_between_two_questions():
    assert not chain.due([0] * 85, 5, 10, 75) and not chain.due([1] * 85, 5, 10, 75)
    assert chain.due([0] * 86, 5, 10, 75) and chain.due([1] * 86, 5, 10, 75)  # whatever the agent does


def test_the_closed_loop_waits_for_the_end_of_the_answer_or_for_seven_seconds_without_one():
    quiet = [0] * 11
    assert not chain.due(quiet + [0] * (chain.WAIT - 1), 5, 10) and chain.due(quiet + [0] * chain.WAIT, 5, 10)
    answer = quiet + [0, 1, 1, 1]  # the last sound at frame 14
    assert not chain.due(answer + [0] * (chain.QUIET - 1), 5, 10) and chain.due(answer + [0] * chain.QUIET, 5, 10)
    early = [0] * 7 + [1] + [0] * 3  # a start inside the question that stops there is no answer: seven seconds
    assert not chain.due(early + [0] * (chain.WAIT - 1), 5, 10) and chain.due(early + [0] * chain.WAIT, 5, 10)
    across = [0] * 9 + [1] * 4  # one that goes on behind the question is: its last sound at frame 12
    assert not chain.due(across + [0] * (chain.QUIET - 1), 5, 10) and chain.due(across + [0] * chain.QUIET, 5, 10)
    last = [0] * 10 + [1]  # the question's last frame is inside it, the frame behind it is not
    assert not chain.due(last + [0] * (chain.WAIT - 1), 5, 10) and chain.due(last + [0] * chain.WAIT, 5, 10)
    first = [0] * 11 + [1]
    assert not chain.due(first + [0] * (chain.QUIET - 1), 5, 10) and chain.due(first + [0] * chain.QUIET, 5, 10)
    before = [1] * 5 + [0] * 6  # one before the question does not
    assert not chain.due(before + [0] * 30, 5, 10)
    endless = quiet + [1] * (chain.LONG - 1)
    assert not chain.due(endless, 5, 10) and chain.due(endless + [1], 5, 10)  # an answer that does not end


def test_a_conversation_speaks_the_clips_into_silence_and_ends_eight_seconds_behind_the_last():
    clips = [np.full(3 * FRAME, 0.5, np.float32), np.full(2 * FRAME + 100, 0.25, np.float32)]
    # The agent answers the first question from frame 18 to 37 and says nothing to the second.
    engine = Engine([0] * 18 + [1] * 20)
    trace = chain.converse(engine, clips, seed=4)
    first, second = [13, 15], [38 + chain.QUIET, 38 + chain.QUIET + 2]  # the part of a frame at the end is spoken
    assert trace["turns"] == [first, second] and engine.seeds == [4]
    assert len(trace["loud"]) == second[1] + chain.TAIL + 1 and sum(trace["loud"]) == 20
    assert trace["said"] == ["", "あ" * 20, ""] and trace["frames"] is None
    assert trace["user"][12:17] == [0, 16384, 16384, 16384, 0] and trace["user"][second[0]] == 8192
    heard = engine.heard
    assert set(heard[:13]) == {0.0} and heard[13:16] == [0.5] * 3 and set(heard[16 : second[0]]) == {0.0}
    assert heard[second[0] : second[1] + 1] == [0.25] * 3 and set(heard[second[1] + 1 :]) == {0.0}
    watched = Engine()
    watched.frames = [["none", 20, True, 0.5, 1.5, 2.5, 22, 0.1]]  # an engine that keeps a log of its frames
    fixed = chain.converse(watched, clips, gap=75, lead=100)  # a visitor who waits 8 s before the first question
    assert fixed["turns"] == [[100, 102], [178, 180]] and fixed["frames"] is watched.frames


def test_a_conversation_ends_at_the_limit_of_a_session_and_a_question_that_it_cut_off_was_not_asked(monkeypatch):
    monkeypatch.setattr(chain, "LIMIT", 30)
    trace = chain.converse(Engine(), [np.full(3 * FRAME, 0.5, np.float32), np.full(9 * FRAME, 0.5, np.float32)], gap=6)
    assert trace["turns"] == [[13, 15]] and len(trace["loud"]) == 30 and trace["said"] == ["", ""]


def test_e11_scores_every_turn_by_the_answers_behind_it_and_before_the_next_question():
    def trace(turns, answers):
        loud = [0] * 400
        for first, frames in answers:
            loud[first : first + frames] = [1] * frames
        return {"turns": turns, "loud": loud}

    turns = [[13, 40], [100, 130], [200, 230]]
    traces = [
        trace(turns, [(45, 30), (133, 30), (232, 30)]),  # every question answered: 4, 2 and 1 frames behind it
        trace(turns, [(52, 30), (120, 60), (240, 5)]),  # the second inside the question, the third too short
        trace(turns[:2], [(43, 20)]),  # two questions, and nothing to the second
    ]
    found = chain.e11(traces)
    assert found["conversations"] == 3 and found["all_answered"] == 1
    first, second, third = found["turns"]
    assert first == {"asked": 3, "answered": 3, "rate": 1.0, "early": 0} | {
        "delay_s": {"p50": pytest.approx(0.32), "p90": pytest.approx(0.88)}
    }
    assert (second["asked"], second["answered"], second["early"]) == (3, 1, 1)
    assert second["rate"] == pytest.approx(1 / 3)
    assert third == {"asked": 2, "answered": 1, "rate": 0.5, "early": 0} | {
        "delay_s": {"p50": pytest.approx(0.08), "p90": pytest.approx(0.08)}
    }
    assert chain.e11([]) == {"conversations": 0, "all_answered": 0, "turns": []}
