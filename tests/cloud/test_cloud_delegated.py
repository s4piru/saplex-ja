"""Tests of `saplex.cloud.delegated` with a stand-in for the engine. CPU only, no torch."""

import types

import numpy as np
import pytest
from test_cloud_profile_step import Engine

from saplex.cloud import delegated
from saplex.serve.engines.script import CONFIRMED, SCRIPT

RATE, FRAME = delegated.RATE, delegated.FRAME


def clip(seconds, level=0.5):
    return np.full(int(seconds * RATE), level, np.float32)


def test_a_turn_is_whole_clips_a_gap_apart_until_it_is_about_as_long_as_asked():
    clips = [clip(2.0), clip(3.0), clip(4.0), clip(1.0)]
    turn = delegated.joined(clips, 3.0)
    assert len(turn) == 2 * RATE and len(clips) == 3  # 2 s are the 3 s less one
    turn = delegated.joined(clips, 8.0)
    assert len(turn) == int(7.16 * RATE) and not turn[3 * RATE : int(3.16 * RATE)].any() and len(clips) == 1
    assert len(delegated.joined(clips, 8.0)) == RATE and clips == []  # no clip is left: what there is


def test_a_conversation_is_laid_out_with_quiet_behind_every_turn_and_knows_where_each_ends():
    quiet = clip(0.1, 0.001)  # below what the engine takes for speech
    turns = [np.concatenate([clip(1.0), quiet]), np.concatenate([quiet, clip(0.5), quiet])]
    pcm, ends = delegated.laid(turns, first=2.0, rest=3.0)
    assert len(pcm) == int((2 + 1.1 + 3 + 0.7 + 3) * RATE)
    assert ends == [37, 83]  # 2 s to 3 s is in the frames 25 to 37; 6.2 s to 6.7 s ends in frame 83
    frames = np.abs(pcm[: len(pcm) // FRAME * FRAME].reshape(-1, FRAME)).max(1) > 1 / 128
    assert frames[37] and not frames[38:76].any() and frames[83] and not frames[84:].any()


def test_a_conversation_gives_the_head_its_time_and_notes_what_the_mouth_was_fed(monkeypatch):
    class Headed(Engine):
        def __init__(self):
            super().__init__()
            self.beside = types.SimpleNamespace(feed=lambda token: None, asked=False, dead=False)
            self.rested, self.asked = [], []

        def start(self, seed, deltas=None, head=True):
            super().start(seed, deltas)
            self.calls[-1] += (head,)

        def rest(self, seconds):
            self.rested.append(seconds)
            self.asked.append(self.beside.asked)
            self.beside.dead = len(self.rested) == 6  # the head fails before the last frame
            if len(self.rested) in (3, 4):  # a position between the second frame and the third, and one more
                self.beside.feed(len(self.rested))

        def report(self):
            pass

    engine = Headed()
    feed = engine.beside.feed
    left, times, fed = delegated.held(engine, np.zeros(6 * FRAME, np.float32), 3, asked={2}, head=False)
    assert engine.calls == [("start", 3, None, False)] and engine.beside.feed is feed
    assert left["fed"] == [20, 20, 7, 20, 20, 7] and len(times["step"]) == len(times["late"]) == 6 and times["dead"]
    assert all(0 <= late < 20 for late in times["late"]) and all(seconds <= 0.08 for seconds in engine.rested)
    assert engine.asked == [False, False, False, True, True, True]  # behind the step of frame 2
    assert [token for _, token in fed] == [3, 4]
    assert 0.08 < fed[0][0] < 0.16 < fed[1][0] < 0.24  # the seconds since the first frame was due


def test_the_scripts_of_a_conversation_are_timed_from_the_end_of_their_turns():
    tokens = {7: "は".encode(), 8: "い".encode()}
    fed = [(1.0, SCRIPT), (1.1, 7), (1.2, 8), (1.3, CONFIRMED), (5.0, SCRIPT), (5.2, 8)]
    rows = delegated.scripts(fed, [4, 49, 99], tokens)  # the turns end at 0.4 s, 4 s and 8 s
    assert rows == [
        {"first": 0.7, "confirmed": 0.9, "ids": [7, 8], "text": "はい"},
        {"first": 1.2, "confirmed": None, "ids": [8], "text": "い"},  # a script that was left open
        {"first": None, "confirmed": None, "ids": [], "text": ""},  # a turn without one
    ]
    assert delegated.middle(rows, "first") == {"median": 1.2, "count": 2, "of": 3}
    assert delegated.middle(rows[2:], "confirmed") == {"median": None, "count": 0, "of": 1}


def test_the_numbers_of_the_steps_count_those_that_are_done_a_frame_late():
    times = [{"step": [50.0, 52.0], "late": [0.5, 30.0]}, {"step": [79.0], "late": [0.9]}]
    found = delegated.numbers(times)
    assert found["steps"] == 3 and found["over_80"] == 1 and found["step"]["p50"] == 52.0
    assert found["done"]["max"] == pytest.approx(82.0) and found["late"]["max"] == 30.0
