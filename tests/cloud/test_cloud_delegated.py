"""Tests of `saplex.cloud.delegated` with a stand-in for the engine. CPU only, no torch."""

import json
import sys
import time
import types
from collections import deque

import numpy as np
import pytest
from test_cloud_profile_step import Engine

from saplex.cloud import colocate, delegated, profile_step
from saplex.serve.engines import paper_ja
from saplex.serve.engines.script import CONFIRMED, END, SCRIPT, Turn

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
    assert delegated.scripts(fed, [], tokens) == []  # a conversation in which no turn is delegated
    assert delegated.middle(rows, "first") == {"median": 1.2, "count": 2, "of": 3}
    assert delegated.middle(rows[2:], "confirmed") == {"median": None, "count": 0, "of": 1}


def test_the_numbers_of_the_steps_count_those_that_are_done_a_frame_late():
    times = [{"step": [50.0, 52.0], "late": [0.5, 30.0]}, {"step": [79.0], "late": [0.9]}]
    found = delegated.numbers(times)
    assert found["steps"] == 3 and found["over_80"] == 1 and found["step"]["p50"] == 52.0
    assert found["done"]["max"] == pytest.approx(82.0) and found["late"]["max"] == 30.0


@pytest.fixture
def job(tmp_path, monkeypatch):
    """What `main` runs on, as stand-ins: the engine with its head, the sets and a conversation (`held`), in
    which every delegated turn gets a script of two tokens 0.8 s behind its end. Returns the arguments of `main`
    and what was held."""
    seen = {"hear": deque([0.016]), "step": deque()}
    head = types.SimpleNamespace(prefix=298, graph=object())
    beside = types.SimpleNamespace(head=head, costs={"hear": 0.02}, seen=seen, prefill=True)
    core = types.SimpleNamespace(run=lambda call, *args: call(*args))
    engine = types.SimpleNamespace(close=lambda: calls.append("close"), _engine=core, tokens={}, beside=None)
    engine.open = lambda: calls.append("open")
    engine._head = lambda: vars(engine).update(beside=beside, built=engine._persona)
    calls, left = [], dict.fromkeys(profile_step.FIELDS, [1])

    def held(engine, pcm, seed, asked=(), head=True):
        calls.append((round(len(pcm) / RATE), seed, len(asked), head, beside.prefill))
        if len(calls) == 3:
            raise RuntimeError("no room")
        seen["hear"].append(0.018)
        ends = [(frame - delegated.ASKED + 1) * FRAME / RATE for frame in sorted(asked)]
        fed = [(end + 0.8 + k / 10, token) for end in ends for k, token in enumerate((SCRIPT, 7, 8, CONFIRMED))]
        return left, {"step": [50.0, 52.0], "late": [1.0, 1.0], "dead": False}, fed

    def item(distance, clips):
        check = {"turn": clips - 1, "type": "topic", "answer": ["書道"], "distance": distance}
        return {"id": f"{distance}-{clips}", "clips": [{"pcm": clip(2.0)} for _ in range(clips)], "checks": [check]}

    stored = {
        "e11": {"items": [{"clips": [{"pcm": clip(2.0)} for _ in range(5)]} for _ in range(24)]},
        "facts": {"items": [item("same", 1), item("next", 2), item("next", 2), item("later", 3)]},
    }
    (tmp_path / "outputs.json").write_text(json.dumps([left] * 3), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", lambda profile: engine)
    monkeypatch.setattr(delegated, "held", held)
    alone = lambda engine, heard: (calls.append(("alone", len(heard), engine.beside)), ([left] * 3, {"steps": 9}))[1]  # noqa: E731
    monkeypatch.setattr(colocate, "held", alone)
    monkeypatch.setattr(delegated, "same_position", lambda engine: {"cosine": 1.0})
    monkeypatch.setattr(delegated.sets, "find", lambda name: name)
    monkeypatch.setattr(delegated.sets, "load", lambda name: stored[name])
    monkeypatch.setattr(colocate, "memory", lambda: {"free": 30.0})
    monkeypatch.setattr(colocate, "STORED", str(tmp_path / "outputs.json"))
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": [clip(1.0)]}] * count)
    monkeypatch.setattr("saplex.cloud.japanese.text", lambda tokens, ids: "書道です" if ids else "")
    tokenizer = types.SimpleNamespace(convert_ids_to_tokens=lambda ids: [str(one) for one in ids])
    monkeypatch.setattr("saplex.cloud.japanese.tokenizer", lambda: tokenizer)
    args = {"out": str(tmp_path), "questions": "/runs/ojt", "e11": "e11", "facts": "facts", "persona": "話し相手です。"}
    return args, calls, engine


def test_main_writes_a_row_after_another_and_goes_on_behind_one_that_fails(tmp_path, job):
    args, calls, engine = job
    delegated.main(**args, deadline=time.time() + 1e6)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    rows = result.pop("rows")
    names = ["3s/prefill", "3s/late", "8s/prefill", "8s/late", "15s/prefill", "15s/late", "facts/next", "facts/later"]
    assert list(rows) == ["alone", "off", "unasked", "worst", "off/after", *names]
    # The mouth alone before the head is built: the engine is opened without it, and it is put there behind.
    assert calls[:2] == ["open", ("alone", 3, None)] and engine.built == "話し相手です。"
    assert rows["alone"] == {"steps": 9, "differs_stored": []}
    # The same conversations without the head and with one that is never asked: what the mouth alone left.
    del calls[:2]
    assert calls[0] == (60, 1, 0, False, True) and rows["off"] == {"error": "RuntimeError: no room"}
    assert calls[1:4] == [(60, 1 + k, 0, True, True) for k in range(3)]
    assert rows["unasked"]["differs"] == [] and "first_s" not in rows["unasked"] and rows["unasked"]["steps"] == 6
    # The worst case: four turns that fill the cache. Behind it, the conversations without the head again.
    assert calls[4] == (152, 1, 4, True, True)  # 2 + 3 x 31.5 + 20 + 4 x 9 s
    assert calls[5:8] == [(60, 1 + k, 0, False, True) for k in range(3)] and rows["off/after"]["differs"] == []
    # Then the lengths, each with the prefill and without.
    del calls[:8]
    assert [call[4] for call in calls[:6]] == [True, False] * 3 and calls[-1] == "close"
    assert result["same_ids"] == {"3": True, "8": True, "15": True} and result["turn_s"]["3"] == [2.0] * 4
    worst = rows["worst"]
    assert worst["first_s"] == {"median": 0.9, "count": 4, "of": 4} and worst["confirmed_s"]["median"] == 1.1
    assert worst["tokens"] == [2] * 4 and worst["scripts"][0][0]["ids"] == [7, 8] and worst["dead"] == 0
    assert worst["slice_ms"] == {"hear": {"p50": 18.0, "p90": 18.0, "p99": 18.0, "mean": 18.0, "max": 18.0, "count": 1}}
    # A fact of an earlier turn: the last turn alone is delegated, and its script is checked.
    assert calls[6:9] == [(18, 1, 1, True, True), (18, 2, 1, True, True), (26, 1, 1, True, True)]  # 2 s, 8 s a turn
    assert rows["facts/next"]["items"] == [{"id": "next-2", "type": "topic", "right": True}] * 2
    assert result["delegated"]["steps"] == 2 * 10 and result["markers"] == ["151657", "151665", "151666"]
    assert result["budgets_ms"] == {"hear": 20.0} and result["open_ms"]["hear"]["count"] == 1
    assert result["position"] == {"cosine": 1.0} and result["prefix"] == 298 and result["graph"] is True


def test_main_leaves_out_what_passes_the_deadline_and_stops_when_the_device_is_full(tmp_path, monkeypatch, job):
    args, calls, engine = job
    delegated.main(**args, deadline=0.0)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert len(result["rows"]) == 13 and calls[2:] == ["close"] and result["delegated"] is None
    assert all(row == {"error": "left out: the deadline"} for name, row in result["rows"].items() if name != "alone")
    monkeypatch.setattr(colocate, "memory", lambda: {"free": 3.0})
    delegated.main(**args, deadline=time.time() + 1e6)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert list(result["rows"]) == ["alone", "off", "unasked", "worst"] and result["stopped"].startswith("3.0 GB")
    assert calls[-2:] == [(152, 1, 4, True, True), "close"]


def test_a_pause_inside_a_turn_is_one_of_the_rule_that_no_turn_ends_at():
    turns = [
        np.concatenate([clip(1.0), clip(0.8, 0.0), clip(1.0)]),
        np.concatenate([clip(1.0), clip(0.48, 0.0), clip(0.5)]),
    ]
    assert (
        delegated.inside(*delegated.laid(turns, rest=3.0)) == 1
    )  # the 0.8 s: not the 0.48 s, nor the 3 s behind a turn
    assert delegated.inside(*delegated.laid(turns[1:])) == 0


def test_stopped_holds_every_item_as_the_code_was_and_as_it_is(tmp_path, monkeypatch):
    calls, rule = [], delegated.script.advance
    engine = types.SimpleNamespace(open=lambda: calls.append("open"), close=lambda: calls.append("close"), tokens={})

    def held(engine, pcm, seed, asked=(), head=True):
        """A script of two tokens, with the fact, if a turn goes on behind a stopped script; else one of one."""
        on = delegated.script.advance(Turn(frames=5, quiet=END, script=True), True, False, False)[1] == "drop"
        calls.append((round(len(pcm) / RATE), on))
        if len(pcm) > 25 * RATE:
            raise RuntimeError("no room")
        (end,) = ((frame - delegated.ASKED + 1) * FRAME / RATE for frame in asked)
        fed = [(end + 0.8 + k / 10, token) for k, token in enumerate((SCRIPT, 7, 8, CONFIRMED) if on else (SCRIPT, 8))]
        return {}, {"dead": False}, fed

    def item(name, *clips):
        check = {"turn": len(clips) - 1, "type": "topic", "answer": ["書道"]}
        return {"id": name, "clips": [{"pcm": pcm} for pcm in (*clips, clip(9.0))], "checks": [check]}

    halting, plain = np.concatenate([clip(1.0), clip(0.8, 0.0), clip(1.0)]), clip(2.0)
    stored = {
        "a": {
            "items": [item("a0", plain), item("a1", halting), item("a2", plain, halting), item("a3", plain, clip(10.0))]
        },
        "b": {"items": [item("b0", halting), item("b1", clip(11.0))]},
    }
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", lambda profile, head: calls.append((profile, head)) or engine)
    monkeypatch.setattr(delegated, "held", held)
    monkeypatch.setattr(delegated.sets, "find", lambda name: name)
    monkeypatch.setattr(delegated.sets, "load", lambda name: stored[name])
    monkeypatch.setattr("saplex.cloud.japanese.text", lambda tokens, ids: "書道です" if 7 in ids else "です")
    delegated.stopped(str(tmp_path), ["a", "b"], "話し相手です。", time.time() + 1e6)
    assert calls[:2] == [("profile_ja_live.yaml", "話し相手です。"), "open"] and calls[-1] == "close"
    assert delegated.script.advance is rule
    # Each conversation twice, as the code was and as it is: 2 s, the turns with 6 s behind each, 3 s more. The
    # clip behind the check is not said.
    assert calls[2:6] == [(14, False), (14, True)] * 2 and calls[12:] == [(29, False), "close"]
    items = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["items"]
    # Two items with a pause inside a turn, then one without, the sets in turn.
    assert [row["id"] for row in items] == ["b0", "a1", "a0", "a2", "b1", "a3"]
    assert [row["pauses"] for row in items] == [1, 1, 0, 1, 0, 0]
    assert items[0] == {
        "set": "b",
        "id": "b0",
        "type": "topic",
        "pauses": 1,
        "before": {"first": 0.9, "confirmed": None, "ids": [8], "text": "です", "right": False, "dead": False},
        "after": {"first": 0.9, "confirmed": 1.1, "ids": [7, 8], "text": "書道です", "right": True, "dead": False},
    }
    assert items[5]["error"] == "RuntimeError: no room" and "before" not in items[5] and "after" in items[4]
    # An item whose two conversations would pass the deadline is not begun, nor any behind it.
    del calls[:]
    delegated.stopped(str(tmp_path / "late"), ["a", "b"], "話し相手です。", time.time() + 40)
    assert calls[2:] == ["close"] and not (tmp_path / "late").exists() and delegated.script.advance is rule
