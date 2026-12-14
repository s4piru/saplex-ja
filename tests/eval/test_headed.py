"""Tests of `saplex.eval.headed`: the engine with its head at real-time pace, and the measures of the head."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_plan import Engine, clip, homes, stored  # noqa: F401

from saplex.eval import headed, outcomes, plan
from saplex.serve.engines.paper_step import Stuck
from saplex.serve.engines.script import CONFIRMED, DELEGATE, SCRIPT

FRAME = Engine.frame_samples


class Clock:
    """A clock that the stand-ins move: a step takes `step` seconds, a sleep what it is asked for."""

    def __init__(self, step=0.03):
        self.now, self.step, self.slept = 100.0, step, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


class Headed(Engine):
    """`test_plan.Engine` with a head: with the head it delegates before it answers, and two frames later it is
    fed a script, 佐藤, which it does not read: it says what it says without the head. A step takes 30 ms, and
    the head works for all the time it is given and 25 ms more in the rest behind a delegation."""

    tokens = {100: "佐".encode(), 101: "藤".encode()}

    def __init__(self, clock):
        super().__init__(long=3)
        self.clock = clock

    def start(self, seed, head=True):
        super().start(seed)
        self.calls[-1] = ("start", head)
        self.head, self.frames, self.fed, self.over = head, [], [], False

    def step(self, pcm):
        self.clock.now += self.clock.step
        answers = self.heard and self.quiet == 2 and not np.abs(pcm).max() > 0.1
        self.frames.append(["content", DELEGATE if answers and self.head else 7, *[None] * 6, 0])
        if answers and self.head:
            at = len(self.frames) + 2
            self.fed += [(at, SCRIPT), (at + 1, 100), (at + 2, 101), (at + 3, CONFIRMED)]
            self.over = True
        return super().step(pcm)

    def rest(self, seconds):
        self.calls.append(("rest", round(seconds, 3)))
        if self.over:
            self.clock.now += max(seconds, 0.0) + 0.025
            self.over = False


def test_a_frame_is_stepped_when_it_is_due_and_the_time_until_then_is_the_heads():
    clock = Clock()
    engine = Headed(clock)
    paced = headed.Paced(engine, clock, clock.sleep)
    assert paced.name == "scripted" and paced.frame_samples == FRAME  # everything else is the engine's
    paced.tune(nudge=0)
    paced.start(5)
    assert engine.calls == [{"nudge": 0}, ("start", True)]
    quiet = np.zeros(FRAME, np.float32)
    for _ in range(3):
        paced.step(quiet)
    # The first frame is due at once; the next ones 80 ms after the one before, of which the step took 30.
    assert engine.calls[2:] == [("rest", 0.0), ("rest", 0.05), ("rest", 0.05)] and clock.slept == [0.0, 0.05, 0.05]
    assert paced.noted() == {"done_ms": [30.0, 30.0, 30.0], "scripts": []} and clock.now == pytest.approx(100.19)
    engine.over = True  # the head runs 25 ms over its time: the step is late by them, and the next one is on time
    paced.step(quiet)
    paced.step(quiet)
    assert paced.noted()["done_ms"][3:] == [55.0, 30.0] and clock.slept[3:] == [0.0, 0.025]
    engine.fed = [(4, SCRIPT), (5, 100), (6, 101), (7, CONFIRMED), (30, SCRIPT), (31, 100)]
    assert paced.noted()["scripts"] == [
        {"frame": 4, "confirmed": True, "text": "佐藤"},
        {"frame": 30, "confirmed": False, "text": "佐"},  # the user spoke again: half a character is no text
    ]
    paced.tune(head=False, nudge=4.0)  # the pack as it is: the head is a setting of the conversation
    paced.start(6)
    assert engine.calls[-2:] == [{"nudge": 4.0}, ("start", False)] and paced.noted() == {"done_ms": [], "scripts": []}
    paced.tune()
    paced.start(7)
    assert engine.calls[-1] == ("start", True)  # a setting does not stay for the next run


def test_the_rows_of_a_conversation_have_what_the_head_did_in_each_turn():
    trace = {"id": "f-0", "turns": [[10, 14], [40, 44]], "loud": [0] * 70, "said": ["", "ええと", "佐藤さんです"]}
    trace["frames"] = [["content", DELEGATE if frame in (17, 47) else 7, *[None] * 6, 0] for frame in range(70)]
    trace["scripts"] = [{"frame": 52, "confirmed": True, "text": "佐藤さんです。"}]
    trace["loud"][50:60] = [1] * 10
    check = {"turn": 1, "type": "name", "distance": "next", "answer": ["佐藤"]}
    rows = headed.turns(trace, outcomes.turns(trace, 3, [check]), [check])
    assert [(row["delegated"], row["script"], row["script_s"]) for row in rows[:2]] == [
        (True, "", None),  # delegated, and the user spoke again before a script came
        (True, "佐藤さんです。", pytest.approx(0.56)),  # 7 frames behind the end of the question
    ]
    assert rows[1]["right"] and rows[1]["script_right"] and rows[1]["copied"] and "copied" not in rows[0]
    assert "delegated" not in rows[2] and not rows[2]["answered"]  # a question that was not asked
    # A script with the fact that the mouth reads wrongly is a copy error; one without the fact is none of the mouth.
    other = trace | {"said": ["", "", "加藤さんです"]}
    wrong = headed.turns(other, outcomes.turns(other, 2, [check]), [check])[1]
    assert wrong["script_right"] and not wrong["copied"] and not wrong["right"]
    # A script that the user cut, who went on speaking, is not the one that the mouth reads: the last one counts.
    cut = other | {"scripts": [{"frame": 42, "confirmed": False, "text": "えっ"}, *trace["scripts"]]}
    last = headed.turns(cut, outcomes.turns(cut, 2, [check]), [check])[1]
    assert (last["script"], last["script_s"], last["copied"]) == ("佐藤さんです。", pytest.approx(0.56), False)
    trace["scripts"][0]["text"] = "加藤さんです。"
    missed = headed.turns(trace, outcomes.turns(trace, 2, [check]), [check])[1]
    assert missed["right"] and not missed["script_right"] and "copied" not in missed
    alone = headed.turns(trace | {"scripts": []}, outcomes.turns(trace, 2, [check]), [check])[1]
    assert alone["delegated"] and "script_right" not in alone  # nothing to copy


def test_the_score_of_the_head_counts_the_calls_the_copy_errors_the_delays_and_the_late_steps():
    row = {"delegated": True, "delay_s": 1.2, "type": "name", "copied": True}
    rows = [row, row | {"copied": False}, row | {"type": "number", "delay_s": None}]
    rows += [{"delegated": False, "delay_s": 0.4, "type": "time", "right": True}, {"delay_s": None}]
    traces = [{"done_ms": [30.0] * 97 + [85.0, 60.0]}, {"done_ms": [120.0]}]
    assert headed.score(rows, traces) == {
        "turns": 5,
        "delegated": 3,
        "rate": 0.6,
        "copy": {"number": [0, 1], "time": [0, 0], "name": [1, 2]},
        "delay_s": {"all": 1.2, "delegated": 1.2},
        "done_ms": {"p50": 30.0, "p90": 30.0, "p99": 85.0},
        "steps": 100,
        "over_80": 2,
        "max_ms": 120.0,
    }
    assert headed.score([], [{"done_ms": []}])["rate"] is None


def test_a_plan_measures_the_head_against_the_pack_alone_and_against_native_mode(homes, tmp_path):  # noqa: F811
    check = {"turn": 1, "type": "name", "distance": "next"}
    facts = [
        {"id": "f-0", "clips": [clip("f-0", 0, "fact"), clip("f-0", 1)], "checks": [check | {"answer": ["あああ"]}]},
        {"id": "f-1", "clips": [clip("f-1", 0, "fact"), clip("f-1", 1)], "checks": [check | {"answer": ["佐藤"]}]},
    ]
    name = stored(homes, "facts", facts)
    native = tmp_path / "native.json"
    replies = [
        {"id": "f-0", "reply": "あああです。"},
        {"id": "f-1", "reply": "佐藤さんです。"},
        {"id": "f-9", "reply": ""},
    ]
    native.write_text(json.dumps({"sets": [{"name": "other", "rows": []}, {"name": name, "rows": replies}]}))
    clock = Clock()
    engine = Headed(clock)
    asked = [{"set": name, "how": {"head": False}, "native": str(native)}, {"set": name, "how": {"delegate": 2.0}}]
    result = plan.main(headed.Paced(engine, clock, clock.sleep), [], asked, tmp_path / "M7-D3" / "run")
    off, on = result["runs"]
    assert [call for call in engine.calls if isinstance(call, dict)] == [{}, {"delegate": 2.0}]
    assert [call for call in engine.calls if call in (("start", True), ("start", False))] == [
        *[("start", False)] * 2,
        *[("start", True)] * 2,
    ]
    assert off["how"] == {"head": False} and on["how"] == {"delegate": 2.0}
    assert off["facts"]["right"] == on["facts"]["right"] == 1  # this mouth says the same with its head
    assert off["head"]["delegated"] == 0 and off["head"]["rate"] == 0.0 and off["head"]["over_80"] == 0
    assert off["head"]["done_ms"] == {"p50": 30.0, "p90": 30.0, "p99": 30.0}
    assert on["head"]["turns"] == 4 and on["head"]["delegated"] == 4 and on["head"]["over_80"] == 0
    assert on["head"]["done_ms"]["p50"] == 30.0 and on["head"]["max_ms"] == 55.0  # the head ran over, 4 times
    # The script has 佐藤: right for f-1, where the mouth says something else, a copy error; wrong for f-0.
    assert on["head"]["copy"] == {"number": [0, 0], "time": [0, 0], "name": [1, 1]}
    checked = [row for row in on["rows"] if "right" in row]
    assert [(row["id"], row["script"], row["script_right"], row.get("copied")) for row in checked] == [
        ("f-0", "佐藤", False, None),
        ("f-1", "佐藤", True, False),
    ]
    assert [row["script_s"] for row in on["rows"]] == [pytest.approx(0.4)] * 4  # fed 5 frames behind the question
    # Native mode on the same turns, by the checks of the set, and the run against it.
    assert off["native"]["right"] == 2 and off["native"]["items"] == 2 and off["native"]["type"] == {"name": [2, 2]}
    assert (off["native"]["only_first"], off["native"]["only_second"], off["native"]["p"]) == (1, 0, 1.0)
    assert [row.get("native") for row in off["rows"]] == [None, True, None, True] and "native" not in on
    traces = json.loads((tmp_path / "M7-D3" / "run" / "traces-1.json").read_text(encoding="utf-8"))
    assert traces[0]["scripts"][0]["confirmed"] and len(traces[0]["done_ms"]) == len(traces[0]["loud"])


def test_the_plan_of_the_pilot_pairs_the_head_with_the_pack_alone_on_sets_of_dev_over_the_bias_and_the_net():
    file = Path(__file__).parents[2] / "configs" / "eval" / "head_pilot.json"
    asked = json.loads(file.read_text(encoding="utf-8"))
    hows = {name: [entry["how"] for entry in asked if entry["set"] == name] for name in {e["set"] for e in asked}}
    assert hows == {
        # Real speech: the pack alone, then the head at three biases, and under the safety net.
        "facts-common-voice-dev": [{"head": False}, {}, {"delegate": 3.0}, {"delegate": -3.0}, {"net": True}],
        "facts-dev-voices": [{"head": False}, {}],
    }
    assert all(entry["native"] == "/runs/M7-A7/20261209T070833Z/result.json" for entry in asked)
    counts = {(entry["set"], entry["count"]) for entry in asked}
    assert counts == {("facts-common-voice-dev", 20), ("facts-dev-voices", 12)}  # the same items under every setting


def test_the_plans_of_the_final_run_pair_the_head_with_the_pack_alone_at_c1s_decoding_on_the_same_items():
    folder = Path(__file__).parents[2] / "configs" / "eval"
    decoding = {"nudge": 0, "silence_temperature": 1.0}  # C1's, on both sides of every comparison (decision 0153)
    wanted = {
        # Real speech: the pack alone, then the head at three biases, and under the safety net.
        "head_final_cv.json": [{"head": False}, {}, {"delegate": 3.0}, {"delegate": -3.0}, {"net": True}],
        "head_final_voices.json": [{"head": False}, {}, {"net": True}],
    }
    for name, hows in wanted.items():
        asked = json.loads((folder / name).read_text(encoding="utf-8"))
        assert [entry["how"] for entry in asked] == [how | decoding for how in hows]
        assert all(entry["native"] == "/runs/M7-A7/20261209T070833Z/result.json" for entry in asked)
        assert len({(entry["set"], entry["count"]) for entry in asked}) == 1  # the same items under every setting
        assert all("sealed" not in entry["set"] and "-dev" in entry["set"] for entry in asked)


def test_a_stuck_conversation_is_left_out_on_both_sides_and_a_missing_native_reply_stops_the_plan_before_it_opens(
    homes,  # noqa: F811
    tmp_path,
):
    check = {"turn": 1, "type": "name", "distance": "next", "answer": ["あああ"]}
    facts = [
        {"id": f"f-{k}", "clips": [clip(f"f-{k}", 0, "fact"), clip(f"f-{k}", 1)], "checks": [check]} for k in (0, 1)
    ]
    name, native, clock = stored(homes, "facts", facts), tmp_path / "native.json", Clock()

    class Sticky(Headed):
        def step(self, pcm):
            if self.calls.count(("start", True)) == 2 and len(self.frames) == 5:
                raise Stuck("0 rows left to sample: the open character b'\\xe7\\x97'")
            return super().step(pcm)

    engine, asked = Sticky(clock), [{"set": name, "native": str(native)}]
    native.write_text(json.dumps({"sets": [{"name": name, "rows": [{"id": "f-0", "reply": "あああ"}]}]}))
    with pytest.raises(ValueError, match=r"native.json has no reply of native mode for \['f-1'\] of facts-made"):
        plan.main(headed.Paced(engine, clock, clock.sleep), [], asked, tmp_path / "out")
    assert engine.calls == []  # nothing was opened: the items of both sides are the same, or there is no run
    rows = [{"id": "f-0", "reply": "あああ"}, {"id": "f-1", "reply": "あああ"}]
    native.write_text(json.dumps({"sets": [{"name": name, "rows": rows}]}))
    (run,) = plan.main(headed.Paced(engine, clock, clock.sleep), [], asked, tmp_path / "out")["runs"]
    assert run["failed"] == {"f-1": "0 rows left to sample: the open character b'\\xe7\\x97'"}
    assert run["items"] == 1 and {row["id"] for row in run["rows"]} == {"f-0"}
    assert run["facts"]["items"] == run["native"]["items"] == 1  # the same turns on both sides
    assert len(json.loads((tmp_path / "out" / "traces-0.json").read_text(encoding="utf-8"))) == 1
