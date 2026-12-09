"""Tests of `saplex.cloud.colocate` with stand-ins for the engine, the head and the GPU. CPU only, no torch."""

import json
import sys
import time
import types
from contextlib import nullcontext

import numpy as np
import pytest
from test_cloud_profile_step import Engine, readings

from saplex.cloud import colocate, profile_step
from saplex.serve.engines import head as heads
from saplex.serve.engines import paper_ja

FRAME = profile_step.FRAME


class Head:
    """In the place of the head: an answer is a slice `mel`, one `read` and a token a slice, the size of the turn
    and then one more each time; without the graph a token is two slices `part`."""

    def __init__(self):
        self.written, self.graph, self.layers = [], True, heads.LAYERS

    def answer(self, wave, most):
        del self.written[:]
        yield "mel"
        yield "read"
        for k in range(most):
            self.written.append(len(wave) + k)
            for kind in ("step",) if self.graph else ("part", "part"):
                yield kind
                time.sleep(0.0002)


def test_a_load_answers_one_turn_after_another_and_counts_its_slices():
    load = colocate.Load(Head(), [[0] * 5, [0] * 15], dict.fromkeys(heads.KINDS, 0.0))
    load.once()
    assert load.answers[0]["ids"] == list(range(5, 45)) and load.answers[0]["turn"] == 0
    assert {kind: len(s) for kind, s in load.seen.items()} == {"mel": 1, "hear": 0, "read": 1, "step": 40, "part": 0}
    load.give(time.perf_counter() + 0.03)  # every slice may start: the second turn and more until the time is up
    assert [row["turn"] for row in load.answers[:3]] == [0, 1, 0] and load.frames[0] > 42
    numbers = load.numbers([5.0, 15.0], {0: list(range(5, 45)), 1: list(range(15, 55))})
    assert numbers["same"] and numbers["answers"] == len(load.answers) and numbers["tokens"] == 40 * len(load.answers)
    assert set(numbers["first_s"]) == set(numbers["forty_s"]) == {"5", "15"} and numbers["tokens_s"] > 1000
    assert numbers["forty_s"]["5"] >= numbers["first_s"]["5"] and numbers["slice_ms"]["step"]["p50"] >= 0.2
    assert not load.numbers([5.0, 15.0], {0: [1], 1: [2]})["same"]


def test_a_load_gives_one_slice_a_frame_or_none_that_does_not_fit():
    costs = dict.fromkeys(heads.KINDS, 0.001)
    one = colocate.Load(Head(), [[0] * 5], costs, one=True)
    for _ in range(4):
        one.give(time.perf_counter() + 1.0)
    assert one.frames == [1, 1, 1, 1] and sum(map(len, one.seen.values())) == 4
    late = colocate.Load(Head(), [[0] * 5], costs)
    late.give(time.perf_counter() + 0.0005)  # less than a slice may take
    assert late.frames == [0] and late.numbers([5.0])["over"] == {}
    late.costs = dict.fromkeys(heads.KINDS, 0.0)
    late.give(time.perf_counter() + 0.005)
    assert late.numbers([5.0])["over"]["step"] == len(late.seen["step"]) > 0  # no slice may take 0 s


def test_costs_has_the_slices_of_every_turn_by_the_layers_and_with_the_graph():
    head = Head()
    found = colocate.costs(head, [[0] * 5, [0] * 15], [5.0, 15.0])
    assert list(found) == [f"{turn}s/{layers}" for layers in (*colocate.GROUPS, "graph") for turn in (5, 15)]
    assert found["5s/48"]["part"][2] == 80 and "step" not in found["5s/48"] and found["15s/graph"]["step"][2] == 40
    assert head.graph is True and head.layers == heads.LAYERS  # as it was


@pytest.fixture
def engine(monkeypatch):
    """The stand-in of the tests of `profile_step`, with a thread of the GPU that is this thread."""
    monkeypatch.setattr(profile_step, "watching", readings)
    monkeypatch.setattr(colocate, "memory", lambda: {"allocated": 1.0})
    made = Engine()
    made._engine.run = lambda call, *given: call(*given)
    made.tokens = {}
    return made


def test_held_gives_the_head_its_time_before_every_frame_and_spreads_the_times(engine):
    given = []
    left, numbers = colocate.held(engine, [np.zeros(4 * FRAME, np.float32)] * 2, given.append)
    assert len(left) == 2 and left[0]["fed"] == [20, 20, 7, 20] and len(given) == 8
    assert np.allclose(np.diff(given[:4]), 0.08)  # when the frame is due
    assert set(numbers) == {"step", "late", "done", "over_80", "busy", "memory"} and numbers["busy"] == 85.0
    assert numbers["over_80"] == 0 and numbers["done"]["max"] >= numbers["step"]["max"] > 0
    assert colocate.held(engine, [np.zeros(FRAME, np.float32)])[1]["late"]["max"] < 5  # no head: the sleep alone


def test_main_writes_a_row_for_the_mouth_alone_and_for_every_way_of_the_head(tmp_path, monkeypatch, engine):
    clips = [np.full(100, 0.5, np.float32)] * 5
    head = Head()
    cuda = types.SimpleNamespace(stream=lambda stream: nullcontext(), Stream=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", lambda profile: engine)
    monkeypatch.setattr(engine, "open", lambda: engine.calls.append("open"), raising=False)
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": clips}] * count)
    monkeypatch.setattr(colocate, "speech", lambda folder, seconds: np.zeros(int(16000 * seconds), np.float32))
    monkeypatch.setattr(colocate, "build", lambda engine, persona, graph: (head, {"seconds": 1.0, "persona": persona}))
    monkeypatch.setattr(colocate, "library", lambda head, wave, ids: {"same": ids == list(range(80000, 80040))})
    monkeypatch.setattr("saplex.cloud.japanese.text", lambda tokens, ids: f"{len(ids)} ids")
    monkeypatch.setattr(colocate, "WARM", 3)
    colocate.main(tmp_path, "/runs/M6-06/inputs/ojt", 2, 0.25, "サプです。", time.time() + 600)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert engine.calls[0] == "open" and engine.calls[-1] == "close" and result["frames"] == 3
    assert list(result["rows"]) == ["alone", "idle", *colocate.WAYS]
    assert all(row["differs"] == [] and "error" not in row for row in result["rows"].values())
    assert result["head"] == {"seconds": 1.0, "persona": "サプです。"} and result["worst"] == {"allocated": 1.0}
    budgets, rows = result["budgets_ms"], result["rows"]
    assert set(budgets) == {"graph", "eager"} and set(budgets["eager"]) == {"mel", "read", "part"}
    assert result["answers"]["graph"] == ["40 ids"] * 4 and result["answers_same"]
    assert result["library"] == {"same": True} and "thread_error" not in result
    assert "head" not in rows["idle"] and rows["one"]["head"]["slices"]["max"] == 1
    assert rows["thread"]["head"]["tokens"] > 0 and "step" not in rows["thread"]["head"]["slice_ms"]
    assert rows["fit"]["head"]["same"] is True and "part" in rows["eager"]["head"]["slice_ms"]


def test_main_goes_on_behind_what_fails_and_leaves_out_what_passes_the_deadline(tmp_path, monkeypatch, engine):
    head, failing = Head(), iter([False, True])
    held = colocate.held

    def sometimes(engine, heard, give=None):
        if next(failing, False):
            raise RuntimeError("CUDA out of memory")
        return held(engine, heard, give)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=None))  # no stream for the thread
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", lambda profile: engine)
    monkeypatch.setattr(engine, "open", lambda: None, raising=False)
    clips = [np.full(100, 0.5, np.float32)] * 5
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": clips}] * count)
    monkeypatch.setattr(colocate, "speech", lambda folder, seconds: np.zeros(int(16000 * seconds), np.float32))
    monkeypatch.setattr(colocate, "build", lambda engine, persona, graph: (head, {}))
    monkeypatch.setattr(colocate, "library", lambda head, wave, ids: 1 / 0)
    monkeypatch.setattr("saplex.cloud.japanese.text", lambda tokens, ids: "")
    monkeypatch.setattr(colocate, "held", sometimes)
    monkeypatch.setattr(colocate, "WARM", 3)
    colocate.main(tmp_path, "/runs/M6-06/inputs/ojt", 1, 0.25, "サプです。", time.time() + 600)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["rows"]["idle"] == {"error": "RuntimeError: CUDA out of memory"} and "step" in result["rows"]["one"]
    assert result["library"] == {"error": "ZeroDivisionError: division by zero"}
    assert result["thread_error"].startswith("AttributeError") and result["rows"]["thread"]["head"]["answers"] == 0
    (tmp_path / "late").mkdir()
    colocate.main(tmp_path / "late", "/runs/M6-06/inputs/ojt", 1, 0.25, "サプです。", time.time() + 1)
    rows = json.loads((tmp_path / "late" / "result.json").read_text(encoding="utf-8"))["rows"]
    assert {row.get("error") for row in rows.values()} == {"left out: the deadline"}
    # A run that ended early goes on in its folder: the rows it measured are kept, the failed one is measured.
    for name in ("alone", "one"):
        result["rows"][name]["step"] = f"kept: {name}"
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    monkeypatch.setattr(colocate, "held", held)
    head.graph = True  # as a new process builds it
    colocate.main(tmp_path, "/runs/M6-06/inputs/ojt", 1, 0.25, "サプです。", time.time() + 600)
    rows = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["rows"]
    assert rows["alone"]["step"] == "kept: alone" and rows["one"]["step"] == "kept: one"
    assert rows["idle"]["differs"] == [] and rows["idle"]["step"]["max"] > 0  # against the outputs that were stored


def test_main_serves_a_pack_and_measures_the_ways_it_is_asked_for(tmp_path, monkeypatch, engine):
    head, opened = Head(), []
    clips = [np.full(100, 0.5, np.float32)] * 5
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", lambda profile: opened.append(profile) or engine)
    monkeypatch.setattr(colocate.paper, "profile", lambda pack, out: f"the profile of {pack} in {out.name}")
    monkeypatch.setattr(engine, "open", lambda: None, raising=False)
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": clips}] * count)
    monkeypatch.setattr(colocate, "speech", lambda folder, seconds: np.zeros(int(16000 * seconds), np.float32))
    monkeypatch.setattr(colocate, "build", lambda engine, persona, graph: (head, {}))
    monkeypatch.setattr(colocate, "library", lambda head, wave, ids: 1 / 0)  # of the head without the graph alone
    monkeypatch.setattr("saplex.cloud.japanese.text", lambda tokens, ids: "")
    monkeypatch.setattr(colocate, "WARM", 3)
    monkeypatch.setattr(colocate, "STORED_S", 0.25)
    monkeypatch.setattr(colocate, "STORED", str(tmp_path / "result.json"))  # of the thinker of the profile: not held to
    given = (tmp_path, "/runs/M6-06/inputs/ojt", 1, 0.25, "サプです。", time.time() + 600)
    colocate.main(*given, pack="/runs/M7-B10/pack", ways=["fit"])
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert opened == [f"the profile of /runs/M7-B10/pack in {tmp_path.name}"] and engine.calls[-1] == "close"
    assert list(result["rows"]) == ["alone", "idle", "fit"] and "differs_stored" not in result["rows"]["alone"]
    assert list(result["budgets_ms"]) == ["graph"] and "library" not in result and "thread_error" not in result
    assert "answers_same" not in result  # of the head with the graph and without: one of them was not asked for
    assert result["rows"]["fit"]["head"]["same"] is True
