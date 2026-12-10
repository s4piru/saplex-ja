"""The job that builds and checks the compiler's cache (`saplex.cloud.precompile`), with stand-ins for the engine,
the compiler and the child process: neither the authors' environment nor a GPU is here."""

import json
import math
import sys
import types
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from saplex.cloud import paper, precompile, profile_step, upstream
from saplex.eval import run
from saplex.serve import paper_worker
from saplex.serve.engines import compiled, paper_ja


def child(tmp_path, said):
    """In the place of `paper.call`: a start that prints its phases, writes what `main` writes and, asked to
    save, the cache of the key `0f`. `said[k]` is what the head writes in the start k."""
    calls = []

    def call(action, args, deadline):
        calls.append((action, {key: part for key, part in args.items() if key not in ("out", "root")}, deadline))
        found = {"key": "0f", "outputs": {"head": {"fed": [1, 2]}}, "written": said[len(calls) - 1], "bytes": None}
        if args["save"]:
            Path(args["root"], "0f.bin").write_bytes(b"what the first start compiled")
            found["bytes"] = 29
        Path(args["out"]).write_text(json.dumps(found | {"steps": {"mouth": {"p99": 61.0}}}), encoding="utf-8")
        open_s = 320.0 if args["save"] else 150.0
        return (
            f"a warning\ncold start: the engine is open at {open_s} s, 9.0 s of it compiling and 1.0 s capturing\n",
            [],
        )

    return calls, call


def test_build_publishes_the_cache_when_the_start_that_loaded_it_left_what_the_one_that_compiled_left(
    tmp_path, monkeypatch
):
    calls, call = child(tmp_path, [[7, 8], [7, 8]])
    monkeypatch.setattr(paper, "call", call)
    monkeypatch.setattr(upstream, "host", lambda: {"gpu": "NVIDIA H200", "region": "us-west"})
    commits, out, published = [], tmp_path / "M7-C7" / "run", tmp_path / "compiled"
    found = precompile.build(out, published, {"seconds": 36.0}, 99.0, lambda: commits.append(sorted(out.iterdir())))
    assert calls == [("precompile", {"seconds": 36.0, "save": save}, 99.0) for save in (True, False)]
    assert found == json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert found["same"] and found["published"] == str(published / "0f.bin")
    assert found["host"] == {"gpu": "NVIDIA H200", "region": "us-west"}  # beside the hashes of the outputs
    assert [file.name for file in published.iterdir()] == ["0f.bin"]
    assert (published / "0f.bin").read_bytes() == b"what the first start compiled"
    one = {"key": "0f", "steps": {"mouth": {"p99": 61.0}}}  # without the outputs, which are in the file of the start
    assert found["compiled"] == one | {"bytes": 29, "phases": [["the engine is open", 320.0, 9.0, 1.0]]}
    assert found["loaded"] == one | {"bytes": None, "phases": [["the engine is open", 150.0, 9.0, 1.0]]}
    assert json.loads((out / "loaded.json").read_text(encoding="utf-8"))["written"] == [7, 8]
    # The result is durable after each start: a job that is cut keeps the first.
    names = [[file.name for file in files] for files in commits]
    assert names == [["compiled.json", "result.json"], ["compiled.json", "loaded.json", "result.json"]] + names[1:2]


def test_build_publishes_nothing_when_the_start_with_the_cache_left_something_else(tmp_path, monkeypatch):
    _, call = child(tmp_path, [[7, 8], [7, 9]])
    monkeypatch.setattr(paper, "call", call)
    monkeypatch.setattr(upstream, "host", dict)
    found = precompile.build(tmp_path / "run", tmp_path / "compiled", {}, 99.0, lambda: None)
    assert found["same"] is False and "published" not in found and not (tmp_path / "compiled").exists()


def test_the_noise_of_open_gives_the_budgets_that_fewer_turns_would_have_set():
    seen = {"mel": deque([0.004] * 9 + [0.008]), "hear": deque(), "step": deque([0.010, 0.012] * 50)}
    beside = types.SimpleNamespace(seen=seen, costs={"mel": 0.010, "step": 0.015, "feed": 0.015})
    found = precompile.noise(beside)
    assert found["costs"] == {"mel": 10.0, "step": 15.0, "feed": 15.0} and found["slices"] == {"mel": 10, "step": 100}
    assert found["seconds"] == pytest.approx(1.1, abs=0.05)
    # 1.25 times what 99 of 100 slices stayed within: the slow `mel` is the last one
    assert found["budgets"][10] == {"mel": 5.0, "step": 15.0} and found["budgets"][100] == {"mel": 10.0, "step": 15.0}
    assert list(found["budgets"]) == list(precompile.SHARES)


def test_main_opens_the_engine_as_the_worker_does_holds_the_check_and_saves_what_it_compiled(
    tmp_path, monkeypatch, capsys
):
    events = []

    class Head:
        written = []

        def forget(self):
            events.append("forget")

        def answer(self, wave, most, rate):
            events.append(("answer", wave.size, most, rate))
            yield "mel"
            self.written[:] = [11, 12]

    class Engine:
        head_pack, delegated = "unset", 2
        fed = [(30, 5), (31, 6)]

        def __init__(self):
            self._engine = types.SimpleNamespace(run=lambda call: call())

        def open(self, later=False):
            events.append(("open", self.head_pack, later))
            self.beside, self.left = None, 2  # the head is built in two pieces
            while not later and self.build():
                pass

        def build(self):
            events.append("build")
            self.left -= 1
            if not self.left:
                self.beside = types.SimpleNamespace(seen={"mel": [0.004]}, costs={"mel": 0.005}, head=Head())
            return self.left > 0

        def tune(self, **how):
            events.append(("tune", how))

        def rest(self, seconds):
            events.append(("rest", seconds))

    def converse(engine, pcm, seed, variant, wait, probe, head):
        events.append(("converse", pcm.size, seed, head))
        wait(0.0)
        with probe(engine) as noted:
            pass
        return {"fed": [seed], "words": "はい"}, {"step": [50.0, 60.0, 70.0]}, noted

    @contextmanager
    def phases(points, began):
        assert points == paper_worker.POINTS
        yield lambda phase: print(f"cold start: {phase} at 1.0 s")

    engine = Engine()
    items = [{"clips": [np.full(9 * 24000, 0.1 * k, np.float32)] * 3} for k in range(4)]
    counters = {"inductor": Counter(fxgraph_cache_hit=4)}
    monkeypatch.setitem(sys.modules, "torch._dynamo.utils", types.SimpleNamespace(counters=counters))
    monkeypatch.setattr(
        paper_ja, "served", lambda profile, head: {("live.yaml", "話し相手です。"): engine}[profile, head]
    )
    monkeypatch.setattr(paper_worker, "phases", phases)
    monkeypatch.setattr(compiled, "load", lambda profile, root: (False, f"no compiler's cache 0f below {root}"))
    monkeypatch.setattr(compiled, "key", lambda profile: "0f")
    monkeypatch.setattr(compiled, "save", lambda profile, root: events.append("save") or Path(__file__))
    monkeypatch.setattr(
        run, "heard_items", lambda folder, count, turns: {("/runs/ojt", 4, 3): items}[folder, count, turns]
    )
    monkeypatch.setattr(profile_step, "converse", converse)
    monkeypatch.setattr("time.sleep", lambda seconds: events.append("sleep"))
    how = {"profile": "live.yaml", "persona": "話し相手です。", "pack": "/runs/pack.pt", "folder": "/runs/ojt"}
    precompile.main(str(tmp_path / "out.json"), "/tmp/root", True, seconds=36.0, **how)
    frames = 36 * 24000
    # The start that compiles builds the head in `open`; the window's conversation has the head off.
    assert events == [
        *[("open", "/runs/pack.pt", False), "build", "build", ("converse", frames, 4, False), "sleep"],
        *[("tune", {"delegate": 0.0}), ("converse", frames, 1, True), ("rest", math.inf)],  # the head, unpaced
        *[("tune", {"delegate": precompile.LEAN}), ("converse", frames, 2, True), ("rest", math.inf)],
        *[("tune", {"delegate": 0.0}), ("converse", frames, 3, False), "sleep"],  # the mouth alone, on the clock
        ("tune", {}),
        *["forget", ("answer", 8 * 24000, 40, 24000)],
        "save",
    ]
    kept = events[5:]
    assert capsys.readouterr().out.splitlines() == [
        "cold start: no compiler's cache 0f below /tmp/root at 1.0 s",
        "cold start: the engine is open at 1.0 s",
    ]
    found = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    left = {"words": "はい", "scripts": [[30, 5], [31, 6]], "delegated": 2}
    names = [*precompile.CHECK, precompile.WINDOW]
    assert found["outputs"] == {name: left | {"fed": [k]} for k, name in enumerate(names, 1)}
    assert found["steps"]["mouth"] == profile_step.spread([50.0, 60.0, 70.0]) and found["written"] == [11, 12]
    assert found["key"] == "0f" and found["graphs"] == {"cached": 4, "compiled": 0}
    assert found["noise"]["costs"] == {"mel": 5.0} and found["bytes"] == Path(__file__).stat().st_size
    assert found["pieces"] is None
    # A start that only loads writes no cache, and starts as the worker does: the window's conversation asks for the
    # head before it is built, then the rest of the head is built, a piece at a time.
    del events[:]
    precompile.main(str(tmp_path / "out.json"), "/tmp/root", False, seconds=36.0, **how)
    assert events[:5] == [("open", "/runs/pack.pt", True), ("converse", frames, 4, True), "sleep", "build", "build"]
    assert "save" not in events and events[5:] == [event for event in kept if event != "save"]
    found = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert (
        found["bytes"] is None
        and found["pieces"]["count"] == 2
        and found["outputs"][precompile.WINDOW] == left | {"fed": [4]}
    )
    assert capsys.readouterr().out.splitlines()[-1] == "cold start: the head is built at 1.0 s"


def test_the_child_builds_the_cache(monkeypatch):
    ran = []
    monkeypatch.setattr(precompile, "main", lambda **args: ran.append(args))
    paper.main("precompile", {"out": "/runs/M7-C7/x/compiled.json", "save": True})
    assert ran == [{"out": "/runs/M7-C7/x/compiled.json", "save": True}]
