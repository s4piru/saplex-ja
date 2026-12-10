"""The child that a GPU memory snapshot keeps (`saplex.cloud.snapshot`), with stand-ins for the engine, the compiler
and the child process: neither the authors' environment nor a GPU is here."""

import io
import json
import sys
import types
from collections import deque
from contextlib import contextmanager

import pytest

from saplex.cloud import paper, precompile, snapshot, upstream
from saplex.eval import run
from saplex.serve import paper_worker
from saplex.serve.engines import compiled, paper_ja


def test_main_starts_the_engine_as_the_worker_does_and_holds_the_check_once_and_then_for_every_line(
    monkeypatch, capsys
):
    events = []

    class Engine:
        head_pack, verify, left = "unset", True, 2  # the head is built in two pieces

        def open(self, later=False):
            events.append(("open", self.head_pack, self.verify, later))

        def build(self):
            events.append("build")
            self.left -= 1
            return self.left > 0

    @contextmanager
    def phases(points, began):
        assert points == paper_worker.POINTS
        yield lambda phase: print(f"cold start: {phase} at 1.0 s")

    engine, items = Engine(), ["the questions"]
    checks = iter([{"written": [1]}, {"written": [2]}, {"written": [3]}])
    monkeypatch.setattr(
        paper_ja, "served", lambda profile, head: {("live.yaml", "話し相手です。"): engine}[profile, head]
    )
    monkeypatch.setattr(paper_worker, "phases", phases)
    monkeypatch.setattr(compiled, "load", lambda profile: (True, "the compiler's cache 0f is loaded"))
    monkeypatch.setattr(
        run, "heard_items", lambda folder, count, turns: {("/runs/ojt", 4, 3): items}[folder, count, turns]
    )
    monkeypatch.setattr(precompile, "check", lambda *given: events.append(given) or next(checks))
    monkeypatch.setattr(sys, "stdin", io.StringIO("check\ncheck\n"))
    snapshot.main("live.yaml", "話し相手です。", "/runs/pack.pt", "/runs/ojt", 36.0)
    assert events == [("open", "/runs/pack.pt", False, True), "build", "build", *[(engine, items, 36.0)] * 3]
    assert capsys.readouterr().out.splitlines() == [
        "cold start: the compiler's cache 0f is loaded at 1.0 s",
        "cold start: the engine is open at 1.0 s",
        "cold start: the head is built at 1.0 s",
        *[snapshot.MARK + json.dumps({"written": [k]}) for k in (1, 2, 3)],
    ]


class Process:
    """In the place of the child: it prints its start and a check, and another check for every line it is sent."""

    def __init__(self, command, env, **how):
        self.command, self.env, self.sent, self.killed = command, env, [], False
        self.stdout = self
        self.stdin = types.SimpleNamespace(write=self.sent.append, flush=lambda: self.said(len(self.sent) + 1))
        self.lines = deque(
            ["a warning\n", "cold start: the engine is open at 20.5 s, 1.0 s of it compiling and 0.5 s capturing\n"]
        )
        self.said(1)

    def said(self, k):
        self.lines.append(snapshot.MARK + json.dumps({"written": [k]}) + "\n")

    def __iter__(self):
        return self

    def __next__(self):
        if not self.lines:
            raise StopIteration
        return self.lines.popleft()

    def kill(self):
        self.killed = True

    def wait(self):
        return -9


def test_a_child_is_read_until_each_check_and_says_its_phases(monkeypatch):
    monkeypatch.setattr(upstream, "environment", lambda work: {"HF_HUB_OFFLINE": "1"})
    monkeypatch.setattr(snapshot.subprocess, "Popen", Process)
    child = snapshot.Child({"seconds": 36.0})
    assert child.first == {"written": [1]} and child.check() == {"written": [2]}
    assert child.process.sent == ["check\n"]
    assert child.phases() == [["the engine is open", 20.5, 1.0, 0.5]]
    assert child.process.command[1:] == ["-m", "saplex.cloud.paper", "snapshot", json.dumps({"seconds": 36.0})]
    assert child.process.env["TORCHINDUCTOR_COMPILE_THREADS"] == "1"  # no pool of compilers in the snapshot
    child.end()
    assert child.process.killed


def test_a_child_that_ends_before_its_check_says_what_it_printed(monkeypatch):
    class Ended(Process):
        def said(self, k):
            self.lines.append("CUDA out of memory\n")

    monkeypatch.setattr(upstream, "environment", lambda work: {})
    monkeypatch.setattr(snapshot.subprocess, "Popen", Ended)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        snapshot.Child({})


def test_the_child_holds_the_checks(monkeypatch):
    ran = []
    monkeypatch.setattr(snapshot, "main", lambda **args: ran.append(args))
    paper.main("snapshot", {"profile": "live.yaml", "seconds": 36.0})
    assert ran == [{"profile": "live.yaml", "seconds": 36.0}]
