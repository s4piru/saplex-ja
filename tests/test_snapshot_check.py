"""Tests of `scripts/snapshot_check.py` that need no provider: what the class keeps across the snapshot, what a call
holds, and what the driver keeps and says."""

import importlib
import json
import os
import sys
import types

import pytest

from saplex import serve


@pytest.fixture
def script():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install

    def forget():  # the app of the demo is imported for one engine: the script imports it for the paper engine
        for name in ("snapshot_check", "saplex.serve.cloud_app"):
            sys.modules.pop(name, None)
        vars(serve).pop("cloud_app", None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAPLEX_ENGINE", "fake")  # the script sets the engine; the context puts the variable back
        forget()
        yield importlib.import_module("snapshot_check")
    forget()


def test_the_app_is_a_test_of_its_own_with_the_provisional_head_on_the_host_of_the_worker(script):
    assert script.app.name == "saplex-snapshot-check" and script.cloud_app.GPU == "H200"
    assert script.ARGS["pack"] == "/runs/M7-D3/20261210T010654Z/pack.pt" and "SAPLEX_OPEN" not in os.environ


def test_the_child_started_before_the_snapshot_holds_the_check_again_and_a_new_one_does_on_the_same_host(
    script, tmp_path, monkeypatch
):
    started = []

    class Child:
        def __init__(self, args):
            started.append(args)
            self.k, self.ended = len(started), False
            self.first = {"written": [self.k]}

        def phases(self):
            return [["the head is built", 120.0, 30.0, 1.0]]

        def check(self):
            return {"written": [self.k, "again"]}

        def end(self):
            self.ended = True

    (tmp_path / "persona.txt").write_text("話し相手です。\n", encoding="utf-8")
    (tmp_path / "uptime").write_text("2.50 0.00\n")
    monkeypatch.setattr(script, "PERSONA", str(tmp_path / "persona.txt"))
    monkeypatch.setattr(script.snapshot, "Child", Child)
    monkeypatch.setattr(script.upstream, "host", lambda: {"gpu": "NVIDIA H200"})
    monkeypatch.setattr(script.upstream, "PROC", tmp_path)
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    check = script.Check._get_user_cls()()
    check.prepare()  # before the snapshot
    check.resume()  # after it, or after a restore
    first = check.child
    found = check.check(True)
    assert started == [script.ARGS | {"persona": "話し相手です。"}] * 2 and first.ended
    assert found["made"]["check"] == {"written": [1]} and found["again"] == {"written": [1, "again"]}
    assert found["made"]["phases"] == [["the head is built", 120.0, 30.0, 1.0]]
    assert found["made"]["host"] == found["host"] == {"gpu": "NVIDIA H200"} and found["task"] == "ta-1"
    assert found["cold"]["check"] == {"written": [2]} and found["booted"] == pytest.approx(found["resumed"] - 2.5)
    assert found["made"]["began"] <= found["made"]["ready"] <= found["resumed"] <= found["ended"]
    assert "cold" not in check.check(False) and len(started) == 2


def test_the_driver_keeps_every_call_and_says_whether_it_was_restored_and_the_same(script, tmp_path, monkeypatch):
    made = {
        "began": 0.0,
        "ready": 130.0,
        "host": {"gpu": "NVIDIA H200"},
        "check": {"outputs": {"a": 1}, "written": [1]},
    }
    steps = {"mouth": {"p99": 52.5}}
    found = {"made": made, "resumed": 0.0, "host": {"gpu": "NVIDIA H200", "region": "us-east"}}
    found |= {"again": {"outputs": {"a": 1}, "written": [1], "steps": steps}}
    found |= {"cold": {"check": {"outputs": {"a": 2}, "written": [1]}}}
    calls = []
    remote = types.SimpleNamespace(remote=lambda cold: calls.append(cold) or dict(found, resumed=calls_at[0] + 20.0))
    checks = types.SimpleNamespace(check=remote)
    calls_at = []
    monkeypatch.setattr(
        script.modal.Cls, "from_name", lambda app, name: {("saplex-snapshot-check", "Check"): lambda: checks}[app, name]
    )
    real = script.time.time
    monkeypatch.setattr(script.time, "time", lambda: calls_at.append(real()) or calls_at[-1])
    said = script.drive(str(tmp_path / "out.jsonl"), True)
    assert calls == [True]
    assert said["restored"] and said["made_s"] == 130.0 and said["resumed_s"] == 20.0
    assert said["same"] == {"again": True, "cold": False, "cold_again": False}
    assert said["made_on_this_host"] is False and said["p99"] == {"mouth": 52.5}
    (kept,) = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(kept)["called"] == calls_at[0] and json.loads(kept)["host"]["region"] == "us-east"
