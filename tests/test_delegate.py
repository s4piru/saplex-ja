"""Tests of `scripts/delegate.py` that need no provider: what the entry point starts and the job runs."""

import json
import time

import pytest

delegate = pytest.importorskip("delegate")  # needs the extra `cloud`, which make setup does not install
from test_run_paper import Job  # noqa: E402


def test_main_starts_the_job_and_prints_the_result_without_the_scripts_and_the_list_price(monkeypatch, capsys):
    job = Job({"open_s": 250.0, "rows": {"worst": {"steps": 3, "scripts": [[{"text": "はい"}]]}}, "seconds": 360.0})
    monkeypatch.setattr(delegate, "delegate_job", job)
    delegate.main.info.raw_f(minutes=30)
    head, *result, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, args),) = job.spawned
    assert head == f"run {run_id}: at most $3.83 at list price" and job.timeout == 2100
    assert args.pop("persona").startswith("あなたは") and time.time() + 1790 < deadline <= time.time() + 1800
    assert args == {"questions": "/runs/M6-06/inputs/ojt", "e11": "e11-dev-voices", "facts": "facts-dev-voices"}
    assert json.loads("".join(result)) == {"open_s": 250.0, "rows": {"worst": {"steps": 3}}, "seconds": 360.0}
    assert last == "$0.64"


def test_the_job_returns_the_rows_that_a_failed_child_left(tmp_path, monkeypatch):
    calls = []

    def call(action, args, deadline):
        calls.append((action, args, deadline))
        (tmp_path / "M2-07" / "run" / "result.json").write_text('{"open_s": 250.0}', encoding="utf-8")
        raise RuntimeError("delegated failed: no set")

    monkeypatch.setattr(delegate.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(delegate.paper, "call", call)
    monkeypatch.setattr(delegate, "runs", type("Runs", (), {"commit": lambda self: calls.append("commit")})())
    result = delegate.delegate_job.local("run", 99.0, {"e11": "e11-dev-voices"})
    out = str(tmp_path / "M2-07" / "run")
    assert calls == [("delegated", {"e11": "e11-dev-voices", "out": out, "deadline": 99.0}, 99.0), "commit"]
    assert result["open_s"] == 250.0 and result["failed"] == "delegated failed: no set" and result["seconds"] >= 0
    del calls[:]
    delegate.delegate_job.local("next", 99.0, {"action": "stopped", "facts": ["facts-dev-voices"]})  # decision 0125
    assert calls[0] == ("stopped", {"facts": ["facts-dev-voices"], "out": out[:-3] + "next", "deadline": 99.0}, 99.0)


def test_stopped_starts_the_job_with_a_time_limit_that_holds_its_price(monkeypatch, capsys):
    job = Job({"items": [{}, {}], "seconds": 360.0})
    monkeypatch.setattr(delegate, "delegate_job", job)
    delegate.stopped.info.raw_f(minutes=38)
    head, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, args),) = job.spawned
    assert head == f"run {run_id}: at most $5.49 at list price" and job.timeout == 2580  # the limit, not the deadline
    assert args.pop("persona").startswith("あなたは") and time.time() + 2270 < deadline <= time.time() + 2280
    assert args == {"action": "stopped", "facts": ["facts-dev-voices", "facts-common-voice-dev"]}
    assert last == "2 items, $0.64"
