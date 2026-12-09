"""Tests of `scripts/colocate.py` that need no provider: what the entry point starts and the job runs."""

import json
import time

import pytest

colocate = pytest.importorskip("colocate")  # needs the extra `cloud`, which make setup does not install
from test_run_paper import Job  # noqa: E402


def test_main_starts_the_job_and_prints_the_result_and_the_list_price(monkeypatch, capsys):
    job = Job({"open_s": 150.0, "rows": {"alone": {}}, "seconds": 360.0})
    monkeypatch.setattr(colocate, "colocate_job", job)
    colocate.main.info.raw_f(conversations=1, seconds=30.0, minutes=30)
    head, *result, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, args),) = job.spawned
    assert head == f"run {run_id}: at most $3.83 at list price" and job.timeout == 2100
    assert args.pop("persona").startswith("あなたは") and time.time() + 1790 < deadline <= time.time() + 1800
    assert args == {"folder": "/runs/M6-06/inputs/ojt", "conversations": 1, "seconds": 30.0}
    assert json.loads("".join(result)) == job.result and last == "$0.64"
    colocate.main.info.raw_f(pack="M7-B10/pack", ways="fit,one", run="20261209T000000Z")
    run_id, _, args = job.spawned[1]
    assert run_id == "20261209T000000Z" and args["pack"] == "/runs/M7-B10/pack" and args["ways"] == ["fit", "one"]


def test_the_job_returns_the_rows_that_a_failed_child_left(tmp_path, monkeypatch):
    calls = []

    def call(action, args, deadline):
        calls.append((action, args, deadline))
        (tmp_path / "M2-07" / "run" / "result.json").write_text('{"open_s": 150.0}', encoding="utf-8")
        if args["folder"] == "none":
            raise RuntimeError("colocate failed: no audio")

    monkeypatch.setattr(colocate.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(colocate.paper, "call", call)
    monkeypatch.setattr(colocate, "runs", type("Runs", (), {"commit": lambda self: calls.append("commit")})())
    result = colocate.colocate_job.local("run", 99.0, {"folder": "/runs/x"})
    out = str(tmp_path / "M2-07" / "run")
    assert calls == [("colocate", {"folder": "/runs/x", "out": out, "deadline": 99.0}, 99.0), "commit"]
    assert result["open_s"] == 150.0 and result["seconds"] >= 0 and "failed" not in result
    assert (
        colocate.colocate_job.local("run", 99.0, {"folder": "/runs/x"})["open_s"] == 150.0
    )  # in the folder that is there
    monkeypatch.setattr(colocate.volume, "RUNS_MOUNT", str(tmp_path / "again"))
    (tmp_path / "again" / "M2-07").mkdir(parents=True)
    monkeypatch.setattr(colocate.paper, "call", lambda *given: 1 / 0)
    result = colocate.colocate_job.local("run", 99.0, {"folder": "none"})
    assert result["failed"] == "division by zero" and calls[-1] == "commit" and "open_s" not in result
