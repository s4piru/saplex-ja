"""Tests of `scripts/profile_step.py` that need no provider: what the entry point starts and the job runs."""

import json
import time

import pytest

profile_step = pytest.importorskip("profile_step")  # needs the extra `cloud`, which make setup does not install


class Job:  # in the place of a cloud function
    def __init__(self, result):
        self.result, self.spawned = result, []

    def with_options(self, timeout):
        self.timeout = timeout
        return self

    def spawn(self, *arguments):
        self.spawned.append(arguments)
        return self

    def get(self):
        return self.result


def test_main_starts_the_variants_and_prints_the_result_and_the_list_price(monkeypatch, capsys):
    job = Job({"open_s": 150.0, "variants": [{"name": "theirs"}], "seconds": 360.0})
    monkeypatch.setattr(profile_step, "profile_job", job)
    profile_step.main.info.raw_f(variants='[{"name": "theirs", "ours": []}]', swap=True, minutes=30)
    head, *result, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, args),) = job.spawned
    assert head == f"run {run_id}: at most $3.83 at list price" and job.timeout == 2100
    assert args == {"variants": [{"name": "theirs", "ours": []}], "folder": "/runs/M6-06/inputs/ojt"} | {
        "conversations": 6,
        "seconds": 60.0,
        "swap": True,
    }
    assert time.time() + 1790 < deadline <= time.time() + 1800
    assert json.loads("".join(result)) == job.result and last == "$0.64"
    # A pack of the volume of the runs, with the trainer's run and the dev set that its ear is held against; a run
    # that ended early goes on under its name.
    more = {"pack": "M7-B10/pack", "thinker": "M7-B6/run", "spoken": "e11-common-voice-dev", "run": "20261209T000000Z"}
    profile_step.main.info.raw_f(variants='[{"name": "student"}]', **more)
    run_id, _, args = job.spawned[1]
    assert run_id == "20261209T000000Z" and args["variants"] == [{"name": "student"}]
    assert (args["pack"], args["spoken"]) == ("/runs/M7-B10/pack", "e11-common-voice-dev")
    assert args["trained"] == "/runs/M7-B6/run/model.pt"


def test_the_job_runs_the_child_in_a_new_folder_and_commits_what_it_left(tmp_path, monkeypatch):
    calls = []

    def call(action, args, deadline):
        calls.append((action, args, deadline))
        (tmp_path / "M2-07" / "run" / "result.json").write_text('{"open_s": 150.0}', encoding="utf-8")

    monkeypatch.setattr(profile_step.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(profile_step.paper, "call", call)
    monkeypatch.setattr(profile_step, "runs", type("Runs", (), {"commit": lambda self: calls.append("commit")})())
    result = profile_step.profile_job.local("run", 99.0, {"variants": [{"name": "theirs"}]})
    out = str(tmp_path / "M2-07" / "run")
    assert calls == [("profile", {"variants": [{"name": "theirs"}], "out": out}, 99.0), "commit"]
    assert result["open_s"] == 150.0 and result["seconds"] >= 0
    monkeypatch.setattr(profile_step.paper, "call", lambda *given: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        profile_step.profile_job.local("failed", 99.0, {})
    assert calls[-1] == "commit" and len(calls) == 3  # what the variants before the failure left is kept
    monkeypatch.setattr(profile_step.paper, "call", lambda *given: None)
    assert profile_step.profile_job.local("run", 99.0, {})["open_s"] == 150.0  # in the folder that is there
