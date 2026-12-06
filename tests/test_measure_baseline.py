"""Tests of `scripts/measure_baseline.py` that need no provider: what the entry point `evaluate` starts."""

import json
import time

import pytest

measure_baseline = pytest.importorskip("measure_baseline")  # needs the extra `cloud`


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


def test_evaluate_names_the_run_after_the_package_and_prints_the_scores(monkeypatch, capsys):
    job = Job({"engine": "llm-jp-moshi-v1", "E3": {"items": 2, "tor": 0.5}, "moshi": "0.2.13"})
    monkeypatch.setattr(measure_baseline, "evaluate_job", job)
    measure_baseline.evaluate.info.raw_f(
        data="M1-10/a,M1-10/b", count=2, paused=1, barged=3, plain="M3-04/x", minutes=30
    )
    head, scores = capsys.readouterr().out.split("\n", 1)
    ((run_id, deadline, *rest),) = job.spawned
    assert head == f"run {run_id}" and run_id.endswith("-moshi0.2.13") and job.timeout == 1800
    assert rest == [["M1-10/a", "M1-10/b"], 2, 1, 3, "M3-04/x"] and time.time() + 1790 < deadline <= time.time() + 1800
    assert json.loads(scores) == job.result


def test_the_image_has_the_pinned_packages_unless_the_model_cards_are_asked_for():
    assert measure_baseline.MOSHI == "0.2.13" and measure_baseline.TASK == "M1b-02"
    assert measure_baseline.PACKAGES["0.2.2"] == ("moshi==0.2.2", "sphn==0.1.12")
