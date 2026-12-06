"""Tests of `scripts/generate_text.py` that need no provider: what the entry point `judge` starts."""

import json
import time

import pytest

generate_text = pytest.importorskip("generate_text")  # needs the extra `cloud`


def test_judge_names_the_runs_and_prints_the_scores(monkeypatch, capsys):
    scores = {"M3-04/b": {"A": [100, 138], "B": [80, 138]}}

    class Job:
        spawned = []

        def with_options(self, timeout):
            self.timeout = timeout
            return self

        def spawn(self, *arguments):
            self.spawned.append(arguments)
            return self

        def get(self):
            return scores

    job = Job()
    monkeypatch.setattr(generate_text, "judge_job", job)
    generate_text.judge.info.raw_f(own="M2-05/a", traced="M3-04/b,M3-04/c", minutes=10)
    head, printed = capsys.readouterr().out.split("\n", 1)
    ((deadline, *rest),) = job.spawned
    assert head.startswith("at most $") and json.loads(printed) == scores and job.timeout == 600
    assert rest == ["M2-05/a", ["M3-04/b", "M3-04/c"]] and time.time() + 590 < deadline <= time.time() + 600
