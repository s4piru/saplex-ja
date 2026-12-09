"""Tests of `scripts/native_facts.py` that need no provider: what the entry points start and print."""

import json
import time
from types import SimpleNamespace

import pytest

native_facts = pytest.importorskip("native_facts")  # needs the extra `cloud`, which make setup does not install
from test_run_paper import Job  # noqa: E402


def test_main_starts_one_job_for_all_sets_and_prints_their_numbers_without_the_rows(monkeypatch, capsys):
    one = {"name": "a", "kind": "facts", "right": 7, "type": {"name": [3, 4]}, "rows": [{"id": "x", "reply": "はい。"}]}
    job = Job({"sets": [one, one | {"name": "b"}], "seconds": {"load": 60.0, "job": 360.0}})
    monkeypatch.setattr(native_facts, "facts_job", job)
    native_facts.main.info.raw_f(sets="/runs/M7-A1/sets/a,/data/sets/b", gate=4, size=4, minutes=30)
    head, first, second, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, folders, gate, persona, size),) = job.spawned
    # at most 30 minutes of an H200 with 8 cores and 96 GiB
    assert head == f"run {run_id} on H200: at most $3.07 at list price" and job.timeout == 1800
    assert (folders, gate, size) == (["/runs/M7-A1/sets/a", "/data/sets/b"], 4, 4)
    assert persona.startswith("あなたは音声で会話する") and persona == persona.strip()  # the persona that is served
    assert time.time() + 1790 < deadline <= time.time() + 1800
    assert json.loads(first) == {"name": "a", "kind": "facts", "right": 7, "type": {"name": [3, 4]}}
    assert json.loads(second)["name"] == "b" and last == "{'load': 60.0, 'job': 360.0}, $0.61"


def test_speak_sends_the_pilot_sets_of_the_repository(monkeypatch, capsys):
    sent = []
    job = SimpleNamespace(remote=lambda sets: sent.append(sets) or ["/runs/M7-A7/pilot-set"])
    monkeypatch.setattr(native_facts, "speak_job", job)
    native_facts.speak.info.raw_f()
    assert capsys.readouterr().out == "['/runs/M7-A7/pilot-set']\n"
    assert [(one["name"], one["kind"], len(one["items"])) for one in sent[0]] == [
        ("pilot-set", "facts", 12),
        ("pilot-cer", "cer", 6),
    ]
