"""Tests of `scripts/streaming_ear.py` that need no provider: what the entry points start and print."""

import json
import time

import pytest

streaming_ear = pytest.importorskip("streaming_ear")  # needs the extra `cloud`, which make setup does not install
from test_run_paper import Job  # noqa: E402


def test_train_starts_a_run_or_goes_on_with_one(monkeypatch, capsys):
    job = Job({"reached": 300, "seconds": 3600.0})
    monkeypatch.setattr(streaming_ear, "train_job", job)
    streaming_ear.train.info.raw_f(parts="podcast-00000+youtube-00000", steps=300, minutes=30, every=100, keep=100)
    head, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, parts, hours, steps, every, keep),) = job.spawned
    # an L40S with 8 cores and 32 GiB is $2.62 an hour
    assert head == f"run {run_id} on L40S: at most $1.31 at list price" and job.timeout == 1800 + 600
    assert (parts, hours, steps, every, keep) == (["podcast-00000", "youtube-00000"], 400.0, 300, 100, 100)
    assert time.time() + 1790 < deadline <= time.time() + 1800
    assert last == "{'reached': 300, 'seconds': 3600.0}, $2.62"
    streaming_ear.train.info.raw_f(parts="podcast-00000", run="20261209T120000Z")
    assert job.spawned[-1][0] == "20261209T120000Z" and job.spawned[-1][4:] == (30000, 500, 5000)


def test_measure_starts_one_job_for_every_ear_and_set(monkeypatch, capsys):
    job = Job({"ears": {"offline": {"probe": {"right": 20}}}, "seconds": 600.0})
    monkeypatch.setattr(streaming_ear, "measure_job", job)
    streaming_ear.measure.info.raw_f(model="M7-B5/a/model.pt", count=64, minutes=20)
    head, result, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, model, sets, probe, persona, count),) = job.spawned
    assert head == f"run {run_id} on H200: at most $2.05 at list price" and job.timeout == 1200
    assert sets == ["cer-common-voice-dev", "cer-jchat-dev", "facts-common-voice-dev"] and count == 64
    assert (model, probe) == ("M7-B5/a/model.pt", "M3-03/20261206T150254Z")
    assert persona.startswith("あなたは音声で会話する") and json.loads(result) == job.result and last == "$1.02"
