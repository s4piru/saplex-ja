"""Tests of `scripts/run_upstream.py` that need no provider: what `main` prints for a start that a stand-in returns,
and the entry point of the owner, which refuses to start.
"""

import json
import time

import pytest

run_upstream = pytest.importorskip("run_upstream")  # needs the extra `cloud`, which make setup does not install


def test_main_prints_the_figures_and_the_list_price_of_every_start(monkeypatch, capsys):
    spawned = []

    class Start:  # in the place of the cloud function: its container starts 12.3 s after the call
        object_id = "fc-1"

        def with_options(self, timeout):
            self.timeout = timeout
            return self

        def spawn(self, *arguments):
            spawned.append((self.timeout, *arguments))
            self.result = {"booted": time.time() + 12.3}
            return self

        def get(self):
            return self.result

    monkeypatch.setattr(run_upstream, "start", Start())
    monkeypatch.setattr(run_upstream.upstream, "figures", lambda result: {"ready_s": 300.0, "seconds": 600.0})
    monkeypatch.setattr(run_upstream.upstream, "estimate", lambda result, seconds: 655.0 + seconds)
    began = time.time()
    run_upstream.main.info.raw_f(starts=2, seconds=10.0, minutes=30)

    head, *lines = capsys.readouterr().out.splitlines()
    run_id = head.split()[1].rstrip(":")
    # one H200 with 8 cores and 128 GiB, and 30 minutes of one with 24 cores and 192 GiB
    assert head == f"run {run_id}: 6.39 USD an hour at list price, at most 3.83 USD"
    assert lines[0::2] == ["start 0: function call fc-1", "start 1: function call fc-1"]
    price = {"ready_usd": 0.53, "usd": 1.07, "whole_s": 700.0, "whole_usd": 1.24}
    assert [json.loads(line) for line in lines[1::2]] == 2 * [
        {"ready_s": 300.0, "seconds": 600.0, "queued_s": 12.3} | price
    ]
    for k, (timeout, out, deadline, recording, seconds) in enumerate(spawned):
        assert (out, recording, seconds) == (f"/runs/M0-10/{run_id}/start{k}", k, 10.0)
        assert began + 1800 <= deadline <= time.time() + 1800 and 1795 < timeout <= 1801


def test_main_gives_every_start_the_time_left_and_starts_none_after_the_deadline(monkeypatch):
    clock, spawned = [1_000_000.0], []

    class Start:  # a start that takes 20 minutes
        object_id = "fc-1"

        def with_options(self, timeout):
            self.timeout = timeout
            return self

        def spawn(self, *arguments):
            spawned.append(self.timeout)
            return self

        def get(self):
            clock[0] += 1200.0
            return {"booted": clock[0]}

    monkeypatch.setattr(run_upstream, "start", Start())
    monkeypatch.setattr(run_upstream.upstream, "figures", lambda result: {"ready_s": 300.0, "seconds": 600.0})
    monkeypatch.setattr(time, "time", lambda: clock[0])
    with pytest.raises(TimeoutError):
        run_upstream.main.info.raw_f(starts=3, seconds=0.0, minutes=30)
    assert spawned == [1801, 601]


def test_main_refuses_more_starts_than_there_are_recordings(monkeypatch, capsys):
    monkeypatch.setattr(run_upstream, "start", None)  # anything that is spawned fails
    with pytest.raises(SystemExit, match="at most 3"):
        run_upstream.main.info.raw_f(starts=4)
    assert capsys.readouterr().out == ""


def test_talk_refuses_without_the_flag_of_the_owner(tmp_path):
    with pytest.raises(SystemExit, match="the owner alone"):
        run_upstream.talk.info.raw_f()
    with pytest.raises(PermissionError, match="the owner alone"):
        run_upstream.talk_job.local(str(tmp_path / "talk"), time.time() + 60)
    assert not (tmp_path / "talk").exists()
