"""Tests of `scripts/measure_start.py` that need no provider: what the job starts and what the entry point prints."""

import importlib
import json
import os
import re
import sys
import time
import types

import pytest

from saplex import serve


@pytest.fixture
def script():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install

    def forget():  # the app of the demo is imported for one engine: the script imports it for the paper engine
        for name in ("measure_start", "saplex.serve.cloud_app"):
            sys.modules.pop(name, None)
        vars(serve).pop("cloud_app", None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAPLEX_ENGINE", "fake")  # the script sets the engine; the context puts the variable back
        patch.setenv("SAPLEX_HEAD", "")  # and the job the head pack of its worker
        forget()
        yield importlib.import_module("measure_start")
    forget()


def test_the_job_starts_the_worker_of_a_closed_deployment_with_the_head_pack_it_is_given(script, monkeypatch):
    calls = []
    monkeypatch.setattr(script.paper, "cold", lambda *given: calls.append((*given, os.environ["SAPLEX_HEAD"])) or {})
    monkeypatch.setattr(script, "runs", types.SimpleNamespace(commit="the commit of the runs"))
    assert script.start_job.local("/runs/M7-C7/x/starts.json", "/runs/M7-D3/y/pack.pt", 2) == {}
    start, out = script.cloud_app._paper, "/runs/M7-C7/x/starts.json"
    # With a head pack a start ends once the worker has built its head behind its start.
    assert calls == [(start, 2, out, "the commit of the runs", True, "/runs/M7-D3/y/pack.pt")]
    assert "SAPLEX_OPEN" not in os.environ and script.cloud_app.GPU == "H200"


def test_main_prints_the_starts_with_the_wait_for_the_container_and_the_list_price(script, monkeypatch, capsys):
    calls, began = [], time.time()
    found = {"booted": began - 600.0, "body": began - 590.0, "starts": [{"listening_s": 301.5}]}
    job = type("Job", (), {"remote": lambda self, *given: calls.append(given) or found})  # in the place of the job
    monkeypatch.setattr(script, "start_job", job())
    script.main.info.raw_f(head="/runs/M7-D3/y/pack.pt")
    ((out, head, starts),) = calls
    assert re.fullmatch(r"/runs/M7-C7/\d{8}T\d{6}Z/starts\.json", out) and (head, starts) == (
        "/runs/M7-D3/y/pack.pt",
        2,
    )
    *printed, price = capsys.readouterr().out.splitlines()
    printed = json.loads("\n".join(printed))
    assert -601.0 < printed.pop("queued_s") <= -600.0  # the stand-in started before the call
    assert printed == found | {"out": out, "head": head}
    assert price == "$1.07"  # 600 s of an H200 with 8 cores and 128 GiB at $6.39 an hour
