"""Tests of `scripts/precompile.py` that need no provider: what the job starts and what the entry point prints."""

import importlib
import json
import re
import sys
import time
import types
from pathlib import Path

import pytest

from saplex import serve

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install

    def forget():  # the app of the demo is imported for one engine: the script imports it for the paper engine
        for name in ("precompile", "saplex.serve.cloud_app"):
            sys.modules.pop(name, None)
        vars(serve).pop("cloud_app", None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAPLEX_ENGINE", "fake")  # the script sets the engine; the context puts the variable back
        forget()
        yield importlib.import_module("precompile")
    forget()


def test_the_job_builds_the_cache_of_the_served_profile_below_the_folder_where_a_worker_looks(script, monkeypatch):
    calls = []
    monkeypatch.setattr(script.precompile, "build", lambda *given: calls.append(given) or {"same": True})
    monkeypatch.setattr(script, "runs", types.SimpleNamespace(commit="the commit of the runs"))
    found = script.precompile_job.local("20261210T060000Z", 99.0, {"seconds": 36.0})
    assert found.pop("seconds") >= 0.0 and found == {"same": True}
    args = {"seconds": 36.0, "profile": "/configs/serve/profile_ja_live.yaml"}
    out = Path("/runs/M7-C7/20261210T060000Z")
    assert calls == [(out, "/runs/compiled", args, 99.0, "the commit of the runs")]
    assert script.compiled.ROOT == "/runs/compiled" and script.cloud_app.GPU == "H200"


def test_main_gives_the_job_the_persona_and_the_head_pack_and_prints_the_result_with_the_list_price(
    script, monkeypatch, capsys
):
    class Job:  # in the place of the job
        def with_options(self, timeout):
            self.timeout = timeout
            return self

        def remote(self, *given):
            self.given = given
            return {"same": True, "seconds": 600.0}

    job = Job()
    monkeypatch.setattr(script, "precompile_job", job)
    script.main.info.raw_f(head="/runs/M7-D3/y/pack.pt", minutes=30)
    run_id, deadline, args = job.given
    assert re.fullmatch(r"\d{8}T\d{6}Z", run_id) and job.timeout == 1800
    assert time.time() + 1790 < deadline <= time.time() + 1800
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    how = {"folder": "/runs/M6-06/inputs/ojt", "seconds": 36.0}
    assert args == {"persona": persona, "pack": "/runs/M7-D3/y/pack.pt"} | how
    *printed, price = capsys.readouterr().out.splitlines()
    assert json.loads("\n".join(printed)) == {"same": True, "seconds": 600.0, "run": f"M7-C7/{run_id}"}
    assert price == "$1.07"  # 600 s of an H200 with 8 cores and 128 GiB at $6.39 an hour
    script.main.info.raw_f()  # without a head pack the head's conversations run on the pack of the profile
    assert job.given[2]["pack"] is None
