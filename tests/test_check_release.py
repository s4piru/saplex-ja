"""Tests of `scripts/check_release.py` that need no provider, no GPU and no Node: the load, Lemon's live check and the
order of the checks."""

import contextlib
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from saplex import serve

ROOT = Path(__file__).resolve().parents[1]
DUMMY = "XXXX.DUMMY.TOKEN.XXXX"
NAMES = ("check_release", "check_live", "saplex.serve.cloud_app")


@pytest.fixture(scope="module")
def script():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install

    def forget():  # the app of the demo is imported for one engine: the scripts import it for the paper engine
        for name in NAMES:
            sys.modules.pop(name, None)
        vars(serve).pop("cloud_app", None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAPLEX_ENGINE", "fake")  # the scripts set these; the context puts them back
        patch.setenv("SAPLEX_CHECK_RELEASE", "")
        patch.delenv("SAPLEX_SESSION_S", raising=False)
        patch.delenv("SAPLEX_SILENCE_S", raising=False)
        forget()
        yield importlib.import_module("check_release")
    forget()


def test_the_checks_of_the_release_have_its_limits_of_a_session(script):
    # check_live leaves them as they are: 60 s and 20 s without speech (`saplex.serve.admission`, `relay`).
    assert os.environ["SAPLEX_CHECK_RELEASE"] == "1"
    assert "SAPLEX_SESSION_S" not in os.environ and "SAPLEX_SILENCE_S" not in os.environ


def test_only_the_files_that_the_live_check_reads_go_into_the_image(script):
    assert script.LEMON_FILES == (
        "package.json",
        "package-lock.json",
        "config",
        "src",
        "tools",
        "tests/local-voice/talk.pcm.gz",
    )
    never = (".env", ".dev.vars", ".wrangler", "node_modules", ".git", "dist")
    assert not any(name.startswith(never) for name in script.LEMON_FILES)


def test_the_load_alternates_the_head_and_says_why_sessions_failed(script, tmp_path, capsys, monkeypatch):
    calls = []

    def visit(url, origin, bot, seconds, dropouts=None, db=None, head=False):
        calls.append((url, origin, bot, seconds, dropouts, db, head))
        print(f"ok    the relay is ready ({len(calls)})")
        if len(calls) == 3:
            raise SystemExit("FAIL  POST /api/session is answered with 403 {'reason': 'quota'}")
        if len(calls) == 2:
            print("FAIL  the relay closed the session with the reason stale")
        return [True, len(calls) != 2]

    monkeypatch.setitem(sys.modules, "smoke_deploy", types.SimpleNamespace(visit=visit, DUMMY=DUMMY))
    found = script.load(4, str(tmp_path / "ledger.db"), True)
    assert found == {
        "passed": 2,
        "of": 4,
        "head": [True, False, True, False],
        "failed": [
            {"session": 2, "head": False, "lines": ["FAIL  the relay closed the session with the reason stale"]},
            {"session": 3, "head": True, "lines": ["FAIL  POST /api/session is answered with 403 {'reason': 'quota'}"]},
        ],
    }
    assert calls[0][:5] == ("http://127.0.0.1:8001", "http://127.0.0.1:8080", DUMMY, 50.0, 0.02)
    assert all(call[5] is calls[0][5] for call in calls)  # the ledger of the gateway, read by one connection
    out = capsys.readouterr().out
    assert out.startswith("session 1 of 4, the head on\nok    the relay is ready (1)\nsession 2 of 4, the head off\n")
    calls.clear()
    assert script.load(2, str(tmp_path / "ledger.db"), False)["head"] == [False, False]  # no head pack: all off
    assert [call[6] for call in calls] == [False, False]


def test_lemons_live_check_runs_on_a_gateway_of_its_own_at_the_revision_of_the_profile(script, monkeypatch, capsys):
    gates, ran = [], []
    monkeypatch.setattr(script, "gate", lambda port, sessions, bot: gates.append((port, sessions, bot)))
    monkeypatch.setattr(script.cloud_app, "PROFILE", str(ROOT / "configs" / "serve" / "profile_ja_live.yaml"))

    def answers(stdout, code=0, stderr=""):
        def run(command, **how):
            ran.append((command, how))
            return subprocess.CompletedProcess(command, code, stdout, stderr)

        monkeypatch.setattr(script.subprocess, "run", run)

    answers('{"ok": true, "mode": "smart"}\n')
    found = script.lemon("smart", 8002, True)
    assert gates == [(8002, "", True)] and found["ok"] is True and found["mode"] == "smart" and found["seconds"] >= 0
    gateway, origin = ["--gateway", "http://127.0.0.1:8002"], ["--origin", "http://127.0.0.1:8080"]
    revision = ["--expect-revision", "M7-C2/20261214T000634Z"]  # the C2 pack (decision 0151)
    assert ran[0][0] == ["node", "tools/live-check.mjs", *gateway, *origin, "--mode", "smart", *revision]
    assert ran[0][1] == {"cwd": "/lemon", "capture_output": True, "text": True, "timeout": 300}
    assert json.loads(capsys.readouterr().out)["lemon"] == found
    answers('{"ok": false, "error": "no_voiced_reply"}\n', code=1)  # its own failure: its summary is kept
    assert script.lemon("direct", 8003, True) | {"seconds": 0} == {
        "ok": False,
        "error": "no_voiced_reply",
        "seconds": 0,
    }
    answers('{"ok": true}\n', code=1)  # it said ok, and ended badly
    assert script.lemon("direct", 8003, True)["ok"] is False
    for said in ("", "[1, 2]\n", '{"mode": "smart"}\n', "not json\n"):  # no summary, not an object, without `ok`
        answers(said, code=0, stderr="!")
        assert script.lemon("direct", 8003, True) | {"seconds": 0} == {"said": said + "!", "ok": False, "seconds": 0}

    def late(command, **how):
        raise subprocess.TimeoutExpired(command, how["timeout"])

    monkeypatch.setattr(script.subprocess, "run", late)
    assert script.lemon("direct", 8004, False) | {"seconds": 0} == {
        "said": "no summary within 300 s",
        "ok": False,
        "seconds": 0,
    }


def test_the_release_checks_run_lemon_while_the_head_builds_then_in_both_modes_then_the_load(script, monkeypatch):
    steps = []

    @contextlib.contextmanager
    def worker(work):
        (work / "worker").write_text("cold start: the engine is open at 90.0 s\nanother line\n")
        steps.append(("started", os.environ["SAPLEX_RECORD"], os.environ["SAPLEX_HEAD"]))
        yield
        steps.append("ended")

    monkeypatch.setenv("SAPLEX_HEAD", "")  # put back behind the test
    monkeypatch.setenv("SAPLEX_RECORD", "1")
    monkeypatch.setattr(script, "worker", worker)
    monkeypatch.setattr(script, "built", lambda log: steps.append("built"))
    monkeypatch.setattr(script, "lemon", lambda mode, port, bot: steps.append((mode, port, bot)) or {"ok": True})
    monkeypatch.setattr(script, "gate", lambda port, sessions, bot, db: steps.append(("gate", port, sessions, bot)))
    monkeypatch.setattr(script, "load", lambda count, db, head: steps.append(("load", count, head)) or {"of": count})
    monkeypatch.setitem(sys.modules, "smoke_deploy", types.SimpleNamespace(DUMMY=DUMMY))
    test_key = script.TURNSTILE_TEST
    monkeypatch.setattr(script.gateway, "turnstile", lambda secret: lambda token: (secret, token) == (test_key, DUMMY))
    found = script.release_job.local(20, True, "/runs/M7-D3/a/pack.pt")
    assert steps == [
        ("started", "0", "/runs/M7-D3/a/pack.pt"),  # nothing is recorded
        ("smart", 8002, True),  # at once, while the worker builds its head
        "built",
        ("direct", 8003, True),
        ("smart", 8004, True),
        ("gate", 8001, "25", True),
        ("load", 20, True),
        "ended",
    ]
    assert found["lemon"] == [{"ok": True, "while": "building"}, {"ok": True}, {"ok": True}]
    assert found["bot_check"] == "Turnstile, test key" and found["load"] == {"of": 20}
    assert found["worker"] == ["cold start: the engine is open at 90.0 s"]
    steps.clear()
    monkeypatch.setattr(script.gateway, "turnstile", lambda secret: lambda token: False)  # Turnstile not reached
    found = script.release_job.local(4, True)
    assert steps[1:] == [("direct", 8002, False), ("gate", 8001, "25", False), ("load", 4, False), "ended"]
    assert found["bot_check"] == "yes to every token: Turnstile not reached"


def test_main_starts_the_job_of_the_checks_it_is_asked_for(script, monkeypatch, capsys):
    spawned = []

    class Job:
        def spawn(self, *given):
            spawned.append(given)
            return types.SimpleNamespace(get=lambda: {"lemon": [], "seconds": 3600.0})

    monkeypatch.setattr(script, "release_job", Job())
    monkeypatch.setattr(script, "LEMON", "/a/checkout/of/lemon")
    script.main.info.raw_f(load=20, lemon=True, head="/runs/M7-D3/a/pack.pt")
    assert spawned == [(20, True, "/runs/M7-D3/a/pack.pt")] and capsys.readouterr().out.endswith("$6.39\n")
    with pytest.raises(SystemExit, match="nothing to check"):
        script.main.info.raw_f()
    monkeypatch.setattr(script, "LEMON", "")
    with pytest.raises(SystemExit, match="SAPLEX_LEMON"):
        script.main.info.raw_f(lemon=True)
    assert len(spawned) == 1
