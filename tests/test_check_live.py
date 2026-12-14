"""Tests of `scripts/check_live.py` that need no provider, no GPU and no browser: the client of level 2, the rows
of the result, the gateway of level 3 and the checks of the release."""

import contextlib
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from saplex import serve
from saplex.eval import live
from saplex.serve import gateway, recordings
from saplex.serve.protocol import AGENT, MIC, pack_audio, pack_control, unpack_audio

P = live.PACKET
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install

    def forget():  # the app of the demo is imported for one engine: the script imports it for the paper engine
        for name in ("check_live", "saplex.serve.cloud_app"):
            sys.modules.pop(name, None)
        vars(serve).pop("cloud_app", None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SAPLEX_ENGINE", "fake")  # the script sets the engine; the context puts the variable back
        patch.setenv("SAPLEX_SESSION_S", "")  # and the two limits of a session
        patch.setenv("SAPLEX_SILENCE_S", "")
        forget()
        yield importlib.import_module("check_live")
    forget()


class Worker:
    """The other end of the connection: an agent packet for every four mic packets, loud from the frame 20 to 59,
    a token at the frame 30, and `closed` behind `end`."""

    def __init__(self):
        self.sent, self.waiting = [], ['{"type": "ready"}']

    def send(self, message):
        self.sent.append(message)
        if message == pack_control("end"):
            self.waiting.append('{"type": "closed", "reason": "end"}')
        elif not isinstance(message, str) and len(self.sent) % 4 == 1:
            frame = len(self.sent) // 4 - 1
            level = 8000 if 20 <= frame < 60 else 0
            self.waiting.append(pack_audio(AGENT, frame, frame * 1920, np.full(1920, level, np.int16)))
            if frame == 30:
                self.waiting.append(json.dumps({"type": "token", "frame": 30, "text": "はい", "kind": "content"}))

    def recv(self, wait):
        if not self.waiting:
            raise TimeoutError
        return self.waiting.pop(0)

    def close(self):
        self.closed = True


def test_the_client_of_level_2_sends_the_packets_of_a_visitor_and_hears_the_worker(script, monkeypatch):
    worker = Worker()
    dial = types.SimpleNamespace(dial=lambda url, headers: {("ws://127.0.0.1:8000", ()): worker}[url, tuple(headers)])
    monkeypatch.setitem(sys.modules, "smoke_deploy", dial)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    clips = [np.full(10 * P, 0.5, np.float32), np.full(5 * P, 0.25, np.float32)]
    visitor, texts, ready = script.talk(7, clips, None, False)
    assert json.loads(worker.sent[0]) == {"epoch": 7, "seconds": 180.0, "head": False}
    assert worker.sent[-1] == pack_control("end") and ready >= 0
    # A conversation is longer than the release allows, and its visitor waits 20 s for an answer: the script asks
    # the worker and the gateway that it starts for the limits of M6-08.
    assert (os.environ["SAPLEX_SESSION_S"], os.environ["SAPLEX_SILENCE_S"]) == ("180", "45")
    packets = [unpack_audio(message) for message in worker.sent[1:-1]]
    assert [(kind, seq, first) for kind, seq, first, _ in packets] == [(MIC, k, k * P) for k in range(len(packets))]
    # The agent's last loud packet comes behind the mic packet 239: the second question starts 1.5 s behind it,
    # and the conversation ends 7 s behind that question, which has no answer.
    assert visitor.turns[0] == [50 * P, 60 * P - 1] and visitor.turns[1][0] == (240 + 76) * P
    assert len(packets) == 240 + 76 + 5 + 350 and worker.closed
    assert [json.loads(text)["type"] for text in texts] == ["ready", "token", "closed"]


def test_a_conversation_of_level_2_is_scored_on_the_visitors_turns_and_the_recording(script, tmp_path, monkeypatch):
    monkeypatch.setattr(recordings, "MOUNT", str(tmp_path))
    asked = []

    def talk(epoch, clips, room, head):
        asked.append((epoch, clips, None if room is None else room.size, head))
        (tmp_path / f"20261208T20000{len(asked)}Z-{epoch}").mkdir()
        (tmp_path / f"20261208T20000{len(asked)}Z-{epoch}" / "frames.json").touch()
        visitor = types.SimpleNamespace(turns=[[10 * 1920, 30 * 1920 - 1], [100 * 1920, None]])
        return visitor, ['{"type": "token", "frame": 40, "text": "はい"}'], 0.25

    heard = {"turns": [[10, 20], [24, 29]], "loud": [0] * 35 + [1] * 20 + [0] * 60, "quiet_dbfs": -70.0}
    monkeypatch.setattr(script, "talk", talk)
    monkeypatch.setattr(script.live, "recorded", lambda folder: dict(heard, peak_dbfs=-6.0, folder=folder.name))
    sets, ids = {"dev": ["a", "b", "c"], "cv": ["d"]}, {"dev": [["a1"], ["b1"], ["c1"]], "cv": [["d1"]]}
    rows = script.level2(sets, ids, [["dev", 2, True], ["cv", 1, True], ["dev", 1, False]], True)
    assert asked == [
        (1000, "a", 240000, True),
        (1001, "b", 240000, True),
        (1002, "d", 240000, True),
        (1003, "c", None, True),
    ]
    first = rows[0]
    assert first["way"] == ["dev", True] and first["ids"] == ["a1"] and first["recording"] == "20261208T200001Z-1000"
    # The question that the session cut off is left out; the recording has a pause inside the one that was asked.
    assert first["turns"] == [[10, 29]] and first["heard"] == 2 and first["delays"] == [0.4]
    assert first["said"] == ["", "はい"] and first["quiet_dbfs"] == -70.0 and first["ready_s"] == 0.25
    assert [one["way"] for one in rows] == [["dev", True], ["dev", True], ["cv", True], ["dev", False]]
    with pytest.raises(RuntimeError, match="no recording"):
        monkeypatch.setattr("time.sleep", lambda seconds: None)
        script.kept(set(recordings.MOUNT and [path.name for path in tmp_path.iterdir()]))


def test_the_gateway_of_level_3_is_open_for_the_page_alone_and_records_nothing_itself(script, monkeypatch):
    built, served, started = [], [], []
    monkeypatch.setattr(script.gateway, "build", lambda *given: built.append(given) or "the gateway")
    monkeypatch.setattr(script, "serve", lambda asgi, port: served.append((asgi, port)))
    monkeypatch.setattr(script.subprocess, "Popen", lambda command, **how: started.append(command))
    monkeypatch.setattr(script.gateway, "turnstile", gateway.turnstile)  # put back behind the test
    script.front("/site")
    (environ, db, worker, _, cold) = built[0]
    assert environ["SAPLEX_OPEN"] == "1" and environ["SAPLEX_ORIGINS"] == "http://127.0.0.1:8080"
    assert environ["SAPLEX_RECORD"] == "0" and environ["SAPLEX_CLIENT_HEADER"] == "host"
    assert all(environ[name] and " " not in environ[name] for name in gateway.SECRETS)
    assert not gateway.recording(environ)  # the worker records, in an environment without SAPLEX_OPEN
    assert db.execute("SELECT count(*) FROM slot").fetchone() is not None and worker == "http://127.0.0.1:8000"
    assert script.gateway.turnstile("a secret")("") is True  # the page has no widget
    assert served == [("the gateway", 8001)] and cold == script.cloud_app.COLD_S
    assert started[0][1:] == ["-m", "http.server", "8080", "--bind", "127.0.0.1", "--directory", "/site"]


def test_the_page_of_a_check_with_the_head_offers_it_on_or_off(script, tmp_path, monkeypatch):
    real = shutil.copytree
    monkeypatch.setattr(script.shutil, "copytree", lambda source, to: real(ROOT / "web" / "site", to))
    site = Path(script.offered(tmp_path / "on", True))
    text = (site / "app.js").read_text(encoding="utf-8")
    assert "const HEAD = true;\n" in text and "const HEAD_ON = true;\n" in text
    text = (Path(script.offered(tmp_path / "off", False)) / "app.js").read_text(encoding="utf-8")
    assert "const HEAD = true;\n" in text and "const HEAD_ON = false;\n" in text  # offered, and left off
    assert (site / "index.html").read_text(encoding="utf-8") == (ROOT / "web" / "site" / "index.html").read_text(
        encoding="utf-8"
    )


def test_a_check_with_the_head_begins_once_the_worker_has_built_it(script, tmp_path, monkeypatch):
    log = tmp_path / "worker"
    log.write_text("cold start: the engine is open at 120.5 s, 14.0 s of it compiling and 1.1 s capturing\n")
    naps = []

    def nap(seconds):  # the worker builds its head behind its start meanwhile
        naps.append(seconds)
        if len(naps) == 3:
            with log.open("a") as file:
                file.write(f"{script.paper.BUILT} at 155.0 s, 14.0 s of it compiling and 1.1 s capturing\n")

    monkeypatch.setattr(script.time, "sleep", nap)
    script.built(log)
    assert naps == [0.5, 0.5, 0.5]
    other = tmp_path / "other"
    other.write_text("cold start: the engine is open at 120.5 s, 14.0 s of it compiling and 1.1 s capturing\n")
    monkeypatch.setattr(script.paper, "BUILT_S", -1.0)  # its time is over at once
    with pytest.raises(RuntimeError, match="did not build its head"):
        script.built(other)


def test_main_starts_one_job_and_prints_its_result_and_the_list_price(script, monkeypatch, capsys):
    spawned = []

    class Job:
        def spawn(self, *given):
            spawned.append(given)
            return types.SimpleNamespace(get=lambda: {"E11": [], "seconds": 3600.0})

    monkeypatch.setattr(script, "check_job", Job())
    script.main.info.raw_f(data="M1-10/a,M1-10/b", ways='[["dev", 5, true]]', pages=3, plain=2, minutes=30)
    out = capsys.readouterr().out
    assert spawned[0][:5] == (["M1-10/a", "M1-10/b"], [["dev", 5, True]], {}, 3, 2) and spawned[0][6:] == ("", False)
    assert json.loads(out.rsplit("\n", 2)[0]) == {"E11": [], "seconds": 3600.0}
    assert out.endswith("$6.39\n")  # an hour of the worker's host at the list price


DUMMY = "XXXX.DUMMY.TOKEN.XXXX"


def test_the_checks_of_the_release_have_its_limits_of_a_session(script, monkeypatch):
    saved = {name: sys.modules.pop(name) for name in ("check_live", "saplex.serve.cloud_app")}
    cloud = vars(serve).pop("cloud_app")
    try:
        monkeypatch.setenv("SAPLEX_ENGINE", "fake")
        monkeypatch.setenv("SAPLEX_CHECK_RELEASE", "1")  # what the image of `release_job` sets
        monkeypatch.delenv("SAPLEX_SESSION_S")
        monkeypatch.delenv("SAPLEX_SILENCE_S")
        assert importlib.import_module("check_live").RELEASE == "SAPLEX_CHECK_RELEASE"
        assert "SAPLEX_SESSION_S" not in os.environ and "SAPLEX_SILENCE_S" not in os.environ  # 60 s and 20 s
    finally:
        sys.modules.update(saved)
        serve.cloud_app = cloud


def test_a_gateway_of_the_release_checks_asks_turnstile_with_its_test_key(script, tmp_path, monkeypatch):
    built, served = [], []
    monkeypatch.setattr(script.gateway, "build", lambda *given: built.append(given) or "the gateway")
    monkeypatch.setattr(script, "serve", lambda asgi, port: served.append((asgi, port)))
    monkeypatch.setattr(script.gateway, "turnstile", gateway.turnstile)  # put back behind the test
    monkeypatch.setenv("SAPLEX_HEAD", "/runs/M7-D3/a/pack.pt")
    script.gate(8002, "", True, str(tmp_path / "ledger.db"))
    ((environ, db, worker, _, cold),) = built
    assert environ["SAPLEX_TURNSTILE_SECRET"] == "1x0000000000000000000000000000000AA"  # Cloudflare's, for tests
    assert script.gateway.turnstile is gateway.turnstile  # asked for real
    assert environ["SAPLEX_VISITOR_SESSIONS"] == "" and environ["SAPLEX_HEAD"] == "/runs/M7-D3/a/pack.pt"
    assert environ["SAPLEX_OPEN"] == "1" and environ["SAPLEX_RECORD"] == "0" and not gateway.recording(environ)
    assert sqlite3.connect(tmp_path / "ledger.db").execute("SELECT count(*) FROM slot").fetchone() == (1,)
    assert served == [("the gateway", 8002)] and worker == "http://127.0.0.1:8000" and cold == script.cloud_app.COLD_S


def test_the_load_counts_the_sessions_that_passed_and_keeps_why_the_others_failed(
    script, tmp_path, capsys, monkeypatch
):
    calls = []

    def visit(url, origin, bot, seconds, dropouts=None, db=None):
        calls.append((url, origin, bot, seconds, dropouts, db))
        print(f"ok    the relay is ready ({len(calls)})")
        if len(calls) == 3:
            raise SystemExit("FAIL  POST /api/session is answered with 403 {'reason': 'quota'}")
        if len(calls) == 2:
            print("FAIL  the relay closed the session with the reason stale")
        return [True, len(calls) != 2]

    monkeypatch.setitem(sys.modules, "smoke_deploy", types.SimpleNamespace(visit=visit, DUMMY=DUMMY))
    found = script.load(4, str(tmp_path / "ledger.db"))
    assert found == {
        "passed": 2,
        "of": 4,
        "failed": [
            {"session": 2, "lines": ["FAIL  the relay closed the session with the reason stale"]},
            {"session": 3, "lines": ["FAIL  POST /api/session is answered with 403 {'reason': 'quota'}"]},
        ],
    }
    assert calls[0][:5] == ("http://127.0.0.1:8001", "http://127.0.0.1:8080", DUMMY, 50.0, 0.02)
    assert all(call[5] is calls[0][5] for call in calls)  # the ledger of the gateway, read by one connection
    out = capsys.readouterr().out
    assert out.startswith("session 1 of 4\nok    the relay is ready (1)\nsession 2 of 4\n") and "session 4 of 4" in out


def test_lemons_live_check_runs_on_a_gateway_of_its_own_at_the_revision_of_the_profile(script, monkeypatch, capsys):
    gates, ran = [], []
    monkeypatch.setattr(script, "gate", lambda port, sessions, bot: gates.append((port, sessions, bot)))
    monkeypatch.setattr(script.cloud_app, "PROFILE", str(ROOT / "configs" / "serve" / "profile_ja_live.yaml"))

    def run(command, **how):
        ran.append((command, how))
        return types.SimpleNamespace(stdout='{"ok": true, "mode": "smart"}\n', stderr="")

    monkeypatch.setattr(script.subprocess, "run", run)
    found = script.lemon("smart", 8002, True)
    assert gates == [(8002, "", True)] and found["ok"] is True and found["mode"] == "smart" and found["seconds"] >= 0
    gateway_, origin = ["--gateway", "http://127.0.0.1:8002"], ["--origin", "http://127.0.0.1:8080"]
    revision = ["--expect-revision", "M7-C2/20261214T000634Z"]  # the C2 pack (decision 0151)
    assert ran[0][0] == ["node", "tools/live-check.mjs", *gateway_, *origin, "--mode", "smart", *revision]
    assert ran[0][1] == {"cwd": "/lemon", "capture_output": True, "text": True, "timeout": 300}
    assert json.loads(capsys.readouterr().out)["lemon"] == found
    monkeypatch.setattr(script.subprocess, "run", lambda command, **how: types.SimpleNamespace(stdout="", stderr="!"))
    assert script.lemon("direct", 8003, False) | {"seconds": 0} == {"ok": False, "said": "!", "seconds": 0}

    def late(command, **how):
        raise subprocess.TimeoutExpired(command, how["timeout"])

    monkeypatch.setattr(script.subprocess, "run", late)
    assert script.lemon("direct", 8004, False)["said"] == "no summary within 300 s"


def test_the_release_checks_run_lemon_while_the_head_builds_then_in_both_modes_then_the_load(script, monkeypatch):
    steps = []

    @contextlib.contextmanager
    def worker(work):
        (work / "worker").write_text("cold start: the engine is open at 90.0 s\nanother line\n")
        steps.append("started")
        yield
        steps.append("ended")

    monkeypatch.setenv("SAPLEX_HEAD", "")  # put back behind the test
    monkeypatch.setattr(script, "worker", worker)
    monkeypatch.setattr(script, "built", lambda log: steps.append("built"))
    monkeypatch.setattr(script, "lemon", lambda mode, port, bot: steps.append((mode, port, bot)) or {"ok": True})
    monkeypatch.setattr(script, "gate", lambda port, sessions, bot, db: steps.append(("gate", port, sessions, bot)))
    monkeypatch.setattr(script, "load", lambda count, db: steps.append(("load", count)) or {"passed": count})
    monkeypatch.setitem(sys.modules, "smoke_deploy", types.SimpleNamespace(DUMMY=DUMMY))
    test_key = script.TURNSTILE_TEST
    monkeypatch.setattr(script.gateway, "turnstile", lambda secret: lambda token: (secret, token) == (test_key, DUMMY))
    found = script.release_job.local(20, True, "/runs/M7-D3/a/pack.pt")
    assert steps == [
        "started",
        ("smart", 8002, True),  # at once, while the worker builds its head
        "built",
        ("direct", 8003, True),
        ("smart", 8004, True),
        ("gate", 8001, "25", True),
        ("load", 20),
        "ended",
    ]
    assert found["lemon"] == [{"ok": True, "while": "building"}, {"ok": True}, {"ok": True}]
    assert found["bot_check"] == "Turnstile, test key" and found["load"] == {"passed": 20}
    assert found["worker"] == ["cold start: the engine is open at 90.0 s"] and os.environ["SAPLEX_HEAD"]
    assert "SAPLEX_RECORD" not in os.environ or os.environ["SAPLEX_RECORD"] != "1"  # nothing is recorded
    steps.clear()
    monkeypatch.setattr(script.gateway, "turnstile", lambda secret: lambda token: False)  # Turnstile not reached
    found = script.release_job.local(0, True)
    assert steps == ["started", ("direct", 8002, False), "ended"] and "load" not in found
    assert found["bot_check"] == "yes to every token: Turnstile not reached"


def test_main_runs_the_checks_of_the_release_apart_from_the_levels(script, monkeypatch):
    spawned = []

    class Job:
        def spawn(self, *given):
            spawned.append(given)
            return types.SimpleNamespace(get=lambda: {"lemon": [], "seconds": 1800.0})

    monkeypatch.setattr(script, "release_job", Job())
    monkeypatch.setattr(script, "LEMON", "/a/checkout/of/lemon")
    script.main.info.raw_f(load=20, lemon=True, head="/runs/M7-D3/a/pack.pt")
    assert spawned == [(20, True, "/runs/M7-D3/a/pack.pt")]
    with pytest.raises(SystemExit, match="M6-08"):
        script.main.info.raw_f(data="M1-10/a", ways='[["dev", 4, true]]', load=20)
    monkeypatch.setattr(script, "LEMON", "")
    with pytest.raises(SystemExit, match="SAPLEX_LEMON"):
        script.main.info.raw_f(lemon=True)
    assert len(spawned) == 1
