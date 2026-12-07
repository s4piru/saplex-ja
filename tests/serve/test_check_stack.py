"""Tests of scripts/check_stack.py without the provider: no account, no container, no server and no network.

`modal` is a stand-in that notes what the script asks of it. The steps of the check that serve or connect are
replaced by functions that note their arguments; the way with a delay runs on the fake clock of the relay tests.
"""

import asyncio
import importlib
import logging
import sqlite3
import sys
import types
from importlib.metadata import requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from test_relay import fake_clock, now

from saplex.serve import gateway, ledger

ROOT = Path(__file__).resolve().parents[2]
SECRETS = {name: f"the real {name}" for name in gateway.SECRETS}


class Image:
    """An image as the list of the steps that built it."""

    def __init__(self, steps=()):
        self.steps = steps

    def __getattr__(self, step):
        return lambda *args, **how: Image((*self.steps, (step, *args, *how.values())))


def stand_in_for_modal():
    """A client that knows plain functions and a local entry point, and nothing that could be reached from
    outside: a server or a web endpoint in the script would fail its import."""
    modal = types.ModuleType("modal")
    modal.functions, modal.apps = {}, []

    class App:
        def __init__(self, name, **options):
            modal.apps.append((name, options))

        def function(self, **options):
            def register(function):
                modal.functions[function.__name__] = options
                function.remote = function
                return function

            return register

        def local_entrypoint(self):
            return lambda function: function

    modal.App = App
    modal.Image = Image()
    modal.Secret = types.SimpleNamespace(from_name=lambda name, required_keys: (name, required_keys))
    return modal


@pytest.fixture
def script(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", stand_in_for_modal())
    sys.modules.pop("check_stack", None)
    yield importlib.import_module("check_stack")
    sys.modules.pop("check_stack", None)
    for name in ("saplex.serve.gateway", "saplex.serve.relay"):  # a check has made their lines at INFO its own
        logging.getLogger(name).setLevel(logging.NOTSET)


def test_the_app_is_one_plain_function_on_a_cpu_with_the_secret_of_the_demo(script):
    modal = sys.modules["modal"]
    (name, options), (job,) = modal.apps[0], modal.functions.items()
    assert name == "saplex-check-stack" != "saplex-demo" and len(modal.apps) == 1
    assert job == (
        "check_job",
        {"secrets": [("saplex-demo", list(gateway.SECRETS))], "cpu": 1, "memory": 1024, "timeout": 600},
    )
    base, install, sources, locks = options["image"].steps
    assert base == ("debian_slim", "3.12") and sources == ("add_local_python_source", "saplex", "smoke_deploy")
    assert locks == ("add_local_dir", ROOT / "locks", "/root/locks")
    declared = [Requirement(line) for line in requires("saplex-ja")]
    for pin in map(Requirement, install[1:]):
        (version,) = (spec.version for spec in pin.specifier if spec.operator == "==")
        assert any(pin.name == one.name and version in one.specifier for one in declared), str(pin)
    assert {Requirement(pin).name for pin in install[1:]} == {"uvicorn", "websockets", "numpy", "psycopg"}


def test_the_gateway_of_the_check_is_open_for_its_own_origin_and_uses_neither_the_bot_key_nor_the_worker_token(script):
    environ = script.settings({**SECRETS, "PATH": "/usr/bin"})
    assert set(environ) == {*gateway.SETTINGS, *gateway.SECRETS}
    assert (environ["SAPLEX_OPEN"], environ["SAPLEX_ORIGINS"]) == ("1", "https://check-stack.invalid")
    kept = ("SAPLEX_TICKET_KEY", "SAPLEX_VISITOR_SALT", "SAPLEX_LEDGER_DSN")
    assert {name for name in gateway.SECRETS if environ[name] == SECRETS[name]} == set(kept)
    assert environ["SAPLEX_TURNSTILE_SECRET"] == "1x0000000000000000000000000000000AA"  # Turnstile's "always passes"
    assert gateway.proxy_token(environ) == {"Modal-Key": "wk-check", "Modal-Secret": "ws-check"}
    with pytest.raises(KeyError):
        script.settings({})  # a container without the secret


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now


def test_timings_are_the_medians_of_five_transactions_each_and_change_nothing(script, monkeypatch, tmp_path, capsys):
    db = sqlite3.connect(tmp_path / "ledger.db")
    ledger.create(db)
    clock = Clock()
    took = iter([0.5, 0.7, 0.6, 9.0, 0.66, 0.9, 1.1, 1.0, 0.1, 1.0])

    class Timed(ledger.Ledger):
        def slot_epoch(self):
            clock.now += next(took)
            return super().slot_epoch()

        def reap(self, at):
            clock.now += next(took)
            super().reap(at)

    monkeypatch.setattr(script, "time", clock)
    monkeypatch.setattr(script, "Ledger", Timed)
    script.timings(db)
    assert capsys.readouterr().out.splitlines() == [
        "      the ledger: slot_epoch takes 660 ms (median of 5)",
        "      the ledger: reap takes 1000 ms (median of 5)",
    ]
    assert db.execute("SELECT lease_id, epoch FROM slot").fetchall() == [(None, 0)] and not db.in_transaction


class Writer:
    """The writing end of a connection: what was written, and when."""

    def __init__(self):
        self.written = []

    def write(self, piece):
        self.written.append((round(now(), 3), piece))

    def close(self):
        self.written.append((round(now(), 3), "closed"))


@fake_clock
async def test_the_slow_way_passes_every_piece_on_150_ms_late_and_in_order(script):
    reader, writer = asyncio.StreamReader(), Writer()
    passing = asyncio.ensure_future(script.late(reader, writer, 0.15))
    reader.feed_data(b"one")
    await asyncio.sleep(0)
    reader.feed_data(b"two")  # in the same moment: the order holds
    await asyncio.sleep(0.1)
    reader.feed_data(b"three")
    await asyncio.sleep(0.02)
    reader.feed_eof()
    await passing
    assert writer.written == [(0.15, b"one"), (0.15, b"two"), (0.25, b"three"), (0.27, "closed")]


@fake_clock
async def test_a_connection_that_breaks_is_the_end_of_the_slow_way(script):
    class Broken:
        async def read(self, size):
            raise ConnectionResetError

    writer = Writer()
    await script.late(Broken(), writer, 0.15)
    assert writer.written == [(0.15, "closed")]


class Steps:
    """The steps of the check that serve, connect or visit, as functions that note what they are asked."""

    def __init__(self, script, monkeypatch, tmp_path, visit=None):
        self.served, self.slowed, self.built, self.visits, self.asked = [], [], [], [], []
        self.fail = visit
        (tmp_path / "prices.json").write_text((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
        path = tmp_path / "ledger.db"
        ledger.create(sqlite3.connect(path))
        for name, value in SECRETS.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("MODAL_REGION", "ap-northeast-1")
        monkeypatch.delenv("MODAL_CLOUD_PROVIDER", raising=False)
        monkeypatch.setattr(script, "LOCKS", str(tmp_path))
        monkeypatch.setattr(script.store, "connect", lambda dsn: self.asked.append(dsn) or sqlite3.connect(path))
        monkeypatch.setattr(script, "serve", lambda asgi, port, **how: self.served.append((asgi, port, how)))
        monkeypatch.setattr(script, "slow", lambda *args: self.slowed.append(args))
        monkeypatch.setattr(
            script.gateway, "build", lambda *args: self.built.append(args) or f"gateway {len(self.built)}"
        )
        monkeypatch.setattr(script.smoke_deploy, "visit", self.visit)
        monkeypatch.setattr(script.smoke_deploy, "ask", lambda method, url, headers: (200, None))
        monkeypatch.setattr(script, "worker_app", lambda *args: self.worker)

    async def worker(self, scope, receive, send):
        """A worker during whose conversation the gateway asks it twice by HTTP."""
        if scope["type"] == "websocket":
            for _ in range(2):
                await self.served[0][0]({"type": "http"}, receive, send)

    def visit(self, *args):
        self.visits.append(args)
        if self.fail and len(self.visits) == 1:
            raise self.fail
        for kind in ("http", "websocket", "http"):  # the worker is also asked before and after a conversation
            asyncio.run(self.served[0][0]({"type": kind}, None, None))
        logging.getLogger("saplex.serve.relay").info("conversation: %s after 40.0 s", args[-1])
        logging.getLogger("saplex.serve.admission").info("lease a-lease-id ended")
        print(f"ok    the relay closed the session with the reason {args[-1]}")


def test_check_serves_the_stack_on_the_loopback_interface_and_visits_it_four_times(script, monkeypatch, tmp_path):
    steps = Steps(script, monkeypatch, tmp_path)
    assert script.check() == [
        "      the container runs in the region ap-northeast-1 of the cloud unknown",
        "      the ledger: slot_epoch takes 0 ms (median of 5)",
        "      the ledger: reap takes 0 ms (median of 5)",
        "      a session of 40 s, the worker reached straight:",
        "      conversation: end after 40.0 s",  # the line of the log of the worker, and none that names a lease
        "ok    the relay closed the session with the reason end",
        "ok    2 requests of the gateway reached the worker while it held the conversation"
        " (one at its start, then one every 30 s)",
        "ok    a request without X-Forwarded-For, as the probe sends one, gets 200",
        "      a session of 40 s, 150 ms on each way to the worker and back:",
        "      conversation: end after 40.0 s",
        "ok    the relay closed the session with the reason end",
        "      a session of 40 s, the microphone in bursts of 0.24 s: inside the slack",
        "      conversation: end after 40.0 s",
        "ok    the relay closed the session with the reason end",
        "      a session with the microphone in bursts of 0.50 s: `stale` is its end",
        "      conversation: stale after 40.0 s",
        "ok    the relay closed the session with the reason stale",
    ]
    assert logging.getLogger("saplex").handlers == []  # the log of the package is the check's only while it runs
    # The worker, and a gateway for each way to it: straight, and through the port that is 150 ms late.
    limit = {"ws_max_size": 1024}
    assert [(port, how) for _, port, how in steps.served] == [
        (8001, {"lifespan": "off", **limit}),
        (8003, limit),
        (8004, limit),
    ]
    assert steps.slowed == [(8002, 8001, 0.15)] and [served[0] for served in steps.served[1:]] == [
        "gateway 1",
        "gateway 2",
    ]
    (environ, _, straight, price, cold_s), (_, _, late, _, _) = steps.built
    assert (straight, late, cold_s) == ("http://127.0.0.1:8001", "http://127.0.0.1:8002", 60)
    assert environ == script.settings(SECRETS) and 3600 * price == pytest.approx(0.0553, abs=0.0001)
    assert steps.asked == 3 * [SECRETS["SAPLEX_LEDGER_DSN"]]  # the timings, and a connection for each gateway
    # Each visit has an address of its own, the test token of the bot check and the origin of the check. The third
    # and the fourth send in bursts: three frames at a time, and more than the relay keeps.
    assert [visit[:4] for visit in steps.visits] == [
        (f"http://127.0.0.1:{port}", "https://check-stack.invalid", "XXXX.DUMMY.TOKEN.XXXX", 40.0)
        for port in (8003, 8004, 8003, 8003)
    ]
    assert len({visit[4] for visit in steps.visits}) == 4 and all(
        visit[4].startswith("198.18.") for visit in steps.visits
    )
    assert [visit[5:] for visit in steps.visits] == [(0.0, "end"), (0.0, "end"), (0.24, "end"), (0.5, "stale")]


@pytest.mark.parametrize(
    ("error", "line"),
    [
        (SystemExit("FAIL  POST /api/session is answered with 403 {'reason': 'budget'}"), None),
        (
            RuntimeError("cannot reach postgresql://owner:a-password@store.example"),
            "FAIL  RuntimeError at test_check_stack.py:",
        ),
    ],
)
def test_a_step_that_stops_or_raises_is_a_line_that_fails_and_the_steps_after_it_run(
    script, monkeypatch, tmp_path, error, line
):
    steps = Steps(script, monkeypatch, tmp_path, visit=error)
    lines = script.check()
    assert lines[4].startswith(line or str(error)) and "a-password" not in "\n".join(lines)
    assert lines[5:9] == [
        "FAIL  0 requests of the gateway reached the worker while it held the conversation"
        " (one at its start, then one every 30 s)",
        "ok    a request without X-Forwarded-For, as the probe sends one, gets 200",
        "      a session of 40 s, 150 ms on each way to the worker and back:",
        "      conversation: end after 40.0 s",
    ]
    assert len(steps.visits) == 4


def test_a_stack_that_does_not_start_is_one_line_and_nobody_visits_it(script, monkeypatch, tmp_path):
    steps = Steps(script, monkeypatch, tmp_path)
    monkeypatch.setattr(script, "serve", lambda *args, **how: (_ for _ in ()).throw(RuntimeError("no server listens")))
    lines = script.check()
    assert len(lines) == 4 and lines[3].startswith("FAIL  RuntimeError at test_check_stack.py:")
    assert steps.visits == []


@pytest.mark.parametrize(("lines", "status"), [(["ok    a", "      b"], None), (["ok    a", "FAIL  b"], 1)])
def test_the_entry_point_prints_the_lines_of_the_container_and_fails_with_them(
    script, monkeypatch, capsys, lines, status
):
    monkeypatch.setattr(script.check_job, "remote", lambda: lines)
    if status:
        with pytest.raises(SystemExit) as stopped:
            script.main()
        assert stopped.value.code == status
    else:
        script.main()
    assert capsys.readouterr().out.splitlines() == lines


def test_the_real_client_accepts_the_app_and_its_function():
    modal = pytest.importorskip("modal")
    sys.modules.pop("check_stack", None)
    script = importlib.import_module("check_stack")
    sys.modules.pop("check_stack", None)
    assert script.app.name == "saplex-check-stack" and isinstance(script.check_job, modal.Function)
