"""Tests of scripts/smoke_deploy.py without a deployment: no network, no `modal` command, no waiting.

The clock of the script is a counter that `sleep` moves, the two addresses are answered by scripted functions, and
the connections are objects that answer as the worker and the relay do.
"""

import io
import json
import runpy
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

import numpy as np
import pytest
import smoke_deploy

from saplex.serve import ledger
from saplex.serve.protocol import AGENT, MAX_CONTROL_BYTES, pack_audio, pack_control, unpack_audio, unpack_control

WORKER, GATEWAY, ORIGIN = "https://worker.example", "https://gateway.example", "https://page.example"
TOKEN = {"Modal-Key": "wk-made-up", "Modal-Secret": "ws-made-up"}
T0 = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(smoke_deploy, "time", clock)
    return clock


class Closed(Exception):
    """Stands in for `websockets.exceptions.ConnectionClosed`: `rcvd` is the close frame that came, if one did."""

    rcvd = None


class Left(Closed):
    """A connection that the other end closed with a close frame."""

    rcvd = types.SimpleNamespace(code=1001)


class Refused(Exception):
    """Stands in for `websockets.exceptions.InvalidStatus`."""

    def __init__(self, status):
        self.response = types.SimpleNamespace(status_code=status)


@pytest.fixture(autouse=True)
def websockets(monkeypatch):
    exceptions = types.SimpleNamespace(ConnectionClosed=Closed, InvalidStatus=Refused)
    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(exceptions=exceptions))
    monkeypatch.setitem(sys.modules, "websockets.exceptions", exceptions)


class RelaySocket:
    """A connection to a relay, or to a worker as the gateway has one: `ready` for the first message, a frame of
    the agent for every fourth mic packet, `closed` for `end`. With `stale_after`, the other end closes the session
    itself when that many packets have come. An answer takes `way` seconds to come."""

    def __init__(self, clock, stale_after=None, way=0.0):
        self.clock, self.stale_after, self.way = clock, stale_after, way
        self.sent, self.answers, self.times = [], [], []

    def send(self, data):
        if self.answers and isinstance(self.answers[-1], type):
            raise self.answers[-1]
        self.sent.append(data)
        self.times.append(self.clock.now)
        packets = sum(isinstance(message, bytes) for message in self.sent)
        if isinstance(data, str):
            ready = pack_control("ready", engine="fake", revision="none", frame_samples=1920, deadline=180.0)
            self.answers.append(ready if len(self.sent) == 1 else pack_control("closed", reason="end"))
        elif packets == self.stale_after:
            self.answers += [pack_control("closed", reason="stale"), Closed]
        elif packets % 4 == 0:
            frame = packets // 4 - 1
            self.answers.append(pack_audio(AGENT, frame, 1920 * frame, smoke_deploy.tone(1920 * frame, 1920)))

    def recv(self, timeout):
        if not self.answers:
            raise TimeoutError
        if isinstance(self.answers[0], type):
            raise self.answers[0]
        self.clock.sleep(self.way)
        return self.answers.pop(0)

    def close(self):
        self.sent.append("closed by the script")


class Late(RelaySocket):
    """A relay whose last words reach the script only when a `send` has met the end of the connection, as they do
    when they arrive while the script sleeps."""

    met = False

    def send(self, data):
        try:
            super().send(data)
        except Closed:
            self.met = True
            raise

    def recv(self, timeout):
        if self.sent[1:] and not self.met:
            raise TimeoutError
        return super().recv(timeout)


class Cut(RelaySocket):
    """A connection that is cut after ten mic packets, as under a server that the provider stops: no `closed`."""

    def send(self, data):
        super().send(data)
        if len(self.sent) == 11:
            self.answers.append(Closed)


class Unreached(RelaySocket):
    """A relay that cannot reach its worker: `closed` for `hello`."""

    def send(self, data):
        if self.answers:
            raise Closed
        self.sent.append(data)
        self.answers += [pack_control("closed", reason="engine"), Closed]


def test_the_tone_is_loud_enough_to_be_speech_runs_on_in_phase_and_fits_a_mic_packet():
    whole = smoke_deploy.tone(0, 960)
    assert whole.dtype == np.int16 and 8000 < np.abs(whole).max() <= 8192  # speech is anything beyond 1024
    assert np.array_equal(np.concatenate([smoke_deploy.tone(0, 480), smoke_deploy.tone(480, 480)]), whole)
    assert len(pack_audio(1, 0, 0, smoke_deploy.tone(0, 480))) == 976 <= MAX_CONTROL_BYTES


def test_ask_returns_the_status_and_the_json_of_an_answer_also_of_a_refusal(monkeypatch):
    asked = []

    def urlopen(request, timeout):
        asked.append((request.get_method(), request.full_url, dict(request.header_items()), request.data, timeout))
        if request.full_url.endswith("/silent"):
            raise TimeoutError("timed out")
        if request.full_url.endswith("/refused"):
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"modal-http: missing credentials"))
        answer = io.BytesIO(b'{"state": "queued"}')
        answer.status = 202
        return answer

    monkeypatch.setattr(smoke_deploy, "urlopen", urlopen)
    assert smoke_deploy.ask("POST", GATEWAY + "/api/session", {"Origin": ORIGIN}, {"key": "k"}) == (
        202,
        {"state": "queued"},
    )
    assert smoke_deploy.ask("GET", WORKER + "/refused", {}) == (401, None)
    assert smoke_deploy.ask("GET", WORKER + "/silent", {}) == (0, None)
    assert asked == [
        ("POST", GATEWAY + "/api/session", {"Origin": ORIGIN}, b'{"key": "k"}', 10),
        ("GET", WORKER + "/refused", {}, None, 10),
        ("GET", WORKER + "/silent", {}, None, 10),
    ]


def test_containers_are_those_of_the_app_that_the_modal_command_lists(monkeypatch):
    rows = [
        {"container_id": "ta-1", "app_id": "ap-1", "app_name": "saplex-demo", "start_time": "2026-12-03 12:00"},
        {"container_id": "ta-2", "app_id": "ap-2", "app_name": "saplex-measure-baseline", "start_time": "Pending"},
        {"container_id": "ta-3", "app_id": "ap-1", "app_name": "saplex-demo", "start_time": "Pending"},
    ]
    ran = []

    def run(command, **how):
        ran.append((command, how))
        return types.SimpleNamespace(stdout=json.dumps(rows))

    monkeypatch.setattr(smoke_deploy.subprocess, "run", run)
    assert smoke_deploy.containers() == {"ta-1", "ta-3"}
    assert ran == [(["modal", "container", "list", "--json"], {"capture_output": True, "text": True, "check": True})]


def test_containers_are_those_of_the_app_that_saplex_app_names(monkeypatch):
    rows = [{"container_id": "ta-1", "app_name": "saplex-demo"}, {"container_id": "ta-2", "app_name": "saplex-load"}]
    listed = types.SimpleNamespace(stdout=json.dumps(rows))
    monkeypatch.setattr(smoke_deploy.subprocess, "run", lambda *_, **how: listed)
    monkeypatch.setenv("SAPLEX_APP", "saplex-load")
    script = runpy.run_path(smoke_deploy.__file__)  # the script as it starts for a deployment under that name
    assert (script["APP"], script["containers"]()) == ("saplex-load", {"ta-2"})
    monkeypatch.delenv("SAPLEX_APP")
    assert runpy.run_path(smoke_deploy.__file__)["APP"] == "saplex-demo"


def test_dial_connects_with_the_headers_and_the_waits_of_the_gateway(monkeypatch):
    asked = []
    client = types.SimpleNamespace(connect=lambda url, **how: asked.append((url, how)) or "the connection")
    monkeypatch.setitem(sys.modules, "websockets.sync", types.ModuleType("websockets.sync"))
    monkeypatch.setitem(sys.modules, "websockets.sync.client", client)
    assert smoke_deploy.dial("wss://worker.example", TOKEN) == "the connection"
    how = {"additional_headers": TOKEN, "compression": None, "open_timeout": 5.0, "close_timeout": 1.0}
    assert asked == [("wss://worker.example", how)]


def test_a_handshake_is_the_status_of_its_refusal_or_101(monkeypatch, clock):
    socket = RelaySocket(clock)
    dialled = []
    monkeypatch.setattr(smoke_deploy, "dial", lambda url, headers: dialled.append((url, headers)) or socket)
    assert smoke_deploy.handshake("wss://worker.example") == 101 and socket.sent == ["closed by the script"]
    assert dialled == [("wss://worker.example", {})]  # no token

    monkeypatch.setattr(smoke_deploy, "dial", lambda url, headers: (_ for _ in ()).throw(Refused(401)))
    assert smoke_deploy.handshake("wss://worker.example") == 401


class Deployed:
    """A worker behind the proxy of the provider, as the script sees it: scripted answers, and what was asked."""

    def __init__(self, monkeypatch, clock, with_token=(503, 503, 200), without_token=401, handshake=401, started=()):
        self.asked, self.dialled, self.with_token, self.without_token = [], [], list(with_token), without_token
        self.socket = RelaySocket(clock, way=0.03)
        self.listed = [{"ta-gateway"}, {"ta-gateway", *started}]
        monkeypatch.setenv("SAPLEX_WORKER_KEY", TOKEN["Modal-Key"])
        monkeypatch.setenv("SAPLEX_WORKER_SECRET", TOKEN["Modal-Secret"])
        monkeypatch.setattr(smoke_deploy, "ask", self.ask)
        monkeypatch.setattr(smoke_deploy, "handshake", lambda url: self.asked.append(url) or handshake)
        monkeypatch.setattr(smoke_deploy, "containers", lambda: self.listed.pop(0))
        monkeypatch.setattr(smoke_deploy, "dial", self.dial)

    def ask(self, method, url, headers):
        self.asked.append((method, url, headers))
        status = self.with_token.pop(0) if headers else self.without_token
        return status, None

    def dial(self, url, headers):
        self.dialled.append((url, headers))
        return self.socket


def lines(capsys):
    return capsys.readouterr().out.splitlines()


def test_worker_checks_the_refusals_measures_the_cold_start_and_holds_a_conversation(monkeypatch, clock, capsys):
    deployed = Deployed(monkeypatch, clock)
    assert smoke_deploy.worker(WORKER) == [True, True, True, True, True, True, True]
    assert lines(capsys) == [
        "ok    a request without a proxy token is answered with 401 (401: refused)",
        "ok    a WebSocket handshake without a proxy token is answered with 401",
        "ok    0 container(s) of saplex-demo started in the 20 s after these requests",
        "ok    the first request with the token is answered with 503 (503: no container)",
        "      cold start: 2.0 s from that request to the first 200",  # two polls, a second apart
        "ok    the worker is ready with the engine fake none after 0.03 s",
        "ok    4 s of a tone went up and 4.0 s of audio came back, 50 packets with sound, 0 tokens; "
        "a packet came 10 ms after its frame (median), the latest 10 ms",
        "ok    the worker closed the conversation with the reason end",
    ]
    # The refusals are asked for without the token, before anything is asked with it; the conversation has it.
    assert deployed.asked == [("GET", WORKER, {}), "wss://worker.example", *3 * [("GET", WORKER, TOKEN)]]
    assert deployed.dialled == [("wss://worker.example", TOKEN)]
    # The worker is told what the gateway tells it, hears 4 s of the tone and `end`, and the connection is closed.
    sent = deployed.socket.sent
    assert json.loads(sent[0]) == {"epoch": 0, "seconds": 60.0} and len(sent) == 203
    assert json.loads(sent[-2]) == {"type": "end"} and sent[-1] == "closed by the script"


@pytest.mark.parametrize(
    ("how", "failed", "line"),
    [
        ({"without_token": 200}, 0, "FAIL  a request without a proxy token is answered with 200 (401: refused)"),
        ({"handshake": 101}, 1, "FAIL  a WebSocket handshake without a proxy token is answered with 101"),
        ({"started": ["ta-worker"]}, 2, "FAIL  1 container(s) of saplex-demo started in the 20 s after these requests"),
        ({"with_token": [200]}, 3, "FAIL  the first request with the token is answered with 200 (503: no container)"),
    ],
)
def test_worker_fails_the_check_that_a_deployment_does_not_pass(monkeypatch, clock, capsys, how, failed, line):
    Deployed(monkeypatch, clock, **how)
    ok = smoke_deploy.worker(WORKER)
    out = lines(capsys)
    assert [n for n, passed in enumerate(ok) if not passed] == [failed] and line in out
    assert ("cold start" in "\n".join(out)) == (failed != 3)  # a worker that was running has no cold start to time


def test_worker_stops_when_the_token_does_not_open_the_worker(monkeypatch, clock):
    Deployed(monkeypatch, clock, with_token=[503, 0, 401])  # no container, no answer in time, refused
    with pytest.raises(SystemExit, match="FAIL  the worker is not ready 2 s later: it answers 401"):
        smoke_deploy.worker(WORKER)


def test_worker_names_what_a_websocket_with_the_token_fails_with(monkeypatch, clock, capsys):
    Deployed(monkeypatch, clock)
    monkeypatch.setattr(smoke_deploy, "dial", lambda url, headers: (_ for _ in ()).throw(Refused(401)))
    assert smoke_deploy.worker(WORKER) == [True, True, True, True, False]
    assert lines(capsys)[-1].startswith("FAIL  a conversation over a WebSocket with the token: Refused")


def test_worker_fails_a_conversation_that_the_worker_closes_itself(monkeypatch, clock, capsys):
    Deployed(monkeypatch, clock).socket = RelaySocket(clock, stale_after=10)
    assert smoke_deploy.worker(WORKER) == [True, True, True, True, True, False, False]
    out = lines(capsys)
    assert out[-2].startswith("FAIL  4 s of a tone went up and 0.2 s of audio came back")
    assert out[-1] == "FAIL  the worker closed the conversation with the reason stale"


def hello(ticket):
    return pack_control("hello", v=2, ticket=ticket, head=False)


def test_converse_says_hello_speaks_in_real_time_and_ends(clock):
    socket = RelaySocket(clock)
    heard = smoke_deploy.converse(socket, hello("the-ticket"), 2)
    assert json.loads(socket.sent[0]) == {"type": "hello", "v": 2, "ticket": "the-ticket", "head": False}
    assert json.loads(socket.sent[-1]) == {"type": "end"} and len(socket.sent) == 102
    packets = [unpack_audio(message) for message in socket.sent[1:-1]]
    assert [(seq, first, len(pcm)) for _, seq, first, pcm in packets] == [(n, 480 * n, 480) for n in range(100)]
    assert np.allclose(socket.times[1:-1], np.arange(100) * 0.02)  # each packet when its 20 ms begin

    found = smoke_deploy.summary(heard)
    assert found["ready"]["engine"] == "fake" and found["reason"] == "end"
    assert (found["seconds"], found["loud"], found["tokens"]) == (2.0, 25, 0)
    # A frame of the tone ends 20 ms after its last packet is sent, and this relay answers at once.
    assert found["ready_s"] == 0.0 and found["late_ms"] == pytest.approx(25 * [-20.0])


def test_a_session_speaks_the_voice_it_is_given_as_the_gateway_would_and_returns_the_tokens(monkeypatch, clock):
    socket = RelaySocket(clock)
    monkeypatch.setattr(smoke_deploy, "dial", lambda url, headers: {("ws://worker", "token"): socket}[url, headers])
    voice = np.arange(48000, dtype=np.int16)
    found, tokens = smoke_deploy.session("ws://worker", "token", 5, 2.0, lambda first, n: voice[first : first + n])
    assert json.loads(socket.sent[0]) == {"epoch": 5, "seconds": 6.0}  # the seed, and time enough for the voice
    assert socket.sent[-1] == "closed by the script" and json.loads(socket.sent[-2]) == {"type": "end"}
    packets = [unpack_audio(message) for message in socket.sent[1:-2]]
    assert np.array_equal(np.concatenate([pcm for *_, pcm in packets]), voice)
    assert (found["seconds"], found["reason"], tokens) == (2.0, "end", [])


def test_converse_notes_when_each_message_came(clock):
    socket = RelaySocket(clock, way=0.25)  # every answer takes 250 ms to come
    found = smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2))
    assert found["ready_s"] == 0.25 and found["reason"] == "end" and found["seconds"] == 2.0
    assert found["late_ms"][0] == pytest.approx(230.0) and min(found["late_ms"]) >= 229.9


def test_converse_stops_when_the_relay_closes_the_session(clock):
    socket = RelaySocket(clock, stale_after=10)
    found = smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2))
    assert len(socket.sent) == 11 and found["reason"] == "stale" and found["seconds"] == 0.16

    socket = Late(clock, stale_after=10)  # the next `send` meets the end, and the reason is read after it
    found = smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2))
    assert len(socket.sent) == 11 and found["reason"] == "stale" and found["ready"]["engine"] == "fake"

    socket = RelaySocket(clock)  # the connection is cut after ten packets: no `closed` comes
    send = socket.send
    socket.send = lambda data: send(data) or (len(socket.sent) == 11 and socket.answers.append(Closed))
    found = smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2))
    assert len(socket.sent) == 11 and found["reason"] is None and found["ready"]["engine"] == "fake"
    # The close code says how: 1006 without a close frame, as under a server that the provider stops.
    assert found["code"] == 1006 and smoke_deploy.ending(found) == (
        "no reason: the connection closed with the code 1006"
    )
    socket = RelaySocket(clock)
    send = socket.send
    socket.send = lambda data: send(data) or (len(socket.sent) == 11 and socket.answers.append(Left))
    assert smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2))["code"] == 1001


def test_converse_sends_the_packets_of_a_burst_together_when_the_last_of_them_is_due(clock):
    socket = RelaySocket(clock)
    found = smoke_deploy.summary(smoke_deploy.converse(socket, hello("the-ticket"), 2, hold=0.2))
    packets = [unpack_audio(message) for message in socket.sent[1:-1]]
    assert [(seq, first) for _, seq, first, _ in packets] == [(n, 480 * n) for n in range(100)]  # none is lost
    assert np.allclose(socket.times[1:-1], np.repeat(0.18 + 0.2 * np.arange(10), 10))  # ten at a time
    assert found["reason"] == "end" and found["seconds"] == 2.0 and found["code"] is None


def test_summary_counts_what_the_relay_sent():
    quiet, loud = np.zeros(1920, np.int16), np.full(1920, -32768, np.int16)
    heard = [
        (1.5, pack_control("ready", engine="llm-jp-moshi-v1", revision="r", frame_samples=1920, deadline=180.0)),
        (1.6, pack_audio(AGENT, 0, 0, quiet)),
        (1.75, pack_audio(AGENT, 1, 1920, loud)),
        (1.75, pack_control("token", frame=1, id=7, kind="content", text="は")),
        (1.76, pack_audio(AGENT, 2, 3840, loud)),
    ]
    found = smoke_deploy.summary(heard)
    assert found.pop("late_ms") == pytest.approx([20.0, 90.0, 20.0])  # the frames end 80, 160 and 240 ms after `ready`
    assert found.pop("lost") == pytest.approx(0.07)  # the second packet came 10 ms after the first was played
    assert found == {
        "ready": json.loads(heard[0][1]),
        "ready_s": 1.5,
        "seconds": 0.24,
        "loud": 2,
        "tokens": 1,
        "reason": None,
        "code": None,
    }
    assert smoke_deploy.heard({**found, "late_ms": [20.0, 90.0, 20.0]}) == (
        "0.2 s of audio came back, 2 packets with sound, 1 tokens; "
        "a packet came 20 ms after its frame (median), the latest 90 ms"
    )
    nothing = {"ready": None, "ready_s": 0.0, "seconds": 0.0, "loud": 0, "tokens": 0, "late_ms": [], "reason": None}
    nothing |= {"code": None, "lost": 0.0}
    assert smoke_deploy.ending(nothing) == "the reason None" and smoke_deploy.ending({"reason": "end"}) == (
        "the reason end"
    )
    assert smoke_deploy.summary([]) == nothing
    assert smoke_deploy.heard(nothing) == "0.0 s of audio came back, 0 packets with sound, 0 tokens"


def test_hold_up_is_the_median_of_the_polls_less_the_median_of_the_requests_without_the_ledger(monkeypatch, clock):
    took = {"/api/session/nobody": [0.03, 0.9, 0.03, 0.02, 0.04], "/": [0.01, 0.01, 0.5, 0.02, 0.01]}
    asked = []

    def ask(method, url, headers):
        asked.append((method, headers))
        clock.sleep(took[url.removeprefix(GATEWAY)].pop(0))

    monkeypatch.setattr(smoke_deploy, "ask", ask)
    assert smoke_deploy.hold_up(GATEWAY, {"Origin": ORIGIN}) == pytest.approx(20.0)
    assert asked == 10 * [("GET", {"Origin": ORIGIN})]


class Gateway:
    """The gateway of a deployment whose worker has to start, as the script sees it, on a ledger in SQLite."""

    def __init__(self, monkeypatch, clock, tmp_path, settle=True, refuse=None):
        self.clock, self.path, self.settle, self.refuse = clock, tmp_path / "ledger.db", settle, refuse
        self.posts, self.polls, self.socket, self.dialled = [], 0, RelaySocket(clock), []
        self.cancelled = []  # the paths of the DELETE requests
        ledger.create(sqlite3.connect(self.path))
        self.ledger = ledger.Ledger(sqlite3.connect(self.path), ledger.Limits(day_cents=100, lease_seconds=300.0))
        monkeypatch.setenv("SAPLEX_LEDGER_DSN", "postgresql://owner:a-password@store.example/ledger")
        monkeypatch.setattr(smoke_deploy.store, "connect", lambda dsn: sqlite3.connect(self.path))
        monkeypatch.setattr(smoke_deploy, "ask", self.ask)
        monkeypatch.setattr(
            smoke_deploy, "dial", lambda url, headers: self.dialled.append((url, headers)) or self.socket
        )

    def ask(self, method, url, headers, body=None):
        assert headers == {"Origin": ORIGIN, "Content-Type": "application/json", "X-Forwarded-For": "203.0.113.1"}
        path = url.removeprefix(GATEWAY)
        if method == "POST":
            self.posts.append(body)
            if len(self.posts) == 1:
                return 503, None  # the proxy: the gateway has no container yet
            if self.refuse:
                return 403, {"reason": self.refuse}
            self.lease = self.ledger.reserve(body["key"], "a-visitor-hash", 3, T0)
            return 202, {"id": self.lease.id, "state": "starting"}
        if path in ("/", "/api/session/nobody"):
            self.clock.sleep(0.01 if path == "/" else 0.03)  # a transaction of the ledger takes 20 ms
            return 404, {"reason": "unknown"}
        assert path == "/api/session/" + self.lease.id
        if method == "DELETE":
            self.cancelled.append(path)
            return 200, None
        self.polls += 1
        if self.polls < 3:
            return 200, {"id": self.lease.id, "state": "starting"}
        if self.polls == 3:
            return 200, {"id": self.lease.id, "state": "ready", "ticket": "the-ticket-of-the-visit"}
        if self.settle:
            self.ledger.settle(self.lease.id, 2, T0 + timedelta(seconds=10))
        return 200, {"id": self.lease.id, "state": "ended" if self.settle else "active"}


def test_visit_is_one_session_from_the_request_to_the_settled_lease(monkeypatch, clock, tmp_path, capsys):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2) == [True, True, True, True, True]
    out = "\n".join(lines(capsys))
    assert out.splitlines() == [
        "      POST /api/session is answered after 1.0 s",
        "      starting at 1.0 s",
        "      ready at 7.0 s",
        "      a transaction of the ledger adds 20.0 ms to a poll",
        "ok    the relay is ready with the engine fake none after 0.00 s",
        "ok    2 s of a tone went up and 2.0 s of audio came back, 25 packets with sound, 0 tokens; "
        "a packet came -20 ms after its frame (median), the latest -20 ms",
        "ok    the relay closed the session with the reason end",
        "ok    admission says that the session is ended",
        "ok    the lease is settled in the ledger: 3 cent(s) reserved, 2 billed",
        "      2026-12: 2 cent(s) billed, 0 reserved",
        "      2026-12-03: 2 cent(s) billed, 0 reserved",
    ]
    # The request is sent again with the same key, the ticket travels in `hello`, and the connection is closed.
    assert deployed.posts[0] == deployed.posts[1] and deployed.posts[0]["bot"] == "a-bot-token"
    assert deployed.dialled == [("wss://gateway.example/ws", {"Origin": ORIGIN})]
    # A `hello` that the relay takes (the smoke test runs head off).
    assert unpack_control(deployed.socket.sent[0]) == json.loads(hello("the-ticket-of-the-visit"))
    assert deployed.socket.sent[-1] == "closed by the script"
    for secret in ("the-ticket", deployed.lease.id, deployed.posts[0]["key"], "a-password", "a-visitor-hash"):
        assert secret not in out


def test_visit_fails_when_the_lease_is_not_settled(monkeypatch, clock, tmp_path, capsys):
    Gateway(monkeypatch, clock, tmp_path, settle=False)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2) == [True, True, True, False, False]
    out = lines(capsys)
    assert "FAIL  admission says that the session is active" in out
    assert "FAIL  the lease is reserved in the ledger: 3 cent(s) reserved, None billed" in out


@pytest.mark.parametrize(
    ("socket", "passed", "line"),
    [
        (lambda clock: RelaySocket(clock, stale_after=10), [True, False, False, True, True], "reason stale"),
        (Unreached, [False, False, False, True, True], "FAIL  the relay is ready with the engine None"),
        (
            Cut,
            [True, False, False, True, True],
            "FAIL  the relay closed the session with no reason: the connection closed with the code 1006",
        ),
    ],
)
def test_visit_fails_a_session_that_is_not_a_full_one_though_its_lease_is_settled(
    monkeypatch, clock, tmp_path, capsys, socket, passed, line
):
    Gateway(monkeypatch, clock, tmp_path).socket = socket(clock)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2) == passed
    out = "\n".join(lines(capsys))
    assert line in out and "ok    the lease is settled in the ledger: 3 cent(s) reserved, 2 billed" in out


def test_a_visit_in_bursts_that_must_end_with_stale_passes_when_the_relay_ends_it_so(
    monkeypatch, clock, tmp_path, capsys
):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    deployed.socket = RelaySocket(clock, stale_after=10)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, hold=0.1, ends="stale") == 5 * [True]
    assert deployed.socket.times[1:6] == 5 * [pytest.approx(deployed.socket.times[1])]  # five packets at a time
    out = "\n".join(lines(capsys))
    assert "ok    a tone went up until the relay closed; 0.2 s of audio came back, 2 packets with sound" in out
    assert "ok    the relay closed the session with the reason stale" in out


def test_a_visit_that_must_end_with_stale_fails_when_the_relay_takes_its_bursts_to_the_end(
    monkeypatch, clock, tmp_path
):
    Gateway(monkeypatch, clock, tmp_path)  # this relay has more slack than the spec says
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, hold=0.1, ends="stale")[1:3] == [False, False]


def test_visit_reads_the_ledger_it_is_given_without_the_store_of_the_secret(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    monkeypatch.delenv("SAPLEX_LEDGER_DSN")  # the gateway of `scripts/check_live.py` has a ledger on the host
    monkeypatch.setattr(smoke_deploy.store, "connect", lambda dsn: pytest.fail("the store was opened"))
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, db=sqlite3.connect(deployed.path)) == 5 * [True]
    assert unpack_control(deployed.socket.sent[0])["head"] is False


def test_a_visit_may_choose_the_head(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, head=True) == 5 * [True]
    assert unpack_control(deployed.socket.sent[0])["head"] is True


def test_visit_reads_the_lease_of_its_own_request(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path, settle=False)
    other = deployed.ledger.reserve("the-key-of-another-visit", "another-visitor", 3, T0)
    deployed.ledger.settle(other.id, 1, T0)  # the first row of the table is settled; the lease of this visit is not
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2)[-1] is False


def test_visit_stops_with_the_reason_of_a_refusal(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path, refuse="bot")
    with pytest.raises(SystemExit, match="FAIL  POST /api/session is answered with 403 {'reason': 'bot'}"):
        smoke_deploy.visit(GATEWAY, ORIGIN, smoke_deploy.DUMMY, 2)
    assert deployed.dialled == []


def test_lost_is_the_audio_that_the_playout_of_the_page_does_not_play_as_it_was_sent():
    steady = [(0.08 * n, 0.08) for n in range(50)]  # the last one comes at 3.92 s
    assert smoke_deploy.lost(steady) == 0.0 and smoke_deploy.lost([]) == 0.0
    # Less than 60 ms late nothing is heard; 100 ms late the queue was empty for 40 ms and waits 60 ms again.
    assert smoke_deploy.lost([*steady, (4.0 + 0.05, 0.08)]) == pytest.approx(0.0)
    assert smoke_deploy.lost([*steady, (4.0 + 0.10, 0.08)]) == pytest.approx(0.10)
    # The numbers of the worklet itself, run on these packets (128 samples a call, 24 kHz). Five frames at once
    # behind a steady stream: twice 160 ms of audio are dropped.
    assert smoke_deploy.lost([*steady, *[(4.0, 0.08)] * 5]) == pytest.approx(0.32)
    # A stall, then its packets at once: the queue was empty for 180 ms (340 ms), and the silence it put before
    # the first of them is dropped unplayed with 100 ms (260 ms) of audio.
    assert smoke_deploy.lost([*steady, *[(4.24, 0.08)] * 4]) == pytest.approx(0.28)
    assert smoke_deploy.lost([*steady, *[(4.40, 0.08)] * 6]) == pytest.approx(0.60)
    assert smoke_deploy.lost([(0.0, 0.08)] * 3) == pytest.approx(0.10)  # the first packets of a session at once


def test_visit_fails_a_session_that_loses_more_of_the_agents_audio_than_it_may(monkeypatch, clock, tmp_path, capsys):
    Gateway(monkeypatch, clock, tmp_path)
    monkeypatch.setattr(smoke_deploy, "lost", lambda packets: 0.05)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, dropouts=0.02)[3] is False
    assert "FAIL  50 ms of the agent's audio are lost at the loudspeaker: 2.50% (at most 2%)" in lines(capsys)
    (tmp_path / "again").mkdir()
    Gateway(monkeypatch, clock, tmp_path / "again")
    monkeypatch.setattr(smoke_deploy, "lost", lambda packets: 0.04)
    assert smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2, dropouts=0.02) == 6 * [True]


def test_refused_asks_for_a_session_and_sees_that_the_refusal_starts_no_container(monkeypatch, clock, capsys):
    asked, listed = [], [{"ta-1"}, {"ta-1"}, {"ta-1", "ta-2"}, {"ta-1", "ta-2", "ta-3"}]
    # As a gateway with the defaults answers.
    limits = {"session_s": 60.0, "silence_s": 20.0, "visitor_sessions": 2, "head_s": 34.5, "head_wait_s": 60}

    def ask(method, url, headers, body=None):
        asked.append((method, url, headers.get("Origin"), sorted(body or ())))
        return (403, {"reason": "budget", "limits": dict(limits)}) if method == "POST" else (200, None)

    monkeypatch.setattr(smoke_deploy, "ask", ask)
    monkeypatch.setattr(smoke_deploy, "containers", lambda: listed.pop(0))
    assert smoke_deploy.refused(GATEWAY, ORIGIN, "a-token", "budget") == [True, True, True, True]
    # The gateway is asked first, so that it runs when the containers are counted.
    assert asked == [("GET", GATEWAY, None, []), ("POST", GATEWAY + "/api/session", ORIGIN, ["bot", "key"])]
    # A worker that still runs beside the gateway, another reason, a deployment with SAPLEX_SESSION_S=90, whose
    # sessions the notice of the page would still call 1 分, and a container that the request started.
    limits["session_s"] = 90.0
    assert smoke_deploy.refused(GATEWAY, ORIGIN, "a-token", "quota") == [False, False, False, False]
    served = "{'session_s': 90.0, 'silence_s': 20.0, 'visitor_sessions': 2, 'head_s': 34.5, 'head_wait_s': 60}"
    assert lines(capsys)[-4:] == [
        "FAIL  2 container(s) of saplex-demo run before the request (1: the gateway alone)",
        f"FAIL  POST /api/session is answered with 403 {{'reason': 'budget', 'limits': {served}}}",
        f"FAIL  the limits in force are {served} (the page's, `limits` of app.js: "
        "{'session_s': 60.0, 'silence_s': 20.0, 'visitor_sessions': 2.0, 'head_s': 34.5, 'head_wait_s': 60.0})",
        "FAIL  1 container(s) of saplex-demo started in the 20 s after the refusal",
    ]
    # An answer without limits (a gateway older than the page) fails the check too.
    monkeypatch.setattr(smoke_deploy, "ask", lambda *args: (403, {"reason": "budget"}))
    monkeypatch.setattr(smoke_deploy, "containers", lambda: {"ta-1"})
    assert smoke_deploy.refused(GATEWAY, ORIGIN, "a-token", "budget") == [True, True, False, True]


def test_main_passes_the_arguments_on_and_its_status_says_whether_every_check_passed(monkeypatch):
    called = []
    monkeypatch.setattr(smoke_deploy, "worker", lambda *args: called.append(args) or [True, True])
    monkeypatch.setattr(smoke_deploy, "visit", lambda *args, dropouts: called.append(args) or [True, False])
    monkeypatch.setattr(smoke_deploy, "refused", lambda *args: called.append(args) or [True])
    assert smoke_deploy.main(["worker", WORKER + "/"]) == 0
    assert smoke_deploy.main(["visit", GATEWAY + "/", "--origin", ORIGIN]) == 1
    assert smoke_deploy.main(["visit", GATEWAY, "--origin", ORIGIN, "--bot", "a-token", "--seconds", "30"]) == 1
    assert called == [
        (WORKER,),
        (GATEWAY, ORIGIN, "XXXX.DUMMY.TOKEN.XXXX", 50),
        (GATEWAY, ORIGIN, "a-token", 30.0),
    ]
    monkeypatch.setattr(smoke_deploy, "visit", lambda *args, dropouts: called.append((*args, dropouts)) or [True])
    several = ["visit", GATEWAY, "--origin", ORIGIN, "--seconds", "40", "--count", "3", "--dropouts", "0.02"]
    assert smoke_deploy.main(several) == 0 and called[3:] == 3 * [
        (GATEWAY, ORIGIN, "XXXX.DUMMY.TOKEN.XXXX", 40.0, 0.02)
    ]
    assert smoke_deploy.main(["refused", GATEWAY, "--origin", ORIGIN, "--reason", "budget"]) == 0
    assert called[-1] == (GATEWAY, ORIGIN, "XXXX.DUMMY.TOKEN.XXXX", "budget")


def test_visit_stops_when_a_poll_is_not_answered_with_a_session(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    answer = deployed.ask
    monkeypatch.setattr(
        smoke_deploy, "ask", lambda method, *args: (500, None) if method == "GET" else answer(method, *args)
    )
    with pytest.raises(SystemExit, match="FAIL  a poll of the session is answered with 500"):
        smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2)
    assert deployed.dialled == []
    assert deployed.cancelled == ["/api/session/" + deployed.lease.id]  # its lease does not hold the slot


def test_visit_closes_its_socket_and_cancels_its_session_when_the_conversation_fails(monkeypatch, clock, tmp_path):
    deployed = Gateway(monkeypatch, clock, tmp_path)
    closed = []
    monkeypatch.setattr(deployed.socket, "recv", lambda timeout=None: 1 / 0)
    monkeypatch.setattr(deployed.socket, "close", lambda: closed.append(True))
    with pytest.raises(ZeroDivisionError):
        smoke_deploy.visit(GATEWAY, ORIGIN, "a-bot-token", 2)
    assert closed == [True] and deployed.cancelled == ["/api/session/" + deployed.lease.id]
