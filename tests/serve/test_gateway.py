"""Tests of the gateway: admission, the front of the relay and the way to the worker as a deployment composes them
(docs/spec/07-serving.md, section "Deployment").

No socket and no network. The ledger is a SQLite file, the worker is the app of a worker around the fake engine
behind a `Link`, and the two addresses that the gateway calls over HTTP (the worker and the bot check) are answered by
`Net`. Admission reads the real clock here; a visit takes milliseconds of it. The relay and the worker run on the
fake clock.
"""

import asyncio
import hmac
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs

import numpy as np
import pytest
from test_relay import ORIGIN, PACKET, Browser, Desk, Headed, Scripted, Spy, fake_clock, kinds, mic, now, told
from test_worker import Talker, Worker

from saplex import locks
from saplex.serve import gateway
from saplex.serve.admission import SESSION_S, TICKET_S
from saplex.serve.engines.base import StepOut
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.ledger import Ledger, Limits
from saplex.serve.protocol import MIC, pack_audio, pack_control
from saplex.serve.relay import SILENCE_S, relay_app
from saplex.serve.worker import BUILDING

ROOT = Path(__file__).resolve().parents[2]
SPEC_07 = ROOT / "docs" / "spec" / "07-serving.md"
WORKER = "https://worker.example"
TOKEN = {"Modal-key": "wk-made-up", "Modal-secret": "ws-made-up"}  # as urllib writes the names of the two headers
ENV = {
    "SAPLEX_OPEN": "1",
    "SAPLEX_HOURS": "",
    "SAPLEX_ORIGINS": ORIGIN,
    "SAPLEX_CLIENT_HEADER": "X-Forwarded-For",
    "SAPLEX_DAY_CENTS": "",
    "SAPLEX_MONTH_CENTS": "",
    "SAPLEX_VISITOR_SESSIONS": "",
    "SAPLEX_RECORD": "0",
    "SAPLEX_HEAD": "",
    "SAPLEX_SESSION_S": "",
    "SAPLEX_SILENCE_S": "",
    "SAPLEX_TICKET_KEY": "a made-up key for the tickets",
    "SAPLEX_VISITOR_SALT": "a made-up salt",
    "SAPLEX_LEDGER_DSN": "not read by the gateway",
    "SAPLEX_WORKER_KEY": "wk-made-up",
    "SAPLEX_WORKER_SECRET": "ws-made-up",
    "SAPLEX_TURNSTILE_SECRET": "a made-up secret of the bot check",
}
PRICE = Fraction(1, 6000)  # USD per second: a cent a minute
COLD_S = 180.0
RESERVED = 9  # a cent for each of the 340 s of a lease and the 200 s after it, a minute begun counts
DAY = 60  # cents: an hour of the worker


class Net:
    """Answers the HTTP requests of the gateway: those to the worker with `worker` (a status) and, for 200, the
    body `body`; those to the bot check with a yes for the token "human"."""

    def __init__(self):
        self.worker, self.body, self.verdict, self.requests = 503, b"", None, []

    def urlopen(self, request, timeout):
        self.requests.append((request.full_url, dict(request.header_items()), request.data, timeout))
        if request.full_url == WORKER:
            if isinstance(self.worker, Exception):
                raise self.worker
            if self.worker != 200:
                raise HTTPError(WORKER, self.worker, "refused", {}, None)
            return io.BytesIO(self.body)
        assert request.full_url == "https://challenges.cloudflare.com/turnstile/v0/siteverify"
        if isinstance(self.verdict, Exception):
            raise self.verdict
        human = parse_qs(request.data.decode())["response"] == ["human"]
        return io.BytesIO(self.verdict if self.verdict is not None else json.dumps({"success": human}).encode())

    def to(self, url):
        return [request for request in self.requests if request[0] == url]


class Stack:
    """A gateway on a ledger file, with its worker and its net in the hands of the test."""

    def __init__(self, monkeypatch, store, engine=None, env=ENV, price=PRICE):
        self.net, self.worker, self.dialled = Net(), Worker(engine or FakeEngine(), "<{}>".format), []
        self.witness = sqlite3.connect(store)  # a second connection: it sees what is committed and nothing else
        monkeypatch.setattr(gateway, "urlopen", self.net.urlopen)
        monkeypatch.setattr(gateway, "dial", self.dial)
        db = sqlite3.connect(store, check_same_thread=False)  # the gateway calls the ledger from its threads
        self.app = gateway.build(env, db, WORKER, price, COLD_S)

    async def dial(self, url, headers):
        self.dialled.append((url, headers))
        return self.worker.connect()

    async def request(self, method, path, body=None, *, origin=ORIGIN, address="203.0.113.7", headers=None):
        """Send one HTTP request as the proxy of the provider passes it on, and return the status and the answer.
        The limits that the answer to a POST names for the page are kept in `limits`."""
        sent = []

        async def receive():
            return {"type": "http.request", "body": json.dumps(body).encode() if body is not None else b""}

        async def send(event):
            sent.append(event)

        if headers is None:
            headers = [(b"x-forwarded-for", address.encode())]
        headers = headers + ([(b"origin", origin.encode())] if origin is not None else [])
        path, _, query = path.partition("?")  # as a server passes them on
        scope = {"type": "http", "method": method, "path": path, "query_string": query.encode(), "headers": headers}
        scope["client"] = ("10.0.0.1", 4000)
        await self.app(scope, receive, send)
        answer = json.loads(sent[1]["body"])
        self.limits = answer.pop("limits", None)
        return sent[0]["status"], answer

    def call(self, *args, **kwargs):
        return asyncio.run(self.request(*args, **kwargs))

    def post(self, key="key-1", bot="human", **how):
        return self.request("POST", "/api/session", {"key": key, "bot": bot}, **how)

    def leases(self):
        return self.witness.execute("SELECT state, visitor_hash, reserved_cents, billed_cents FROM lease").fetchall()

    def books(self):
        return {key: (reserved, billed) for key, reserved, billed in self.witness.execute("SELECT * FROM period")}


@pytest.fixture
def stack(monkeypatch, store):
    return Stack(monkeypatch, store)


def visitor_hash(address):
    return hmac.new(b"a made-up salt", address.encode(), "sha256").hexdigest()


def test_spec_07_names_the_settings_and_the_secrets_that_the_gateway_reads():
    section = SPEC_07.read_text(encoding="utf-8").split("## Deployment\n")[1].split("\n## ")[0]
    named = [line.split("`")[1] for line in section.splitlines() if line.startswith("| `SAPLEX_")]
    deployment = [
        "SAPLEX_APP",
        "SAPLEX_ENGINE",
        "SAPLEX_GATEWAY_REGION",
        "SAPLEX_WORKER_REGION",
        "SAPLEX_SNAPSHOT",
    ]  # read by `cloud_app` alone
    assert named == [*deployment, *gateway.SETTINGS, *gateway.SECRETS]
    assert set(ENV) == {*gateway.SETTINGS, *gateway.SECRETS}


def test_a_session_has_60_s_and_20_s_of_silence_unless_the_deployment_names_other_limits():
    """Each process reads the two limits where it imports the package: a new one is asked for each pair."""
    code = "from saplex.serve import admission as a, gateway as g, relay as r, worker as w\n"
    code += "print(a.SESSION_S, r.SILENCE_S, w.WATCHDOG_S, g.FRONT_IDLE_S, g.FRONT_GRACE_S)"

    def limits(session, silence):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        env |= {"SAPLEX_SESSION_S": session, "SAPLEX_SILENCE_S": silence}
        printed = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        return [float(number) for number in printed.stdout.split()]

    # The cap, the silence, the age at which the worker ends a connection, and how long the gateway stays.
    assert limits("", "") == [60, 20, 70, 220, 90]  # the release (decision 0120), with a ticket of 100 s (M7-C7)
    assert limits("180", "45") == [180, 45, 190, 340, 210]  # `scripts/check_live.py`: the sessions of M6-08
    row = f"| 4 | Session | {SESSION_S:.0f} s cap, a hard stop (`SAPLEX_SESSION_S`), {SILENCE_S:.0f} s without speech"
    assert row in SPEC_07.read_text(encoding="utf-8")  # the page states what this row says (tests/web)


def test_conversations_are_kept_only_on_request_and_never_in_an_open_deployment():
    assert not gateway.recording({}) and not gateway.recording({"SAPLEX_RECORD": "0", "SAPLEX_OPEN": "1"})
    assert gateway.recording({"SAPLEX_RECORD": "1"}) and gateway.recording({"SAPLEX_RECORD": "1", "SAPLEX_OPEN": "0"})
    with pytest.raises(ValueError, match="SAPLEX_RECORD=1 with SAPLEX_OPEN=1"):
        gateway.recording({"SAPLEX_RECORD": "1", "SAPLEX_OPEN": "1"})


@fake_clock
async def test_a_visit_goes_from_the_page_through_the_gateway_to_the_worker_and_into_the_books(stack):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # The worker has no container: the visitor holds the slot, and `warm` has asked the worker to start, with the
    # proxy token and a wait of 2 s. The address of the visitor is the last one that the proxy names.
    status, session = await stack.post(address="198.51.100.9, 203.0.113.7")
    assert (status, session) == (202, {"id": session["id"], "state": "starting", "estimate": 101})  # no head
    assert stack.net.to(WORKER) == [(WORKER, TOKEN, None, 2.0)]
    assert stack.leases() == [("reserved", visitor_hash("203.0.113.7"), RESERVED, None)]
    assert stack.dialled == []  # no connection to the worker before a ticket is redeemed

    stack.net.worker = 200
    status, session = await stack.request("GET", "/api/session/" + session["id"])
    assert (status, session["state"]) == (200, "ready")

    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(False, True, True, False))
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR....Cc"
    assert told(events) == [
        {"type": "ready", "engine": "fake", "revision": "r1", "frame_samples": 1920, "deadline": 60.0},
        {"type": "closed", "reason": "end"},
    ]
    answered = [bool(np.frombuffer(event["bytes"], "<i2", offset=16).any()) for event in events[2:6]]
    assert answered == [False, True, True, False]  # the tone of the fake engine, through the worker and back

    # One connection to the worker, with the proxy token, and it is over: nothing keeps the worker awake.
    assert stack.dialled == [("wss://worker.example", {"Modal-Key": "wk-made-up", "Modal-Secret": "ws-made-up"})]
    # While it was open the gateway asked the worker once more by HTTP, as `warm` does: the provider counts that.
    assert stack.net.to(WORKER) == 3 * [(WORKER, TOKEN, None, 2.0)]
    assert [(link.closed, link.app.done()) for link in stack.worker.links] == [(True, True)]
    # The lease held the slot for milliseconds: it is billed the 200 s that follow a session, 4 minutes begun.
    assert await stack.request("GET", "/api/session/" + session["id"]) == (200, {"id": session["id"], "state": "ended"})
    assert stack.leases() == [("settled", visitor_hash("203.0.113.7"), RESERVED, 4)]
    assert stack.books() == {day: (0, 4), day[:7]: (0, 4)}


@pytest.mark.parametrize(("answer", "named"), [(503, "503"), (TimeoutError("timed out"), "TimeoutError")])
@fake_clock
async def test_a_ping_that_fails_is_named_in_the_log_and_the_session_goes_on(stack, caplog, answer, named):
    _, session = await stack.post()
    stack.net.worker = 200
    _, session = await stack.request("GET", "/api/session/" + session["id"])
    stack.net.worker = answer  # from the first ping on
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(True, True))
    browser.text(pack_control("end"))

    assert told(await browser.closed())[-1] == {"type": "closed", "reason": "end"}
    assert [record.getMessage() for record in caplog.records] == [f"a ping of the worker failed: {named}"]


@fake_clock
async def test_a_ticket_opens_the_worker_once_and_a_second_use_opens_nothing(stack):
    stack.net.worker = 200
    _, session = await stack.post()
    for expected in ("end", "ticket"):
        browser = Browser(stack.app)
        browser.hello(session["ticket"])
        browser.text(pack_control("end"))
        assert told(await browser.closed())[-1] == {"type": "closed", "reason": expected}
    assert len(stack.dialled) == 1


@fake_clock
async def test_an_engine_that_fails_in_the_worker_closes_the_session_and_the_lease_is_settled(monkeypatch, store):
    script = [StepOut(np.zeros(3200, np.float32), 5, "content"), RuntimeError("the GPU is gone")]
    stack = Stack(monkeypatch, store, engine=Scripted(script))
    stack.net.worker = 200
    _, session = await stack.post()
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(True, True, True, True, frame=1920))  # 7680 samples: two frames of 3200 and a rest
    events = await browser.closed()

    assert kinds(events) == "aR.TCc" and told(events)[-1] == {"type": "closed", "reason": "engine"}
    assert told(events)[1] == {"type": "token", "frame": 0, "id": 5, "kind": "content", "text": "<5>"}
    assert [lease[0] for lease in stack.leases()] == ["settled"] and stack.worker.links[0].closed


@fake_clock
async def test_a_worker_that_is_not_reached_closes_the_session_with_engine(monkeypatch, stack, caplog):
    stack.net.worker = 200
    _, session = await stack.post()

    async def refused(url, headers):
        raise OSError(f"HTTP 401 for {headers}")

    monkeypatch.setattr(gateway, "dial", refused)
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    events = await browser.closed()
    assert told(events) == [{"type": "closed", "reason": "engine"}]
    assert [lease[0] for lease in stack.leases()] == ["settled"]
    assert [record.getMessage() for record in caplog.records] == ["the worker is not reached: OSError"]


@fake_clock
async def test_a_bot_check_that_waits_does_not_hold_up_a_running_conversation(monkeypatch, stack):
    stack.net.worker = 200
    _, session = await stack.post()
    over, waited, answer = threading.Event(), [], stack.net.urlopen

    def slow(request, timeout):  # the bot check of another visitor is answered when the conversation is over
        if request.full_url == gateway.SITEVERIFY:
            waited.append(over.wait(5))
        return answer(request, timeout)

    monkeypatch.setattr(gateway, "urlopen", slow)
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await asyncio.sleep(0.01)
    assert kinds(browser.events) == "aR"
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))  # the loop goes on while a thread works
    other = asyncio.ensure_future(stack.post("key-2", "robot", address="198.51.100.2"))
    await browser.speak(mic(True, True))
    assert kinds(browser.events) == "aR.." and not other.done()  # both frames are answered while the other waits

    over.set()
    browser.text(pack_control("end"))
    while not (other.done() and browser.app.done()):
        await asyncio.sleep(0.001)
    assert waited == [True] and other.result() == (403, {"reason": "bot"})
    assert told(browser.events)[-1] == {"type": "closed", "reason": "end"}
    assert [lease[0] for lease in stack.leases()] == ["settled"]


def test_a_websocket_anywhere_but_at_ws_is_refused_and_any_http_request_goes_to_admission(stack):
    async def elsewhere():
        inbox, events = asyncio.Queue(), []
        inbox.put_nowait({"type": "websocket.connect"})

        async def send(event):
            events.append(event)

        scope = {"type": "websocket", "path": "/api/session", "headers": [(b"origin", ORIGIN.encode())]}
        await stack.app(scope, inbox.get, send)
        return events

    assert asyncio.run(elsewhere()) == [{"type": "websocket.close"}]
    assert stack.call("GET", "/") == (404, {"reason": "unknown"})
    assert stack.call("GET", "/ws") == (404, {"reason": "unknown"})
    assert stack.call("GET", "/api/session/nobody", origin="https://elsewhere.example") == (403, {"reason": "origin"})
    assert stack.leases() == []


@pytest.mark.parametrize(("method", "path"), [("GET", "/"), ("POST", "/api/session")])
def test_a_request_without_the_header_of_the_proxy_is_answered_with_200_and_reaches_nothing(stack, method, path):
    # The probe of the provider comes every 10 s with these three headers and no address of a visitor.
    headers = [(b"accept", b"*/*"), (b"accept-encoding", b"gzip"), (b"host", b"gateway.example")]
    sent = []

    async def receive():
        return {"type": "http.request", "body": b'{"key": "key-1", "bot": "human"}'}

    async def send(event):
        sent.append(event)

    scope = {"type": "http", "method": method, "path": path, "headers": headers, "client": ("10.0.0.1", 4000)}
    asyncio.run(stack.app(scope, receive, send))
    assert sent == [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b""},
    ]
    assert stack.leases() == [] and stack.net.requests == []  # no lease, no bot check, no call of the worker


def test_two_visitors_behind_the_same_proxy_have_a_quota_each(stack):
    async def visits():
        answers = []
        for key, address in enumerate(3 * ["198.51.100.1"] + ["198.51.100.2"]):
            status, session = await stack.post(f"key-{key}", address=address)
            answers.append((status, session.get("reason")))
            if status == 202:
                await stack.request("DELETE", "/api/session/" + session["id"])
        return answers

    assert asyncio.run(visits()) == [(202, None), (202, None), (403, "quota"), (202, None)]


@pytest.mark.parametrize(
    ("limits", "answers"),
    [
        ({}, [(202, None), (202, None), (403, "quota")]),  # the limits of spec 07
        ({"SAPLEX_VISITOR_SESSIONS": "3"}, [(202, None), (202, None), (202, None)]),
        ({"SAPLEX_DAY_CENTS": "1"}, 3 * [(403, "budget")]),  # a cap below what one lease reserves: nobody gets in
        ({"SAPLEX_MONTH_CENTS": "1"}, 3 * [(403, "budget")]),
    ],
)
def test_a_deployment_that_tests_the_caps_names_its_own_limits(monkeypatch, store, limits, answers):
    stack = Stack(monkeypatch, store, env={**ENV, **limits})

    async def visits():
        found = []
        for key in range(3):
            status, session = await stack.post(f"key-{key}", address="198.51.100.1")
            found.append((status, session.get("reason")))
            # The page is told the sessions of a visitor a day that are in force, for its text of `quota`.
            assert stack.limits["visitor_sessions"] == int(limits.get("SAPLEX_VISITOR_SESSIONS", 2))
            if status == 202:
                await stack.request("DELETE", "/api/session/" + session["id"])
        return found

    assert asyncio.run(visits()) == answers
    if answers[0][0] == 403:  # the bot check was asked, the worker never: a refused visitor starts no GPU
        assert stack.net.to(WORKER) == [] and len(stack.net.requests) == 3


@pytest.mark.parametrize(
    ("origins", "allowed", "refused"),
    [
        (
            "https://a.example,https://b.example",
            ["https://a.example", "https://b.example"],
            ["https://c.example", None],
        ),
        ("", [], [ORIGIN, None, ""]),  # nothing is set: nobody is let in, and no header is not an origin
    ],
)
def test_the_origins_of_the_setting_and_no_other_may_call(monkeypatch, store, origins, allowed, refused):
    stack = Stack(monkeypatch, store, env={**ENV, "SAPLEX_ORIGINS": origins})
    for origin in allowed:
        assert stack.call("GET", "/api/session/nobody", origin=origin) == (404, {"reason": "unknown"})
    for origin in refused:
        assert stack.call("GET", "/api/session/nobody", origin=origin) == (403, {"reason": "origin"})


@pytest.mark.parametrize("name", gateway.SECRETS)
def test_a_gateway_with_an_empty_secret_does_not_start(monkeypatch, store, name):
    with pytest.raises(ValueError, match=f"the secret {name} is empty"):
        Stack(monkeypatch, store, env={**ENV, name: ""})


@pytest.mark.parametrize("value", ["ws-made-up\n", "ws-made-up\r\n", " ws-made-up", "ws made-up", ""])
def test_a_proxy_token_that_is_not_one_word_is_refused_without_its_value(monkeypatch, store, value):
    for name in ("SAPLEX_WORKER_KEY", "SAPLEX_WORKER_SECRET"):
        with pytest.raises(ValueError) as error:
            gateway.proxy_token({**ENV, name: value})
        assert str(error.value) == "SAPLEX_WORKER_KEY or SAPLEX_WORKER_SECRET is empty or has white space in it"
    with pytest.raises(ValueError, match="has white space in it"):
        Stack(monkeypatch, store, env={**ENV, "SAPLEX_WORKER_SECRET": "ws-made-up\n"})
    assert gateway.proxy_token(ENV) == {"Modal-Key": "wk-made-up", "Modal-Secret": "ws-made-up"}


def test_a_deployment_that_sets_nothing_is_closed(monkeypatch, store):
    secrets = {name: ENV[name] for name in gateway.SECRETS}
    stack = Stack(monkeypatch, store, env={**gateway.SETTINGS, **secrets, "SAPLEX_ORIGINS": ORIGIN})
    assert asyncio.run(stack.post()) == (403, {"reason": "closed"})
    assert stack.net.requests == [] and stack.leases() == []


def test_the_opening_hours_of_the_setting_close_admission(monkeypatch, store):
    clock = datetime.now(gateway.JST)

    def hours(first, last):  # from `first` hours from now until `last` hours from now
        return "-".join(f"{clock + timedelta(hours=offset):%H:%M}" for offset in (first, last))

    closed = Stack(monkeypatch, store, env={**ENV, "SAPLEX_HOURS": hours(2, 3)})
    assert asyncio.run(closed.post()) == (403, {"reason": "closed"})
    assert closed.leases() == []
    opened = Stack(monkeypatch, store, env={**ENV, "SAPLEX_HOURS": hours(-1, 1)})
    assert asyncio.run(opened.post())[0] == 202


def at(hour, minute=0):
    """A time of day in Japan, as the aware UTC time that admission passes in."""
    return datetime(2026, 12, 3, hour, minute, tzinfo=gateway.JST).astimezone(timezone.utc)


@pytest.mark.parametrize(
    ("switch", "hours", "open_at", "closed_at"),
    [
        ("1", "", [at(0), at(12), at(23, 59)], []),
        ("0", "", [], [at(0), at(12)]),
        ("", "", [], [at(12)]),
        ("true", "", [], [at(12)]),  # only "1" opens
        ("1", "19:00-23:00", [at(19), at(21), at(22, 59)], [at(18, 59), at(23), at(3), at(12)]),
        ("0", "19:00-23:00", [], [at(21)]),
        ("1", "22:00-01:30", [at(22), at(23, 59), at(0), at(1, 29)], [at(21, 59), at(1, 30), at(12)]),
    ],
)
def test_admission_is_open_while_the_switch_is_on_and_the_time_in_japan_is_within_the_hours(
    switch, hours, open_at, closed_at
):
    is_open = gateway.opening(switch, hours)
    assert [is_open(moment) for moment in open_at] == [True] * len(open_at)
    assert [is_open(moment) for moment in closed_at] == [False] * len(closed_at)
    assert at(21) == datetime(2026, 12, 3, 12, tzinfo=timezone.utc)  # Japan is nine hours ahead of UTC


def test_the_bot_check_sends_the_token_and_nothing_of_the_visitor_and_takes_only_a_yes_for_a_yes(stack):
    async def answers():
        return [(await stack.post(f"key-{n}", bot))[0] for n, bot in enumerate(["human", "robot"])]

    assert asyncio.run(answers()) == [202, 403]
    url, headers, data, timeout = stack.net.to(gateway.SITEVERIFY)[0]
    assert parse_qs(data.decode()) == {"secret": ["a made-up secret of the bot check"], "response": ["human"]}
    assert timeout == 3.0

    check = gateway.turnstile("secret")
    for verdict in (
        b'{"success": "true"}',
        b'{"success": 1}',
        b"{}",
        b"not json",
        b"\xff",
        OSError("no route"),
        TimeoutError(),
    ):
        stack.net.verdict = verdict
        assert check("human") is False
    stack.net.verdict = b'{"success": true, "hostname": "demo.example"}'
    assert check("anything") is True


@pytest.mark.parametrize(
    ("worker", "ready", "logged"),
    [
        (200, True, []),
        (503, False, []),  # the proxy while no container is ready: the request has asked for one
        (401, False, ["the worker answered 401"]),  # a wrong proxy token: said once per try, without the token
        (429, False, ["the worker answered 429"]),
        (TimeoutError("timed out"), False, []),
        (OSError("no route to host"), False, []),
    ],
)
def test_warm_reads_200_as_ready_and_anything_else_as_not_ready(stack, caplog, worker, ready, logged):
    stack.net.worker = worker
    status, session = asyncio.run(stack.post())
    assert (status, session["state"]) == (202, "ready" if ready else "starting")
    assert [record.getMessage() for record in caplog.records] == logged
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert "made-up" not in caplog.text


def test_while_the_worker_says_that_it_builds_its_head_the_answers_of_admission_say_so(stack):
    stack.net.worker, stack.net.body = 200, BUILDING
    status, first = asyncio.run(stack.post())
    assert (status, first["state"], first["building"]) == (202, "ready", True)
    stack.net.worker = 503  # an answer of the proxy says nothing of the head: what the worker said last holds
    status, second = asyncio.run(stack.post("key-2", address="198.51.100.2"))
    queued = {"id": second["id"], "state": "queued", "position": 1, "estimate": 60}
    assert (status, second) == (202, {**queued, "building": True})
    stack.net.worker, stack.net.body = 200, b""  # built
    status, first = asyncio.run(stack.request("GET", "/api/session/" + first["id"]))
    assert (status, first["state"], "building" in first) == (200, "ready", False)
    assert asyncio.run(stack.request("GET", "/api/session/" + second["id"])) == (200, queued)


def test_a_worker_with_a_head_pack_that_does_not_answer_has_not_built_its_head(monkeypatch, store):
    """A cold start, of a fresh gateway or after the head was built and the worker stopped, ends with the head still
    to build: admission says `building` for the whole wait, not first in the `ready` that ends it."""
    stack = Stack(monkeypatch, store, env=ENV | {"SAPLEX_HEAD": "/runs/M7-D3/made-up/model.pt"})
    status, session = asyncio.run(stack.post())  # the worker has no container: the proxy answers 503
    starting = {"id": session["id"], "state": "starting", "building": True}
    assert (status, session) == (202, {**starting, "estimate": 128})  # the start of a worker with a head
    path = "/api/session/" + session["id"]
    stack.net.worker = TimeoutError("timed out")
    status, session = stack.call("GET", path)
    assert (status, session) == (200, {**starting, "estimate": session["estimate"]}) and session["estimate"] > 120
    stack.net.worker, stack.net.body = 200, BUILDING  # it listens, and builds its head behind its start
    status, session = stack.call("GET", path)
    assert (status, session["state"], session["building"]) == (200, "ready", True)
    stack.net.body = b""  # built
    status, session = stack.call("GET", path)
    assert (status, session["state"], "building" in session) == (200, "ready", False)
    stack.net.worker = 503  # it has stopped: the next start builds the head again
    status, session = stack.call("GET", path)
    assert (status, session["state"], session["building"]) == (200, "starting", True)


@pytest.mark.parametrize(
    ("engine", "snapshot", "head", "estimate"),
    [("paper_ja", "1", "", 49), ("paper_ja", "1", "/runs/M7-D3/made-up/model.pt", 49), ("paper_ja", "0", "", 101)]
    + [("paper_ja", "0", "/runs/M7-D3/made-up/model.pt", 128), ("llm_jp_moshi", "1", "", 101)],
)
def test_the_page_expects_a_restore_from_the_memory_snapshot_where_the_worker_has_one(
    monkeypatch, store, engine, snapshot, head, estimate
):
    """`estimate` of `starting`: a restore with the head built (`RESTORE_S`), or else a whole start (`START_S`)."""
    env = ENV | {"SAPLEX_ENGINE": engine, "SAPLEX_SNAPSHOT": snapshot, "SAPLEX_HEAD": head}
    status, session = asyncio.run(Stack(monkeypatch, store, env=env).post())
    assert (status, session["state"], session["estimate"]) == (202, "starting", estimate)


@fake_clock
async def test_a_visitor_who_waits_for_the_head_and_goes_is_released_by_the_sweep_of_the_countdowns(monkeypatch, store):
    """Spec 07, "While the head is built": `?wait` reaches admission through the gateway, and the sweep of every second
    releases the slot at the end of the countdown, whether or not the page still asks."""
    wall = [datetime(2026, 12, 10, 12, tzinfo=timezone.utc)]

    class Wall(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]

    monkeypatch.setattr(gateway, "datetime", Wall)
    stack = Stack(monkeypatch, store, env=ENV | {"SAPLEX_HEAD": "/runs/M7-D3/made-up/model.pt"})
    stack.net.worker, stack.net.body = 200, BUILDING  # ready, the head not built
    status, session = await stack.post()
    assert (status, session["state"], session["phase"], session["left"]) == (202, "ready", "choose", 20)
    status, session = await stack.request("GET", f"/api/session/{session['id']}?wait")
    assert (status, session["phase"], session["left"], session["estimate"]) == (200, "wait", 60, 35)

    inbox = asyncio.Queue()
    inbox.put_nowait({"type": "lifespan.startup"})
    server = asyncio.ensure_future(stack.app({"type": "lifespan"}, inbox.get, lambda event: asyncio.sleep(0)))
    wall[0] += timedelta(seconds=77)
    await asyncio.sleep(1.5)
    assert stack.leases()[0][0] == "reserved"  # 60 s to wait, 15 s to start without the head, and 3 s of grace
    wall[0] += timedelta(seconds=1)
    await asyncio.sleep(1)
    # Billed the 78 s held with the 200 s that follow, a cent a minute begun; no session of its visitor.
    assert stack.leases() == [("settled", visitor_hash("203.0.113.7"), RESERVED, 5)]
    assert stack.witness.execute("SELECT epoch FROM lease").fetchall() == [(-1,)]  # a wait
    inbox.put_nowait({"type": "lifespan.shutdown"})
    await server


def test_a_lease_reserves_the_worst_case_and_a_day_has_an_hour_of_the_worker(stack):
    async def arrive():
        return [await stack.post(f"key-{n}", address=f"198.51.100.{n}") for n in range(8)]

    # One holds the slot and five wait: seven reservations of 9 cents are 63, above the 60 of the day.
    answers = asyncio.run(arrive())
    assert [status for status, _ in answers] == 6 * [202] + 2 * [403] and answers[-1][1] == {"reason": "budget"}
    assert [lease[2] for lease in stack.leases()] == 6 * [RESERVED]
    assert stack.books()[datetime.now(timezone.utc).strftime("%Y-%m-%d")] == (6 * RESERVED, 0)
    assert DAY < 7 * RESERVED and RESERVED == -(-(COLD_S + TICKET_S + 60 + 180 + 20) // 60)


def test_the_end_of_a_container_is_20_s_of_the_cost(monkeypatch, store):
    # 0.1 cent a second: a lease of 340 s, 180 s of idle time and 20 s for the end are 54 cents; 10 s would give 53.
    stack = Stack(monkeypatch, store, price=PRICE * 6)
    assert asyncio.run(stack.post())[0] == 202
    assert [lease[2] for lease in stack.leases()] == [54]


def test_a_ticket_is_signed_with_the_ticket_key(stack):
    stack.net.worker = 200
    _, session = asyncio.run(stack.post())
    body, _, mac = session["ticket"].rpartition(".")
    assert mac == hmac.new(ENV["SAPLEX_TICKET_KEY"].encode(), body.encode(), "sha256").hexdigest()


def test_dial_connects_with_the_headers_and_bounded_waits(monkeypatch):
    asked = []

    async def connect(url, **how):
        asked.append((url, how))
        return "the connection"

    monkeypatch.setitem(sys.modules, "websockets", types.ModuleType("websockets"))
    monkeypatch.setitem(sys.modules, "websockets.asyncio", types.ModuleType("websockets.asyncio"))
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", types.SimpleNamespace(connect=connect))
    assert asyncio.run(gateway.dial("wss://worker.example", {"Modal-Key": "wk"})) == "the connection"
    how = {"additional_headers": {"Modal-Key": "wk"}, "compression": None, "open_timeout": 5.0, "close_timeout": 1.0}
    assert asked == [("wss://worker.example", how)]  # 5 s for the handshake and 1 s for the close (spec 07)


@pytest.fixture
def limits(monkeypatch):
    """The limits that a gateway gives to its ledger."""
    seen = []

    class Seen(Ledger):
        def __init__(self, db, limits):
            seen.append(limits)
            super().__init__(db, limits)

    monkeypatch.setattr(gateway, "Ledger", Seen)
    return seen


def test_the_baseline_on_its_host_reserves_20_cents_of_the_131_of_a_day(monkeypatch, store, limits):
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    price = locks.usd_per_second(prices, "A10", 4, 16)  # 1.31 USD an hour (spec 07, "Cost model")
    stack = Stack(monkeypatch, store, price=price)
    assert asyncio.run(stack.post())[0] == 202
    assert [lease[2] for lease in stack.leases()] == [20]  # 540 s: the lease, the idle time and the end

    assert limits == [Limits(day_cents=131, lease_seconds=340.0, month_cents=10_000, visitor_sessions=2, queue=5)]


def test_an_amount_that_is_a_whole_number_of_cents_is_not_rounded_up(monkeypatch, store, limits):
    stack = Stack(monkeypatch, store, price=Fraction(7, 2000))  # 12.60 USD an hour: 0.35 cents a second
    assert asyncio.run(stack.post())[0] == 202
    assert [lease[2] for lease in stack.leases()] == [189]  # 540 s; as floats the product is a little above 189
    assert limits[0].day_cents == 1260


class Sweeper:
    """The gateway of a ledger whose `reap` and of an admission whose `expire` are counted, as a server runs them:
    startup, then shutdown on demand."""

    def __init__(self, fails=()):
        self.reaped, self.expired, self.fails, self.inbox, self.sent = [], [], list(fails), asyncio.Queue(), []
        self.clock = asyncio.get_running_loop().clock  # `reap` runs in a thread, which has no loop
        self.inbox.put_nowait({"type": "lifespan.startup"})
        sweeps = {gateway.SWEEP_S: self.reap, gateway.EXPIRE_S: lambda: self.expired.append(self.clock.now)}
        app = gateway.route(None, None, sweeps, b"x-forwarded-for")
        self.app = asyncio.ensure_future(app({"type": "lifespan"}, self.inbox.get, self.send))

    def reap(self):
        self.reaped.append(self.clock.now)
        if self.fails and self.fails.pop(0):
            raise sqlite3.OperationalError("the store is away")

    async def send(self, event):
        self.sent.append(event["type"])


@fake_clock
async def test_the_ledger_is_swept_once_a_minute_and_the_countdowns_every_second_while_the_server_runs(caplog):
    sweeper = Sweeper(fails=[False, True, False])
    await asyncio.sleep(200)
    assert sweeper.sent == ["lifespan.startup.complete"] and sweeper.reaped == [60.0, 120.0, 180.0]
    assert sweeper.expired == [float(second) for second in range(1, 200)]
    assert [record.getMessage() for record in caplog.records] == ["a sweep failed"]  # and goes on

    sweeper.inbox.put_nowait({"type": "lifespan.shutdown"})
    await sweeper.app
    expired = len(sweeper.expired)
    await asyncio.sleep(200)
    assert sweeper.sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"] and len(sweeper.reaped) == 3
    assert len(sweeper.expired) == expired


@fake_clock
async def test_the_sweep_of_a_gateway_settles_a_lease_whose_visitor_has_left(stack):
    _, session = await stack.post()
    inbox = asyncio.Queue()
    inbox.put_nowait({"type": "lifespan.startup"})

    async def send(event):
        pass

    server = asyncio.ensure_future(stack.app({"type": "lifespan"}, inbox.get, send))
    past = datetime.now(timezone.utc) - timedelta(seconds=COLD_S + 121)
    stack.witness.execute("UPDATE lease SET deadline_at = ?", (past.isoformat(timespec="microseconds"),))
    stack.witness.commit()
    await asyncio.sleep(61)
    assert stack.leases() == [("settled", visitor_hash("203.0.113.7"), RESERVED, RESERVED)]
    inbox.put_nowait({"type": "lifespan.shutdown"})
    await server


@fake_clock
async def test_a_token_of_the_worker_reaches_the_browser_with_its_text(monkeypatch, store):
    stack = Stack(monkeypatch, store, engine=Talker())  # every second step gives a token
    stack.net.worker = 200
    _, session = await stack.post()
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(True, True))
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR..TCc"
    assert told(events)[1] == {"type": "token", "frame": 1, "id": 102, "kind": "content", "text": "<102>"}


class Timed(Browser):
    """A browser that notes when each event of the relay reached it."""

    async def send(self, event):
        await super().send(event)
        self.times = [*getattr(self, "times", []), now()]


class Way:
    """The front of the relay with `gateway.forward` as its conversation, on the desk of the tests of the relay:
    the way to a worker around `engine`, on which a message takes `delay` seconds in either direction."""

    def __init__(self, monkeypatch, engine, delay=0.0, seconds=180.0):
        self.worker, self.desk, self.delay, self.dialled = Worker(engine), Desk(seconds), delay, []
        self.pings, self.threads = [], set()  # when the gateway asked the worker by HTTP, and from which threads
        self.answer = lambda: None  # what it then heard: nothing but the answer
        monkeypatch.setattr(gateway, "dial", self.dial)
        self.app = relay_app(
            gateway.forward("wss://worker.example", {"Modal-Key": "wk-made-up"}, self.ping),
            origins={ORIGIN},
            redeem=self.desk.redeem,
            slot_epoch=lambda: self.desk.epoch,
            ended=self.ended,
        )

    async def dial(self, url, headers):
        self.dialled.append((url, headers))
        self.loop = asyncio.get_running_loop()
        return self.worker.connect(self.delay)

    def ping(self):
        self.pings.append(self.loop.time())
        self.threads.add(threading.get_ident())
        return self.answer()

    def ended(self, *told):
        # With what the ledger hears: whether the connection to the worker was closed by then.
        self.desk.ended.append((*told, [link.closed for link in self.worker.links]))


@fake_clock
async def test_a_slow_way_to_the_worker_delays_a_session_and_does_not_make_its_input_stale(monkeypatch):
    engine = Spy()
    way = Way(monkeypatch, engine, delay=0.15)  # a round trip of 300 ms: more than three frames
    browser = Timed(way.app)
    browser.hello()
    await asyncio.sleep(0.3)  # a browser sends its first packet when it has `ready`
    sent = np.concatenate([mic(*[True] * 25), mic(True)[:PACKET]])  # 2 s and the first packet of another frame
    await browser.speak(sent)
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR" + 25 * "." + "Cc" and told(events)[-1] == {"type": "closed", "reason": "end"}
    assert way.dialled == [("wss://worker.example", {"Modal-Key": "wk-made-up"})]
    # The worker was told the epoch of the lease and the seconds that were left when the gateway reached it.
    assert engine.seeds == [7] and told(events)[0]["deadline"] == 180.0
    # Every frame is read by the engine 150 ms after the browser sent its last packet, and its audio reaches the
    # browser 150 ms after that: the session runs 300 ms behind, frame after frame, and nothing is lost.
    assert engine.times == pytest.approx([0.3 + 0.06 + 0.15 + 0.08 * k for k in range(25)])
    assert browser.times[2:27] == pytest.approx([0.3 + 0.06 + 0.3 + 0.08 * k for k in range(25)])
    assert np.array_equal(np.concatenate(engine.heard), sent[: 25 * 1920] / 32768)
    assert way.desk.ended == [("lease-1", "end", pytest.approx(0.3 + 2.02 + 0.3), [True])]


@pytest.mark.parametrize("head", [True, False])
@fake_clock
async def test_the_visitor_s_choice_of_the_head_goes_with_the_grant_to_the_engine_of_the_worker(monkeypatch, head):
    engine = Headed()
    browser = Browser(Way(monkeypatch, engine).app)
    browser.hello(head=head)
    await browser.speak(mic(True))
    browser.text(pack_control("end"))
    assert told(await browser.closed())[-1] == {"type": "closed", "reason": "end"}
    assert (engine.seeds, engine.chosen) == ([7], [head])


@fake_clock
async def test_the_reason_of_the_worker_is_told_once_and_the_connection_to_it_is_closed_first(monkeypatch):
    way = Way(monkeypatch, Spy())
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(True))
    browser.binary(pack_audio(MIC, 9, 9 * PACKET, mic(True)[:PACKET]))  # a gap: the worker closes with `sequence`
    events = await browser.closed()

    assert kinds(events) == "aR.Cc" and told(events)[-1] == {"type": "closed", "reason": "sequence"}
    assert way.desk.ended == [("lease-1", "sequence", pytest.approx(0.08), [True])]
    await asyncio.sleep(1)
    assert way.worker.links[0].app.done()  # nothing keeps the worker awake


@fake_clock
async def test_a_browser_that_leaves_closes_the_connection_to_the_worker_at_once(monkeypatch):
    way = Way(monkeypatch, Spy(), delay=0.15)
    browser = Browser(way.app)
    browser.hello()
    await asyncio.sleep(0.3)
    await browser.speak(mic(True, True))
    browser.inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
    events = await browser.closed()

    assert kinds(events) == "aR" and now() == pytest.approx(0.46)  # nobody is left to tell, and nothing is waited for
    assert way.desk.ended == [("lease-1", "disconnect", pytest.approx(0.46), [True])]
    await asyncio.sleep(1)
    assert way.worker.links[0].app.done()  # nothing keeps the worker awake


@fake_clock
async def test_a_send_that_fails_because_the_browser_has_gone_ends_the_forwarded_session(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.gateway")
    way = Way(monkeypatch, Spy())
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(True))
    browser.gone = True
    await browser.speak(mic(True, seed=1))
    events = await browser.closed()

    assert kinds(events) == "aR."  # the audio of the second frame is the `send` that fails
    assert way.desk.ended == [("lease-1", "disconnect", pytest.approx(0.14), [True])]
    assert caplog.records[-1].getMessage().startswith("forwarded: disconnect after ")  # as the ledger hears it


@fake_clock
async def test_a_worker_that_goes_without_a_reason_closes_the_session_with_engine(monkeypatch, caplog):
    way = Way(monkeypatch, Spy())

    async def breaks(scope, receive, send):  # a server closes the connection when its app has failed
        await receive()
        await send({"type": "websocket.accept"})
        await receive()
        await send({"type": "websocket.send", "text": pack_control("ready")})
        await asyncio.sleep(0.5)

    way.worker.app = breaks
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(*[True] * 10))  # the packets after 0.5 s find no worker
    events = await browser.closed()

    assert kinds(events) == "aRCc" and told(events)[-1] == {"type": "closed", "reason": "engine"}
    assert way.desk.ended == [("lease-1", "engine", pytest.approx(0.5), [True])]
    assert [record.getMessage() for record in caplog.records] == ["the worker is gone: ConnectionError"]


@fake_clock
async def test_the_gateway_ends_a_forwarded_session_at_the_deadline_of_its_grant(monkeypatch):
    engine = Spy()
    way = Way(monkeypatch, engine, seconds=2.0)
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(*[True] * 30))  # 2.4 s
    events = await browser.closed()

    assert kinds(events) == "aR" + "." * 25 + "Cc" and told(events)[-1] == {"type": "closed", "reason": "deadline"}
    assert told(events)[0]["deadline"] == 2.0
    assert way.desk.ended == [("lease-1", "deadline", pytest.approx(2.0), [True])]
    await asyncio.sleep(1)
    assert way.worker.links[0].app.done() and len(engine.heard) == 25  # the worker heard nothing after the deadline


@fake_clock
async def test_a_close_of_the_way_to_the_worker_that_waits_is_cut_off_and_the_session_is_ended(monkeypatch):
    way = Way(monkeypatch, Spy(), seconds=2.0)
    browser = Browser(way.app)
    browser.hello()
    await asyncio.sleep(0.1)
    way.worker.links[0].stuck = True
    await browser.speak(mic(*[True] * 30))
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "deadline"}
    # The close had HANGUP_S after the deadline; then the connection was cut off and the ledger heard of the end.
    assert way.desk.ended == [("lease-1", "deadline", pytest.approx(2.0 + gateway.HANGUP_S), [True])]
    assert now() == pytest.approx(2.0 + gateway.HANGUP_S)
    await asyncio.sleep(1)
    assert way.worker.links[0].app.done()  # nothing keeps the worker awake


@fake_clock
async def test_a_browser_that_has_stopped_reading_does_not_hold_up_the_way_to_the_worker(monkeypatch):
    engine = Spy()
    way = Way(monkeypatch, engine, seconds=2.0)
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(*[True] * 6))
    browser.reads = False  # from 0.48 on, a `send` of the gateway takes an hour
    await browser.speak(mic(*[True] * 24, seed=1))
    await browser.closed()

    assert len(engine.heard) == 25  # the worker went on hearing the browser until the deadline
    assert way.desk.ended == [("lease-1", "deadline", pytest.approx(2.0), [True])]


@fake_clock
async def test_the_gateway_asks_the_worker_by_http_at_once_and_every_30_s_while_a_conversation_runs(
    monkeypatch, caplog
):
    way = Way(monkeypatch, Spy())
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(*[True] * 250))  # 20 s
    way.answer = lambda: "TimeoutError"  # from here on the worker does not answer a ping: that ends nothing
    await browser.speak(mic(*[True] * 550, seed=1))  # until 64 s
    browser.text(pack_control("end"))
    events = await browser.closed()
    await asyncio.sleep(100)

    assert told(events)[-1] == {"type": "closed", "reason": "end"}
    assert way.pings == pytest.approx([0.0, 30.0, 60.0])  # and none after the end
    assert gateway.PING_S == 30.0 and threading.get_ident() not in way.threads  # never on the event loop
    assert [record.getMessage() for record in caplog.records] == ["a ping of the worker failed: TimeoutError"] * 2


@fake_clock
async def test_a_ping_that_waits_for_its_answer_holds_up_neither_the_conversation_nor_its_end(monkeypatch):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))  # the loop goes on while a thread works
    way, answered = Way(monkeypatch, Spy()), threading.Event()
    way.answer = lambda: None if answered.wait(5) else "TimeoutError"
    browser = Browser(way.app)
    browser.hello()
    while len(browser.events) < 2:  # `ready`: the ledger answers from the other thread
        await asyncio.sleep(0.001)
    await browser.speak(mic(True, True, True, True))
    browser.text(pack_control("end"))
    while not browser.app.done():
        await asyncio.sleep(0.001)

    assert kinds(browser.events) == "aR....Cc" and told(browser.events)[-1] == {"type": "closed", "reason": "end"}
    assert len(way.pings) == 1 and not answered.is_set()  # the ping still waits: the session is over without it
    answered.set()


@fake_clock
async def test_the_end_of_a_forwarded_session_is_one_line_of_numbers(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.gateway")
    way = Way(monkeypatch, Spy())
    browser = Browser(way.app)
    browser.hello()
    await browser.speak(mic(*[True] * 12))
    await asyncio.sleep(0.25)  # the browser holds its packets back for a moment
    await browser.speak(mic(*[True] * 13, seed=1))
    browser.text(pack_control("end"))
    await browser.closed()

    # 100 mic packets and `end` came, 270 ms apart at most; `ready`, 25 frames and `closed` went back.
    assert [record.getMessage() for record in caplog.records] == [
        "forwarded: end after 2.2 s; 101 messages of the browser, the largest gap 270 ms at 1.2 s; 27 of the worker,"
        " the largest gap 330 ms at 1.3 s; 1 pings, 1 answered"
    ]
    assert caplog.records[0].levelno == logging.INFO and "lease" not in caplog.text and "ticket" not in caplog.text
