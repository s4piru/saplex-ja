"""Tests of admission: its HTTP API, its tickets and its seam to the relay (docs/spec/07-serving.md).

A test drives the ASGI interface of the app as a server does for one request: no socket, no network. The ledger is a
SQLite file of the test, the clock is a value that the test moves, and whatever a deployment passes in (the bot check,
the opening hours, the engine) is in the hands of the test.
"""

import asyncio
import hmac
import inspect
import json
import logging
import math
import re
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from test_ledger import DAY, MONTH, T0, Fallible, books, slot
from test_relay import ORIGIN, Browser, told

from saplex.serve import admission as admission_module
from saplex.serve import ledger as ledger_module
from saplex.serve.admission import CHOOSE_S, CUT_S, GRACE_S, HEAD_WAIT_S, PRESS_S, TICKET_S, Admission
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.ledger import Ledger, Limits
from saplex.serve.protocol import pack_control
from saplex.serve.relay import SILENCE_S, Grant, conversation, relay_app

SPEC_07 = Path(__file__).resolve().parents[2] / "docs" / "spec" / "07-serving.md"
PAGE = Path(__file__).resolve().parents[2] / "web" / "site" / "app.js"
KEY, SALT = b"a made-up key for the tickets", b"a made-up salt"
ADDRESS = "203.0.113.7"
LEASE_S = 420.0  # the seconds of a lease in these tests: a cold start of 300 s, the ticket and the session
RESERVED = 21  # cost(LEASE_S)
EXPIRY = int(T0.timestamp()) + TICKET_S  # of a ticket made at T0, 100 s later
GOOD = {"key": "key-1", "bot": "human"}  # the body of a POST that is admitted
BUILDING = {"building": True}  # in an answer while the engine builds its head


def cost(seconds):
    """A cent for every 30 s begun, of the seconds for which the engine is held and of 210 s that follow them."""
    return math.ceil((seconds + 210) / 30)


class Desk:
    """Admission on the ledger in a file, with everything that a deployment passes in under the control of the test."""

    def __init__(self, store, cost=cost, factory=sqlite3.Connection, **limits):
        self.time = T0  # the wall clock
        self.open = True  # the opening hours and the kill switch
        self.ready = False  # the engine
        self.building = False  # the engine builds its head behind its start
        self.asked = []  # what `is_open` and `bot_check` were asked
        self.warmed = []  # for every call of `warm`: the holder of the slot and its state, as the witness sees them
        self.witness = sqlite3.connect(store)  # a second connection: it sees what is committed and nothing else
        limits = Limits(**{"day_cents": 1000, "lease_seconds": LEASE_S, **limits})
        # The relay calls the ledger from a thread, one call at a time.
        self.ledger = Ledger(sqlite3.connect(store, factory=factory, check_same_thread=False), limits)
        self.app = Admission(
            self.ledger,
            key=KEY,
            salt=SALT,
            origins={ORIGIN},
            cost=cost,
            bot_check=self.bot_check,
            is_open=self.is_open,
            warm=self.warm,
            building=lambda: self.building,
            start_s=128,
            now=lambda: self.time,
        )

    def is_open(self, at):
        self.asked.append(at)
        return self.open

    def bot_check(self, token):
        self.asked.append(token)
        return token == "human"

    def warm(self):
        holder = "SELECT lease.id, lease.state FROM slot JOIN lease ON lease.id = slot.lease_id"
        self.warmed.append(self.witness.execute(holder).fetchone())
        return self.ready

    def wait(self, seconds):
        self.time += timedelta(seconds=seconds)

    async def request(self, method, path, body=None, *, origin=ORIGIN, address=ADDRESS, chunks=None, hold=None):
        """Send one request and return the status and the body of the answer. Its headers are kept in `headers`,
        the limits that the answer to a POST names for the page in `limits`, and the pieces of the body that the
        app did not read in `chunks`. A piece of the body comes when `hold`, if there is one, has returned."""
        self.chunks = chunks = [json.dumps(body).encode() if body is not None else b""] if chunks is None else [*chunks]
        sent = []

        async def receive():
            if hold:
                await hold()
            return {"type": "http.request", "body": chunks.pop(0), "more_body": bool(chunks)}

        async def send(event):
            sent.append(event)

        headers = [(b"host", b"api.example")] + ([(b"origin", origin.encode())] if origin is not None else [])
        path, _, query = path.partition("?")  # as a server passes them on
        scope = {"type": "http", "method": method, "path": path, "query_string": query.encode(), "headers": headers}
        scope["client"] = (address, 50000)
        await self.app(scope, receive, send)
        start, end = sent
        assert start["type"] == "http.response.start" and end["type"] == "http.response.body"
        self.headers = dict(start["headers"])
        answer = json.loads(end["body"])
        self.limits = answer.pop("limits", None)
        return start["status"], answer

    def call(self, method, path, body=None, **how):
        return asyncio.run(self.request(method, path, body, **how))

    def post(self, key="key-1", bot="human", **how):
        return self.call("POST", "/api/session", {"key": key, "bot": bot}, **how)

    def get(self, session):
        return self.call("GET", "/api/session/" + session["id"])

    def delete(self, session):
        return self.call("DELETE", "/api/session/" + session["id"])

    def visitor(self, n):
        """Admit visitor `n`, who comes from an address of their own, and return the session."""
        status, session = self.post(f"key-{n}", address=f"198.51.100.{n}")
        assert status == 202
        return session

    def arrive(self, *ns):
        """Admit these visitors, each a second after the one before, and return their sessions."""
        sessions = []
        for n in ns:
            sessions.append(self.visitor(n))
            self.wait(1)
        return sessions

    def ticket(self, session):
        """Let the engine be ready 2 s from now, and return the ticket that a GET gives then."""
        self.ready = True
        self.wait(2)
        return self.get(session)[1]["ticket"]

    def leases(self):
        """The number of leases that are committed to the store."""
        return self.witness.execute("SELECT COUNT(*) FROM lease").fetchone()[0]


@pytest.fixture
def desk(store):
    return Desk(store)


def sign(lease_id, epoch, expiry, key=KEY):
    """A ticket as spec 07 writes it, made here and not by the code under test."""
    body = f"{lease_id}.{epoch}.{expiry}"
    return body + "." + hmac.new(key, body.encode(), "sha256").hexdigest()


def test_spec_07_shows_the_interface_of_admission_as_the_code_declares_it():
    section = SPEC_07.read_text(encoding="utf-8").split("### Admission interface\n")[1]
    block = section.split("```python\n")[1].split("```")[0]
    assert block.startswith("class Admission:\n") and block.endswith(") -> None:\n")
    assert block in Path(inspect.getsourcefile(Admission)).read_text(encoding="utf-8")


def test_a_visitor_is_admitted_waits_for_the_engine_talks_and_is_billed(desk, caplog):
    caplog.set_level(logging.DEBUG)
    status, session = desk.post()
    lease_id = session["id"]

    # The slot is free: the visitor holds it at once, and the engine has been asked to start.
    # The page has the estimate of the start of the engine, from the claim of the slot.
    assert (status, session) == (202, {"id": lease_id, "state": "starting", "estimate": 128})
    assert desk.warmed == [(lease_id, "reserved")] and desk.asked == [T0, "human"]
    assert slot(desk.ledger) == (lease_id, 1) and books(desk.ledger) == {DAY: (RESERVED, 0), MONTH: (RESERVED, 0)}
    desk.wait(2)
    assert desk.get(session) == (200, {"id": lease_id, "state": "starting", "estimate": 126}) and len(desk.warmed) == 2

    # The engine is ready: the next GET carries a ticket, which binds the lease, its epoch and 100 s from now.
    desk.ready = True
    desk.wait(2)
    ticket = sign(lease_id, 1, EXPIRY + 4)
    assert desk.get(session) == (200, {"id": lease_id, "state": "ready", "ticket": ticket})

    desk.wait(1)
    grant = desk.app.redeem(ticket)
    assert grant == Grant(lease_id, 1, 60.0) and desk.ledger.slot_epoch() == grant.epoch
    assert desk.get(session) == (200, {"id": lease_id, "state": "active"})
    assert len(desk.warmed) == 3  # a session that has begun asks the engine for nothing

    # The relay ends the session 55 s later. The lease held the slot for 60 s: 270 s at a cent for every 30 s.
    desk.wait(55)
    desk.app.ended(grant.lease, "end", 55.0)
    assert desk.get(session) == (200, {"id": lease_id, "state": "ended"})
    assert slot(desk.ledger) == (None, 1) and books(desk.ledger) == {DAY: (0, 9), MONTH: (0, 9)}
    assert f"lease {lease_id} ended after 55.0 s of session: end" in caplog.text

    # No key, no ticket and no address is in the log.
    assert not any(secret in caplog.text for secret in (KEY.decode(), SALT.decode(), ticket, ADDRESS))


class Seeds(FakeEngine):
    """The fake engine, which notes the seed of every conversation that the relay starts."""

    def __init__(self):
        self.seeds = []

    def start(self, seed):
        self.seeds.append(seed)
        super().start(seed)


def test_a_ticket_of_admission_opens_a_session_of_the_relay_and_the_relay_settles_it(desk):
    """Admission, the ledger and the relay with the fake engine, joined as a deployment joins them."""
    engine = Seeds()
    relay = relay_app(
        conversation(engine, "r1", str),
        origins={ORIGIN},
        redeem=desk.app.redeem,
        slot_epoch=desk.ledger.slot_epoch,
        ended=desk.app.ended,
    )
    desk.ready = True

    async def visit():
        without = Browser(relay)  # a connection without a ticket of admission
        without.hello(sign("no such lease", 1, EXPIRY, key=b"another key"))
        assert told(await without.closed()) == [{"type": "closed", "reason": "ticket"}]

        status, session = await desk.request("POST", "/api/session", GOOD)
        assert status == 202 and session["state"] == "ready" and engine.seeds == []
        browser = Browser(relay)
        browser.hello(session["ticket"])
        while len(browser.events) < 2:  # the accept and `ready`
            await asyncio.sleep(0)
        assert await desk.request("GET", "/api/session/" + session["id"]) == (
            200,
            {"id": session["id"], "state": "active"},
        )
        desk.wait(50)
        browser.text(pack_control("end"))
        first = told(await browser.closed())

        again = Browser(relay)  # the ticket a second time
        again.hello(session["ticket"])
        return session, first, told(await again.closed())

    session, (ready, closed), again = asyncio.run(visit())

    assert (ready["type"], ready["engine"], ready["revision"]) == ("ready", "fake", "r1")
    assert ready["deadline"] == pytest.approx(60, abs=1) and closed == {"type": "closed", "reason": "end"}
    assert again == [{"type": "closed", "reason": "ticket"}]
    assert engine.seeds == [1]  # one session reached the engine, with the epoch of its lease as the seed
    assert desk.get(session) == (200, {"id": session["id"], "state": "ended"})
    assert slot(desk.ledger) == (None, 1) and books(desk.ledger) == {DAY: (0, 9), MONTH: (0, 9)}


def test_the_engine_is_asked_to_start_only_for_a_lease_whose_claim_of_the_slot_is_committed(desk):
    # `desk.warmed` holds what a second connection to the store saw each time the engine was asked to start.
    first, second = desk.arrive(1, 2)
    assert desk.warmed == [(first["id"], "reserved")]  # nobody asked for the visitor who waits

    desk.wait(2)
    assert desk.get(second) == (200, {"id": second["id"], "state": "queued", "position": 1, "estimate": 60})
    assert desk.delete(first) == (200, {"id": first["id"], "state": "ended"})
    assert desk.warmed == [(first["id"], "reserved")]

    # The GET that gives the slot to the second visitor asks for it, when the claim is in the store.
    desk.ready = True
    desk.wait(2)
    assert desk.get(second)[1]["state"] == "ready"
    assert desk.warmed == [(first["id"], "reserved"), (second["id"], "reserved")]


def test_a_claim_of_the_slot_that_does_not_commit_starts_nothing_and_gives_no_ticket(store):
    desk = Desk(store, factory=Fallible)
    desk.ready = True
    desk.ledger.db.gone = True

    with pytest.raises(sqlite3.OperationalError, match="the store is gone"):
        desk.post()
    assert desk.warmed == [] and desk.leases() == 0

    # The same for a visitor who waited: the GET that would give the slot fails with the store.
    desk.ledger.db.gone = False
    first, second = desk.arrive(1, 2)
    desk.delete(first)
    desk.ledger.db.gone = True
    with pytest.raises(sqlite3.OperationalError, match="the store is gone"):
        desk.get(second)
    assert desk.warmed == [(first["id"], "reserved")]
    assert desk.witness.execute("SELECT lease_id FROM slot").fetchone() == (None,)


def test_no_ticket_is_redeemed_for_a_lease_that_does_not_hold_the_slot_in_the_store(store, monkeypatch):
    desk = Desk(store, factory=Fallible)
    ids = iter(["rolled-back", "holder", "waiting"])
    monkeypatch.setattr(ledger_module.secrets, "token_urlsafe", lambda nbytes: next(ids))
    desk.ledger.db.gone = True
    with pytest.raises(sqlite3.OperationalError, match="the store is gone"):
        desk.post("key-0")
    desk.ledger.db.gone = False
    desk.arrive(1, 2)
    assert slot(desk.ledger) == ("holder", 1) and desk.leases() == 2

    # Every one of these tickets has a good MAC: the key is not what stops them.
    assert desk.app.redeem(sign("never-reserved", 1, EXPIRY)) is None
    assert desk.app.redeem(sign("rolled-back", 1, EXPIRY)) is None  # its reserve did not commit
    assert desk.app.redeem(sign("waiting", 0, EXPIRY)) is None and desk.app.redeem(sign("waiting", 1, EXPIRY)) is None
    assert desk.app.redeem(sign("holder", 2, EXPIRY)) is None  # not the epoch of its claim
    assert desk.app.redeem(sign("holder", 1, EXPIRY)) == Grant("holder", 1, 60.0)


def test_visitors_wait_in_a_queue_that_moves_when_its_first_asks(desk):
    # The estimate of a place in the queue is a session of 60 s for everyone before it.
    first, second, third = desk.arrive(1, 2, 3)
    assert first == {"id": first["id"], "state": "starting", "estimate": 128}
    assert second == {"id": second["id"], "state": "queued", "position": 1, "estimate": 60}
    assert third == {"id": third["id"], "state": "queued", "position": 2, "estimate": 120}

    desk.wait(2)
    desk.delete(first)
    assert desk.get(third) == (200, {"id": third["id"], "state": "queued", "position": 2, "estimate": 120})
    assert desk.get(second) == (200, {"id": second["id"], "state": "starting", "estimate": 128})
    assert desk.get(third) == (200, {"id": third["id"], "state": "queued", "position": 1, "estimate": 60})

    # A visitor who does not ask for 30 s has left.
    desk.wait(30)
    assert desk.get(third) == (200, {"id": third["id"], "state": "ended"})
    assert desk.get(second) == (200, {"id": second["id"], "state": "starting", "estimate": 98})
    desk.wait(100)
    assert desk.get(second) == (200, {"id": second["id"], "state": "starting", "estimate": 0})  # slower than measured


def test_while_the_engine_builds_its_head_the_answer_of_a_session_that_waits_says_so(desk):
    desk.building = True
    first, second = desk.arrive(1, 2)
    assert first == {"id": first["id"], "state": "starting", "estimate": 128, "building": True}
    assert second == {"id": second["id"], "state": "queued", "position": 1, "estimate": 60, "building": True}
    desk.building = False  # built: the answers are as ever
    assert desk.get(second) == (200, {"id": second["id"], "state": "queued", "position": 1, "estimate": 60})
    desk.building = True
    desk.delete(second)
    assert desk.get(second) == (200, {"id": second["id"], "state": "ended"})  # over: nothing of the head


def window(desk, session, path=""):
    """Let the engine be ready 2 s from now with its head not built, and return the answer of a GET then (with
    `path` after the id of the session)."""
    desk.ready = desk.building = True
    desk.wait(2)
    return desk.call("GET", f"/api/session/{session['id']}{path}")[1]


def answer(desk, session, path=""):
    """The answer of a GET of the session now, without its ticket."""
    status, got = desk.call("GET", f"/api/session/{session['id']}{path}")
    assert status == 200 and got.pop("ticket", "") is not None
    return got


def test_a_visitor_who_waits_for_the_head_starts_with_it_once_it_is_built(store):
    desk = Desk(store, visitor_sessions=1)
    session = desk.visitor(1)
    lease_id = session["id"]
    ready = window(desk, session)

    # The engine is ready and its head is not: the slot is held for the visitor, who has 20 s to choose.
    ticket = sign(lease_id, 1, EXPIRY + 2)
    assert ready == {"id": lease_id, "state": "ready", "ticket": ticket, "phase": "choose", "left": 20, **BUILDING}
    desk.wait(5)
    # The visitor waits: at most 60 s, with the estimate of the head from the ready engine (34.5 s).
    waits = {"id": lease_id, "state": "ready", "phase": "wait", **BUILDING}
    assert answer(desk, session, "?wait") == {**waits, "left": 60, "estimate": 30}
    desk.wait(25.5)
    assert answer(desk, session) == {**waits, "left": 35, "estimate": 4}  # the page asks on as before
    desk.wait(5)
    assert answer(desk, session, "?wait") == {**waits, "left": 30, "estimate": 0}  # slower than the estimate

    # Built: 15 s to press start, with the head.
    desk.building = False
    desk.wait(1)
    assert answer(desk, session) == {"id": lease_id, "state": "ready", "phase": "press", "left": 15}
    desk.wait(14.5)
    ticket = desk.call("GET", f"/api/session/{lease_id}")[1]["ticket"]
    assert desk.app.redeem(ticket) == Grant(lease_id, 1, 60.0)
    desk.app.expire(desk.time + timedelta(seconds=60))  # no countdown runs in a conversation
    assert desk.get(session) == (200, {"id": lease_id, "state": "active"})
    desk.app.ended(lease_id, "end", 60.0)
    assert desk.post("key-2", address="198.51.100.1") == (403, {"reason": "quota"})  # a session of its visitor


def test_a_visitor_who_starts_without_the_head_stops_its_countdown(desk):
    session = desk.visitor(1)
    ticket = window(desk, session)["ticket"]
    desk.wait(3)

    assert desk.app.redeem(ticket) == Grant(session["id"], 1, 60.0)  # the relay runs it with the head off
    desk.app.expire(desk.time + timedelta(seconds=CHOOSE_S))
    assert desk.get(session) == (200, {"id": session["id"], "state": "active"})


def released(desk, session, until, billed):
    """Check that the slot of `session` is held until `until` and then released by `expire` alone, as the sweep of
    the gateway calls it: the lease is billed `billed`, and it is no session of its visitor."""
    desk.app.expire(until - timedelta(microseconds=1))
    assert slot(desk.ledger) == (session["id"], 1)
    desk.app.expire(until)
    assert slot(desk.ledger) == (None, 1) and books(desk.ledger) == {DAY: (0, billed), MONTH: (0, billed)}
    desk.time = until
    assert desk.get(session) == (200, {"id": session["id"], "state": "ended"})
    assert desk.post("key-2", address="198.51.100.1")[0] == 202  # the visitor may come again


# The countdown ends 22 s or 77 s after the claim; the slot goes GRACE_S (3 s) later.
@pytest.mark.parametrize(("phase", "held"), [("choose", 25), ("press", 25), ("late", 80)])
def test_a_countdown_that_runs_out_releases_the_slot_whether_or_not_the_page_asks(store, phase, held):
    desk = Desk(store, visitor_sessions=1)
    session = desk.visitor(1)
    ticket = window(desk, session, "" if phase == "choose" else "?wait")  # from 2 s after the claim
    if phase == "press":
        desk.building = False
        desk.wait(5)
        assert answer(desk, session)["phase"] == "press"
    if phase == "late":
        desk.wait(HEAD_WAIT_S)
        late = {"id": session["id"], "state": "ready", "phase": "late", "left": 15, **BUILDING}
        assert answer(desk, session) == late  # the page offers to start without the head

    released(desk, session, T0 + timedelta(seconds=held), cost(held))
    assert desk.app.redeem(ticket["ticket"]) is None


def test_a_countdown_ends_before_the_deadline_of_its_lease_as_a_wait(store):
    """An engine ready 400 s after the claim of a lease of 420 s: the countdown ends `CUT_S` before the deadline,
    and the lease is a wait billed the time held, not reaped at its deadline as a session."""
    desk = Desk(store, visitor_sessions=1)
    session = desk.visitor(1)
    desk.wait(398)
    assert window(desk, session)["left"] == 15  # not 20: the slot goes at 418 s, `GRACE_S` after the page shows 0
    released(desk, session, T0 + timedelta(seconds=LEASE_S - CUT_S), cost(LEASE_S - CUT_S))


@pytest.mark.parametrize(
    ("phase", "billed"),
    # Without a countdown as before: nothing in the queue, the whole reservation while the engine starts.
    [("queued", 0), ("starting", RESERVED), ("choose", cost(12)), ("wait", cost(12)), ("press", cost(12))]
    + [("late", cost(67))],
)
def test_a_closed_tab_gives_up_its_place_or_the_slot_at_once(store, phase, billed):
    desk = Desk(store, visitor_sessions=1)
    holder = desk.visitor(0) if phase == "queued" else None
    session = desk.visitor(1)
    if phase not in ("queued", "starting"):
        window(desk, session, "" if phase == "choose" else "?wait")
    if phase == "press":
        desk.building = False
    desk.wait(10 if phase != "late" else HEAD_WAIT_S + 5)
    now = answer(desk, session)
    assert now.get("phase", now["state"]) == phase

    assert desk.delete(session) == (200, {"id": session["id"], "state": "ended"})
    reserved = RESERVED if holder else 0  # the lease of the other visitor
    assert books(desk.ledger) == {DAY: (reserved, billed), MONTH: (reserved, billed)}
    counted = phase == "starting"  # a cold start cannot be taken back: that one is a session of its visitor
    assert desk.post("key-2", address="198.51.100.1")[0] == (403 if counted else 202)


def test_after_the_longest_wait_for_the_head_the_ticket_is_good_and_the_session_has_its_60_s(store):
    desk = Desk(store, lease_seconds=300 + TICKET_S + 60)  # as a deployment: a cold start of 300 s at most
    session = desk.visitor(1)
    desk.wait(298)
    first = window(desk, session)["ticket"]  # the engine took all of its 300 s
    desk.wait(CHOOSE_S + GRACE_S - 0.1)  # in the grace of `choose`: 60 s from its end, 57.1 s from now
    assert answer(desk, session, "?wait")["left"] == 58
    desk.wait(57.1)
    assert answer(desk, session)["phase"] == "late"
    desk.wait(PRESS_S + GRACE_S - 0.2)

    assert desk.app.redeem(first) == Grant(session["id"], 1, 60.0)  # the ticket of the first answer, 97.8 s old


# The page shows the `left` of its last answer until the next one, 2 s later: a press while it shows 2 s or 1 s.
@pytest.mark.parametrize(("phase", "shown", "pressed"), [("choose", 2, 1.5), ("press", 2, 1.5), ("late", 1, 1.9)])
def test_a_press_while_the_page_still_shows_seconds_left_finds_the_slot(store, phase, shown, pressed):
    desk = Desk(store, visitor_sessions=1)
    session = desk.visitor(1)
    window(desk, session, "" if phase == "choose" else "?wait")  # from 2 s after the claim
    if phase == "press":
        desk.building = False
        desk.wait(5)
        answer(desk, session)
    countdown = {"choose": CHOOSE_S, "press": PRESS_S, "late": HEAD_WAIT_S + PRESS_S}[phase]  # from now
    desk.wait(countdown - shown + 0.8)
    last = desk.call("GET", f"/api/session/{session['id']}")[1]  # the last answer: 1.2 s or 0.2 s left
    assert (last["phase"], last["left"]) == (phase, shown)
    desk.wait(pressed)  # past the end of the countdown, as the server counts it
    desk.app.expire(desk.time)  # the sweep of that second

    if phase == "choose":  # wait: 60 s from the end of `choose`
        waits = {"id": session["id"], "state": "ready", "phase": "wait", "left": HEAD_WAIT_S, "estimate": 15}
        assert answer(desk, session, "?wait") == {**waits, **BUILDING}
    else:  # start, with the ticket of that answer
        assert desk.app.redeem(last["ticket"]) == Grant(session["id"], 1, 60.0)


# A transaction that meets a connection which the server or the network has ended fails; the next one reconnects.
@pytest.mark.parametrize("by", ["expire", "delete"])
def test_a_release_that_the_ledger_fails_is_done_by_the_next_sweep(store, by):
    desk = Desk(store, factory=Fallible, visitor_sessions=1)
    session = desk.visitor(1)
    window(desk, session)  # 20 s to choose from 2 s after the claim; the slot goes at 25 s
    end = T0 + timedelta(seconds=2 + CHOOSE_S + GRACE_S)
    desk.ledger.db.gone = True
    with pytest.raises(sqlite3.OperationalError, match="the store is gone"):
        if by == "expire":
            desk.app.expire(end)  # the sweep at the end of the countdown
        else:
            desk.wait(5)
            desk.delete(session)  # the tab is closed
    desk.ledger.db.gone = False

    released(desk, session, end, cost(2 + CHOOSE_S + GRACE_S))  # by the next sweep, as at the end of the countdown


def test_a_post_with_the_same_key_gives_the_same_session(desk):
    session = desk.post("key-1")[1]
    desk.wait(1)

    assert desk.post("key-1") == (202, {**session, "estimate": 127}) and desk.leases() == 1
    assert books(desk.ledger) == {DAY: (RESERVED, 0), MONTH: (RESERVED, 0)}


def test_a_post_is_admitted_at_the_time_at_which_its_body_has_come(desk):
    desk.ready = True

    async def late():
        desk.wait(20.5)

    # The slot is free, and the body comes 20.5 s after the headers: that is when the ticket is made.
    status, holder = desk.post("key-1", address="198.51.100.1", hold=late)
    assert (status, holder) == (
        202,
        {"id": holder["id"], "state": "ready", "ticket": sign(holder["id"], 1, EXPIRY + 20)},
    )
    assert desk.asked == [T0 + timedelta(seconds=20.5), "human"]  # the opening hours are those of that time too

    async def overtaken():
        desk.wait(10)
        between.append(await desk.request("POST", "/api/session", {**GOOD, "key": "key-2"}, address="198.51.100.2"))
        desk.wait(10)

    # The slot is held, and a visitor comes while a body is on its way: the session of that body waits behind.
    between = []
    status, slow = desk.post("key-3", address="198.51.100.3", hold=overtaken)
    assert [(status, session.get("position")) for status, session in between] == [(202, 1)]
    assert (status, slow) == (202, {"id": slow["id"], "state": "queued", "position": 2, "estimate": 120})
    created = desk.witness.execute("SELECT created_at FROM lease WHERE id = ?", (slow["id"],)).fetchone()
    assert created == ("2026-12-03T12:00:40.500000+00:00",)


def test_admission_is_closed_outside_the_opening_hours_and_by_the_kill_switch(desk):
    before = desk.visitor(1)
    desk.asked.clear()
    desk.open = False
    desk.wait(5)

    assert desk.post("key-2", bot="robot") == (403, {"reason": "closed"})
    assert desk.asked == [T0 + timedelta(seconds=5)]  # `is_open` got the time, and the bot check was not asked
    assert desk.leases() == 1

    # A session that was admitted before runs on.
    desk.ready = True
    assert desk.get(before)[1]["state"] == "ready"


def test_nobody_takes_the_slot_from_the_queue_while_admission_is_closed(desk):
    desk.ready = True
    holder, second, third = desk.arrive(1, 2, 3)
    desk.open = False  # the kill switch
    desk.asked.clear()

    # The session that holds the slot runs on, and gives the slot up.
    assert desk.get(holder)[1]["state"] == "ready" and desk.asked == [desk.time]
    desk.delete(holder)
    assert len(desk.warmed) == 2 and slot(desk.ledger) == (None, 1)

    # The slot is free and it is the turn of the second visitor: the session is over, and it has cost nothing.
    desk.wait(2)
    assert desk.get(second) == (200, {"id": second["id"], "state": "ended"})
    assert len(desk.warmed) == 2 and slot(desk.ledger) == (None, 1)  # no start of the engine, no claim, no ticket
    assert books(desk.ledger) == {DAY: (RESERVED, RESERVED), MONTH: (RESERVED, RESERVED)}
    billed = desk.witness.execute("SELECT billed_cents FROM lease WHERE id = ?", (second["id"],)).fetchone()
    assert billed == (0,)

    # A session that still waits when admission opens again takes its turn.
    desk.open = True
    assert desk.get(third)[1]["state"] == "ready" and slot(desk.ledger) == (third["id"], 2)


def test_a_visitor_who_fails_the_bot_check_is_refused(desk):
    assert desk.post(bot="robot") == (403, {"reason": "bot"})
    assert desk.asked == [T0, "robot"] and desk.warmed == [] and desk.leases() == 0


def test_an_address_gets_two_sessions_a_day_and_the_ledger_keeps_only_its_hash(desk, store):
    desk.post("key-1")
    desk.post("key-2")

    assert desk.post("key-3") == (403, {"reason": "quota"})
    assert desk.post("key-3", address="203.0.113.8")[0] == 202

    hashes = [hmac.new(SALT, address.encode(), "sha256").hexdigest() for address in (ADDRESS, "203.0.113.8")]
    kept = desk.witness.execute("SELECT visitor_hash FROM lease ORDER BY request_key").fetchall()
    assert kept == [(hashes[0],), (hashes[0],), (hashes[1],)]
    assert b"203.0.113" not in store.read_bytes()  # no address is anywhere in the store


def test_a_reservation_above_the_cap_is_refused(store):
    desk = Desk(store, day_cents=2 * RESERVED - 1)
    desk.visitor(1)

    assert desk.post("key-2") == (403, {"reason": "budget"})
    assert books(desk.ledger) == {DAY: (RESERVED, 0), MONTH: (RESERVED, 0)}


def test_a_seventh_visitor_finds_the_queue_full(desk):
    sessions = desk.arrive(*range(6))
    assert [session.get("position") for session in sessions] == [None, 1, 2, 3, 4, 5]

    assert desk.post("key-6", address="198.51.100.6") == (403, {"reason": "full"})


def test_books_that_do_not_agree_close_admission(desk):
    session = desk.visitor(1)
    desk.ledger.db.execute("UPDATE period SET billed_cents = 1 WHERE key = ?", (MONTH,))
    desk.ledger.db.commit()

    assert desk.post("key-2") == (403, {"reason": "mismatch"})
    assert desk.get(session) == (200, {"id": session["id"], "state": "starting", "estimate": 128})


def test_the_first_check_that_fails_answers(store):
    # After the first session the cap of the day is reached and the address has had its session of the day.
    desk = Desk(store, day_cents=RESERVED, visitor_sessions=1)
    desk.post("key-1")
    desk.open = False
    desk.asked.clear()

    assert desk.post("key-2", bot="robot", origin="https://evil.example") == (403, {"reason": "origin"})
    assert desk.call("POST", "/api/session", {"key": "key-2"}) == (400, {"reason": "request"})
    assert desk.asked == []
    assert desk.post("key-2", bot="robot") == (403, {"reason": "closed"})
    desk.open = True
    assert desk.post("key-2", bot="robot") == (403, {"reason": "bot"})
    assert desk.post("key-2") == (403, {"reason": "budget"})  # and not `quota`
    desk.ledger.db.execute("UPDATE period SET billed_cents = 1 WHERE key = ?", (MONTH,))
    desk.ledger.db.commit()
    assert desk.post("key-2") == (403, {"reason": "mismatch"})  # and not `budget`
    assert desk.leases() == 1


def test_a_visitor_has_three_waits_for_the_head_a_day_and_then_the_answer_of_a_used_up_day(store):
    """The owner, 2026-12-10: a wait that ends without a conversation is no session, and a visitor hash has three a
    day; the next request is refused as when the sessions are used up, though both are left."""
    desk = Desk(store)
    for k, end in enumerate(("countdown", "closed tab", "countdown")):  # the third is let in: two were before it
        status, session = desk.post(f"key-{k}")
        assert status == 202, end
        assert window(desk, session)["phase"] == "choose"
        if k == 2:  # a second tab while the third holds the slot: that lease may yet end as a fourth wait
            assert desk.post("tab") == (403, {"reason": "quota"})
        if end == "closed tab":
            assert desk.delete(session) == (200, {"id": session["id"], "state": "ended"})
        else:
            desk.wait(CHOOSE_S + GRACE_S)
            desk.app.expire(desk.time)
        assert slot(desk.ledger) == (None, k + 1), end
    assert desk.witness.execute("SELECT epoch FROM lease").fetchall() == [(-1,)] * 3  # three waits, no session
    assert desk.post("key-3") == (403, {"reason": "quota"})
    assert desk.post("key-4", address="198.51.100.9")[0] == 202  # another visitor hash has its own
    desk.time = T0 + timedelta(days=1)
    desk.ledger.cancel(desk.witness.execute("SELECT id FROM lease WHERE epoch > 0").fetchone()[0], desk.time)
    assert desk.post("key-5")[0] == 202  # a new day (UTC)


def test_the_quota_is_checked_before_the_queue(store):
    desk = Desk(store, visitor_sessions=1, queue=0)
    desk.post("key-1")

    assert desk.post("key-2") == (403, {"reason": "quota"})
    assert desk.post("key-2", address="203.0.113.8") == (403, {"reason": "full"})


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"\xff\xfe",
        b"[" * 4000,
        b"null",
        b'["key-1", "human"]',
        b'{"key": "key-1"}',
        b'{"bot": "human"}',
        b'{"key": "key-1", "bot": "human", "more": 1}',
        b'{"key": 1, "bot": "human"}',
        b'{"key": "key-1", "bot": null}',
        b'{"key": "", "bot": "human"}',
        json.dumps({**GOOD, "key": "k" * 65}).encode(),
        b'{"key": "\\u9375", "bot": "human"}',
        b'{"key": "\\ud800", "bot": "human"}',
        json.dumps(GOOD).encode().ljust(4097),
    ],
)
def test_a_post_whose_body_is_not_the_request_is_refused(desk, body):
    assert desk.call("POST", "/api/session", chunks=[body]) == (400, {"reason": "request"})
    assert desk.asked == [] and desk.warmed == [] and desk.leases() == 0


def test_a_body_may_have_4096_bytes_and_come_in_pieces(desk):
    body = json.dumps({**GOOD, "key": "k" * 64}).encode().ljust(4096)
    assert desk.call("POST", "/api/session", chunks=[body[:7], b"", body[7:4000], body[4000:]])[0] == 202

    # A body that is too long is refused as soon as one byte too many has come: the rest is not read.
    longer = json.dumps({**GOOD, "key": "key-2"}).encode().ljust(6000)
    assert desk.call("POST", "/api/session", chunks=[longer[:4097], longer[4097:5000], longer[5000:]])[0] == 400
    assert desk.chunks == [longer[4097:5000], longer[5000:]] and desk.leases() == 1

    # The limit holds too where a piece ends exactly at it and more is to come.
    assert desk.call("POST", "/api/session", chunks=[longer[:4096], longer[4096:]]) == (400, {"reason": "request"})
    assert desk.leases() == 1


def test_the_answer_to_a_post_names_the_limits_in_force_for_the_texts_of_the_page(store):
    desk = Desk(store, visitor_sessions=1)
    limits = {"session_s": admission_module.SESSION_S, "silence_s": SILENCE_S, "visitor_sessions": 1}
    limits |= {"head_s": 34.5, "head_wait_s": 60}  # for the owner's line of the head (spec 07, "While the head ...")
    status, session = desk.post()
    assert status == 202 and desk.limits == limits  # with the session
    assert desk.post("key-2") == (403, {"reason": "quota"}) and desk.limits == limits  # with a refusal of the ledger
    desk.open = False
    assert desk.post("key-3") == (403, {"reason": "closed"}) and desk.limits == limits  # and with one before it
    assert desk.call("POST", "/api/session", {"key": "key-4"}) == (400, {"reason": "request"}) and desk.limits == limits
    # The page has them by then: no other answer names them, and none to another origin.
    assert desk.get(session) == (200, session) and desk.limits is None
    assert desk.delete(session)[0] == 200 and desk.limits is None
    assert desk.post("key-5", origin="https://evil.example") == (403, {"reason": "origin"}) and desk.limits is None


def test_the_page_has_the_defaults_of_the_server_for_the_limits_that_its_texts_name():
    numbers = r"session_s: (\d+), silence_s: (\d+), visitor_sessions: (\d+), head_s: ([\d.]+), head_wait_s: (\d+)"
    (defaults,) = re.findall(rf"^const limits = \{{ {numbers} \}};$", PAGE.read_text(encoding="utf-8"), re.MULTILINE)
    sessions = Limits(day_cents=0, lease_seconds=0).visitor_sessions  # what a deployment that names none has
    head = [admission_module.HEAD_S, HEAD_WAIT_S]  # the owner's line of the head: about 30 s, at most 1 minute
    assert [float(number) for number in defaults] == [admission_module.SESSION_S, SILENCE_S, sessions, *head]


def test_what_is_no_session_and_no_route_is_unknown(desk):
    session = desk.visitor(1)
    unknown = (404, {"reason": "unknown"})

    assert desk.call("GET", "/api/session/no-such-session") == unknown
    assert desk.call("DELETE", "/api/session/no-such-session") == unknown
    assert desk.call("GET", "/api/session/") == unknown and desk.call("GET", "/api/session") == unknown
    assert desk.call("GET", "/") == unknown and desk.call("PUT", "/api/session/" + session["id"]) == unknown
    assert desk.call("POST", "/api/session/" + session["id"], GOOD) == unknown
    assert desk.call("DELETE", "/api/session", GOOD) == unknown
    assert desk.get(session) == (200, session) and desk.leases() == 1  # none of them touched the session


@pytest.mark.parametrize("origin", [None, "", "https://evil.example", ORIGIN + ".evil.example", ORIGIN.upper(), "null"])
def test_a_request_from_another_origin_is_refused(desk, origin):
    session = desk.visitor(1)
    desk.asked.clear()
    path = "/api/session/" + session["id"]

    for method, to in [("POST", "/api/session"), ("GET", path), ("DELETE", path), ("OPTIONS", path)]:
        assert desk.call(method, to, {"key": "key-2", "bot": "human"}, origin=origin) == (403, {"reason": "origin"})
        assert b"access-control-allow-origin" not in desk.headers
    assert desk.asked == [] and len(desk.warmed) == 1
    assert desk.get(session) == (200, session) and desk.leases() == 1  # nothing was reserved or cancelled


def test_an_answer_lets_the_page_on_its_origin_read_it_and_is_not_kept(desk):
    always = {b"content-type": b"application/json", b"cache-control": b"no-store"}
    allowed = {
        **always,
        b"access-control-allow-origin": ORIGIN.encode(),
        b"access-control-allow-methods": b"POST, GET, DELETE",
        b"access-control-allow-headers": b"content-type",
        b"vary": b"origin",
    }

    assert desk.call("OPTIONS", "/api/session") == (200, {}) and desk.headers == allowed
    status, session = desk.post()
    assert status == 202 and desk.headers == allowed
    assert desk.call("OPTIONS", "/api/session/" + session["id"]) == (200, {}) and desk.headers == allowed
    assert desk.get(session)[0] == 200 and desk.headers == allowed
    assert desk.post("key-2", bot="robot")[0] == 403 and desk.headers == allowed
    assert desk.call("GET", "/")[0] == 404 and desk.headers == allowed
    assert desk.call("GET", "/", origin="https://evil.example")[0] == 403 and desk.headers == always
    # An OPTIONS asks for nothing; the GET of a session asks whether admission is open.
    assert desk.asked == [T0, "human", T0, T0, "robot"] and len(desk.warmed) == 2


def test_delete_cancels_a_session_that_has_not_begun(desk):
    holder, waiting = desk.arrive(1, 2)
    ticket = desk.ticket(holder)

    # In the queue: the place is given up and nothing is billed.
    assert desk.delete(waiting) == (200, {"id": waiting["id"], "state": "ended"})
    assert books(desk.ledger) == {DAY: (RESERVED, 0), MONTH: (RESERVED, 0)}

    # With the slot: it is given up, the ticket is void, and the whole reservation is billed.
    assert desk.delete(holder) == (200, {"id": holder["id"], "state": "ended"})
    assert slot(desk.ledger) == (None, 1) and books(desk.ledger) == {DAY: (0, RESERVED), MONTH: (0, RESERVED)}
    assert desk.app.redeem(ticket) is None
    assert desk.delete(holder) == (200, {"id": holder["id"], "state": "ended"})  # and once more: nothing changes
    assert books(desk.ledger) == {DAY: (0, RESERVED), MONTH: (0, RESERVED)}


def test_delete_leaves_a_conversation_that_runs(desk):
    session = desk.visitor(1)
    grant = desk.app.redeem(desk.ticket(session))

    assert desk.delete(session) == (200, {"id": session["id"], "state": "active"})
    assert slot(desk.ledger) == (session["id"], 1) and desk.ledger.slot_epoch() == grant.epoch


def test_a_ticket_is_good_for_100_s(desk):
    session = desk.visitor(1)
    desk.wait(0.75)
    ticket = desk.ticket(session)  # made 2.75 s after T0: it expires 100 s after the second in which it was made
    assert ticket == sign(session["id"], 1, EXPIRY + 2)

    desk.wait(99.25)
    assert desk.app.redeem(ticket) is None and desk.get(session)[1]["state"] == "ready"
    desk.wait(-0.001)
    assert desk.app.redeem(ticket) == Grant(session["id"], 1, 60.0)


def test_a_ticket_opens_one_session_also_after_a_restart(desk, store):
    session = desk.visitor(1)
    first, second = desk.ticket(session), desk.ticket(session)
    assert first != second  # every GET of a session that is ready gives a new ticket

    assert desk.app.redeem(second) == Grant(session["id"], 1, 60.0)
    assert desk.app.redeem(second) is None
    assert desk.app.redeem(first) is None  # the other ticket of the lease is void too

    # The process starts again: other connections to the store, another app, the same key.
    again = Desk(store)
    again.time = desk.time
    assert again.app.redeem(first) is None and again.app.redeem(second) is None
    assert again.get(session) == (200, {"id": session["id"], "state": "active"})


def test_a_ticket_that_is_redeemed_late_opens_a_shorter_session(desk):
    session = desk.visitor(1)
    desk.wait(388)
    ticket = desk.ticket(session)  # the engine took 390 s to start, where the lease allows it 300 s

    assert desk.app.redeem(ticket) == Grant(session["id"], 1, 30.0)


def test_the_ticket_of_a_lease_whose_seconds_are_over_is_void(desk):
    session = desk.visitor(1)
    desk.wait(LEASE_S - 3)
    ticket = desk.ticket(session)  # 1 s before the deadline of the lease
    desk.wait(1)

    assert desk.app.redeem(ticket) is None
    assert desk.get(session) == (200, {"id": session["id"], "state": "ended"})
    assert books(desk.ledger) == {DAY: (0, RESERVED), MONTH: (0, RESERVED)}  # the engine was started: it is billed


def test_a_ticket_that_admission_did_not_make_is_not_redeemed(desk, monkeypatch):
    session = desk.visitor(1)
    ticket = desk.ticket(session)
    lease_id, epoch, expiry, mac = ticket.split(".")
    forged = [
        "",
        ".",
        "...",
        "ticket-1",
        mac,
        f"{lease_id}.{epoch}.{expiry}",
        f"{lease_id}.{epoch}.{expiry}.",
        f"{lease_id}.{epoch}.{expiry}.{mac[:-1]}",
        f"{lease_id}.{epoch}.{expiry}.{mac}0",
        f"{lease_id}.{epoch}.{expiry}.{mac.upper()}",
        f"{lease_id}.{epoch}.{int(expiry) + 1}.{mac}",  # a later expiry
        f"{lease_id}.{int(epoch) + 1}.{expiry}.{mac}",  # another epoch
        f"{lease_id}x.{epoch}.{expiry}.{mac}",  # another lease
        f"{lease_id}.{epoch}.{expiry}.{mac}.{mac}",
        sign(lease_id, epoch, expiry, key=b"another key"),
        sign(lease_id, epoch, expiry, key=b""),
        f"{lease_id}.{epoch}.{expiry}.鍵",
        f"{lease_id}.{epoch}.{expiry}.\ud800",  # what the JSON text "\ud800" in a hello becomes
        "\x00" * 1000,
    ]
    compared = []
    compare_digest = hmac.compare_digest

    def spy(a, b):
        compared.append((a, b))
        return compare_digest(a, b)

    monkeypatch.setattr(admission_module.hmac, "compare_digest", spy)

    assert [desk.app.redeem(ticket) for ticket in forged] == [None] * len(forged)
    # Each one was turned down by a comparison in constant time with a MAC under the key.
    assert len(compared) == len(forged) and all(type(a) is bytes and len(b) == 64 for a, b in compared)
    # None of them took the ticket out of use.
    assert desk.app.redeem(ticket) == Grant(session["id"], 1, 60.0)


@pytest.mark.parametrize(("held", "billed"), [(120, 11), (120.001, 12)])
@pytest.mark.parametrize("reason", ["end", "deadline", "silence", "disconnect", "engine", "error"])
def test_a_session_is_billed_the_time_for_which_its_lease_held_the_slot(desk, reason, held, billed):
    session = desk.visitor(1)
    desk.wait(held - 2)
    grant = desk.app.redeem(desk.ticket(session))  # the engine started cold: the ticket is `held` s after the claim

    # The connection fails in the moment it is made. The time is billed all the same, with the 210 s that follow it,
    # a cent for every 30 s: 120 s are 11 cents, and a millisecond more is a cent more.
    desk.app.ended(grant.lease, reason, 0.0)

    assert books(desk.ledger) == {DAY: (0, billed), MONTH: (0, billed)} and slot(desk.ledger) == (None, 1)
    assert desk.get(session)[1]["state"] == "ended"
    assert desk.visitor(2)["state"] == "ready"  # the slot is free and the books agree


@pytest.mark.parametrize("late", [-0.001, 0, 30])
def test_a_session_that_ends_at_the_deadline_of_its_lease_is_billed_its_reservation_and_no_more(desk, late):
    session = desk.visitor(1)
    grant = desk.app.redeem(desk.ticket(session))
    desk.wait(LEASE_S - 2 + late)

    # The notice of the relay comes just before the lease is reaped, in the moment it is, or 30 s after. The bill
    # for a millisecond more than the seconds of the lease would be a cent above the reservation.
    desk.app.ended(grant.lease, "deadline", grant.seconds)

    assert (cost(LEASE_S), cost(LEASE_S + 0.001)) == (RESERVED, RESERVED + 1)
    assert books(desk.ledger) == {DAY: (0, RESERVED), MONTH: (0, RESERVED)}
    assert desk.visitor(2)["state"] == "ready"  # no lease is billed above its reservation: admission stays open


def test_a_cost_that_is_not_a_whole_number_of_cents_reserves_nothing(store):
    desk = Desk(store, cost=lambda seconds: seconds / 20)  # 21.0 for a lease

    with pytest.raises(ValueError, match="whole number of cents"):
        desk.post()
    assert desk.warmed == [] and desk.leases() == 0
