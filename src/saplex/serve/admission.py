"""Admission: the HTTP API in front of the single slot, and the tickets of the relay (docs/spec/07-serving.md).

A comment that begins with "Limit:" marks the place where a limit of spec 07 is enforced.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta

from saplex.serve.ledger import Lease, Ledger, Refusal
from saplex.serve.relay import SILENCE_S, Grant

# While the engine is ready and its head is not built, a visitor who wants the head holds the slot without a
# conversation, each time on a countdown, at the end of which admission releases the slot (spec 07, "While the head is
# built"): so long to choose between waiting for the head and starting without it, at most so long to wait for it,
# and so long to press start once it is built, or once that wait is over (then without it). The slot goes so long
# after a countdown's end: the page shows the seconds left of its last answer, up to a poll (2 s) old and rounded up
# (1 s), and a press while it shows some is not refused.
CHOOSE_S, HEAD_WAIT_S, PRESS_S, GRACE_S = 20, 60, 15, 3
# A countdown ends so long before the deadline of its lease at the latest: the gateway looks at the countdowns every
# second, so `expire` releases the slot as a wait before the reaper settles the lease as a session.
CUT_S = 2
# A ticket is valid this long, and a lease has these seconds between the ready engine and its session: 2 s for the
# page to ask again once the engine is ready, and the longest of those waits with the grace at its end.
TICKET_S = 2 + CHOOSE_S + HEAD_WAIT_S + PRESS_S + GRACE_S
# Estimates for the page, information only, as measured on a new host (docs/reports/M7-C7-cold-start.md): the whole
# start of the paper engine until it is ready, without a head and with one (step 2: 93.1 and 120.5 s, and 8 s of
# container; step 3 took the second to 91.7 s); a restore of its worker from the memory snapshot, the head built
# (step 4: 42.0 and 48.7 s from the call, the container in them); and the build of the head behind a whole start (the
# window, 34.5 s at step 2).
START_S = {False: 101, True: 128}
RESTORE_S = 49
HEAD_S = 34.5
# The cap of a session, a hard stop: 60 s unless the deployment names another (`saplex.serve.gateway.SETTINGS`).
SESSION_S = float(os.environ.get("SAPLEX_SESSION_S") or 60)
MAX_BODY_BYTES = 4096  # of a request; the token of a bot check alone may have 2048 characters
STATES = {"queued": "queued", "reserved": "starting", "active": "active", "settled": "ended"}  # lease: session

log = logging.getLogger(__name__)


class Admission:
    """The ASGI app of the HTTP API of admission; its `redeem` and `ended` are those that the relay asks for.

    ledger     the ledger; its `slot_epoch` is the third thing that the relay asks for
    key        key of the HMAC of the tickets, from the secret store of the deployment
    salt       key of the HMAC that turns the address of a visitor into the visitor hash
    origins    the values of the Origin header that may call the API
    cost       the price in cents of holding the engine for the given seconds, with the idle time and the teardown
               that follow them; `cost(ledger.limits.lease_seconds)` is what a lease reserves
    bot_check  says whether the token of the bot check is good
    is_open    says whether admission is open at the given time: the opening hours and the kill switch
    warm       asks the engine to start, as often as it is called, and says whether the engine is ready
    building   says whether the engine, as it said last, builds its head behind its start: a conversation that
               begins meanwhile runs with the head off (spec 07, "The head's switch")
    start_s    the estimate of the start of the engine, for the page
    now        the wall clock, as an aware datetime
    """

    def __init__(
        self,
        ledger: Ledger,
        *,
        key: bytes,
        salt: bytes,
        origins: Collection[str],
        cost: Callable[[float], int],
        bot_check: Callable[[str], bool],
        is_open: Callable[[datetime], bool],
        warm: Callable[[], bool],
        building: Callable[[], bool],
        start_s: float,
        now: Callable[[], datetime],
    ) -> None:
        self.ledger, self.key, self.salt, self.origins, self.cost = ledger, key, salt, origins, cost
        self.bot_check, self.is_open, self.warm, self.building, self.now = bot_check, is_open, warm, building, now
        self.start_s, self._holds, self._lock = start_s, {}, threading.Lock()  # the countdowns, by lease

    async def __call__(self, scope, receive, send) -> None:
        origin = dict(scope["headers"]).get(b"origin", b"")
        headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
        # Limit: Origin check.
        if origin.decode("latin-1") not in self.origins:
            status, answer = 403, {"reason": "origin"}
        else:
            headers += [
                (b"access-control-allow-origin", origin),
                (b"access-control-allow-methods", b"POST, GET, DELETE"),
                (b"access-control-allow-headers", b"content-type"),
                (b"vary", b"origin"),
            ]
            status, answer = await self._answer(scope, receive)
            if scope["method"] == "POST":  # the limits in force, which the texts of the page name (spec 07)
                sessions = self.ledger.limits.visitor_sessions
                answer["limits"] = {"session_s": SESSION_S, "silence_s": SILENCE_S, "visitor_sessions": sessions}
                answer["limits"] |= {"head_s": HEAD_S, "head_wait_s": HEAD_WAIT_S}
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": json.dumps(answer).encode()})

    async def _answer(self, scope, receive) -> tuple[int, dict]:
        method, path = scope["method"], scope["path"]
        if method == "OPTIONS":  # what a browser asks before it sends a request to another origin
            return 200, {}
        if (method, path) == ("POST", "/api/session"):
            request = await _request(receive)
            if request is None:
                return 400, {"reason": "request"}
            at = self.now()  # read when the body has come: the time of a request is not that of its headers
            self.expire(at)
            # Limit: opening hours and kill switch.
            if not self.is_open(at):
                return 403, {"reason": "closed"}
            # Limit: bot check.
            if not self.bot_check(request["bot"]):
                return 403, {"reason": "bot"}
            # The address of the visitor goes no further than this line: the ledger keeps the hash.
            visitor = hmac.new(self.salt, scope["client"][0].encode(), "sha256").hexdigest()
            lease = self.ledger.reserve(request["key"], visitor, self.cost(self.ledger.limits.lease_seconds), at)
            if isinstance(lease, Refusal):
                return 403, {"reason": lease.reason}
            return 202, self._session(lease, at, False)
        lease, at, lease_id = None, self.now(), path.removeprefix("/api/session/")
        self.expire(at)
        if method == "GET" and path.startswith("/api/session/"):
            # Limit: opening hours and kill switch. While admission is closed, nobody takes the slot from the queue.
            lease = self.ledger.poll(lease_id, at, self.is_open(at))
        elif method == "DELETE" and path.startswith("/api/session/"):
            with self._lock:
                hold = self._holds.get(lease_id)
            lease = self._release(lease_id, hold, at)
        # `?wait`: the visitor waits for the head (spec 07, "While the head is built").
        wait = scope.get("query_string") == b"wait"
        return (200, self._session(lease, at, wait)) if lease else (404, {"reason": "unknown"})

    def _session(self, lease: Lease, at: datetime, wait: bool) -> dict:
        """Return the session of the lease as the page sees it, with the estimate of the wait that is left while it
        waits for the slot or the engine. While it waits or is ready, `building` is there, true, if the engine builds
        its head; a lease that is ready meanwhile has its countdown (`_hold`), its `phase` and the whole seconds
        `left` of it, and in the phase `wait` the estimate of the head (spec 07, "While the head is built").

        Nothing else asks the engine to start or makes a ticket. A `Lease` comes out of a transaction of the ledger
        that has committed, so the engine starts for no lease whose claim of the slot is not in the store.
        """
        session = {"id": lease.id, "state": STATES[lease.state]}
        if lease.state == "queued":
            session.update(position=lease.position, estimate=math.ceil(lease.position * SESSION_S))
        elif lease.state == "reserved" and self.warm():
            body = f"{lease.id}.{lease.epoch}.{int(at.timestamp()) + TICKET_S}"
            session.update(state="ready", ticket=f"{body}.{self._mac(body.encode())}")
            hold = self._hold(lease, at, wait)
            if hold:
                ends = min(hold.until, hold.cut - timedelta(seconds=GRACE_S))  # the slot goes `GRACE_S` later
                session.update(phase=hold.phase, left=max(0, _whole_seconds(ends - at)))
            if hold and hold.phase == "wait":
                session["estimate"] = max(0, _whole_seconds(hold.since + timedelta(seconds=HEAD_S) - at))
        elif lease.state == "reserved":  # the engine starts
            claimed = lease.deadline - timedelta(seconds=self.ledger.limits.lease_seconds)
            session["estimate"] = max(0, _whole_seconds(claimed + timedelta(seconds=self.start_s) - at))
        if lease.state in ("queued", "reserved") and self.building():
            session["building"] = True
        return session

    def _hold(self, lease: Lease, at: datetime, wait: bool) -> _Hold | None:
        """Return the countdown of a lease that is ready, moved on to `at`, or None if none runs: one begins when
        the engine is ready and its head is not built, and ends when the visitor starts or gives up, or when it is
        over (`expire`). `wait`: the visitor waits for the head."""
        building = self.building()
        with self._lock:
            hold = self._holds.get(lease.id)
            if hold is None and building:
                claimed = lease.deadline - timedelta(seconds=self.ledger.limits.lease_seconds)
                cut = lease.deadline - timedelta(seconds=CUT_S)
                hold = self._holds[lease.id] = _Hold(claimed, at, "choose", at + timedelta(seconds=CHOOSE_S), cut)
            if hold:
                hold.move(at, building, wait)
            return hold

    def expire(self, at: datetime) -> None:
        """Release the slot of every lease whose countdown is over: it is billed the time for which it held the slot
        and is no session of its visitor (`Ledger.cancel`). Called before every request, and every second by the
        gateway, whether or not the page is still there."""
        with self._lock:
            over = {lease_id: hold for lease_id, hold in self._holds.items() if hold.over(at)}
        for lease_id, hold in over.items():
            self._release(lease_id, hold, at)
            log.info("lease %s released: its time to %s is over", lease_id, hold.phase)

    def _release(self, lease_id: str, hold: _Hold | None, at: datetime) -> Lease | None:
        """Cancel the lease (`Ledger.cancel`), billed the time held if it has a countdown, `hold`. The countdown goes
        only once the ledger has done so: if the ledger fails, the next sweep releases the slot as it would have."""
        lease = self.ledger.cancel(lease_id, at, hold and self._held(hold, at))
        with self._lock:
            self._holds.pop(lease_id, None)
        return lease

    def _held(self, hold: _Hold, at: datetime) -> int:
        """What the lease of `hold` has cost until `at`: the time for which it held the slot, as a session is billed."""
        return self.cost((at - hold.claimed).total_seconds())

    def redeem(self, ticket: str) -> Grant | None:
        """Take the ticket out of use and return its grant, or None if the ticket is unknown, expired or used."""
        at = self.now()
        body, _, mac = ticket.encode(errors="replace").rpartition(b".")
        if not hmac.compare_digest(mac, self._mac(body).encode()):  # in constant time
            return None
        lease_id, epoch, expiry = body.decode().split(".")
        # Limit: a ticket is good for 100 s.
        if at.timestamp() >= int(expiry):
            return None
        self.expire(at)  # a countdown that is over has released the slot
        # Limit: single-use ticket. The ledger begins the session of a lease once.
        lease = self.ledger.activate(lease_id, int(epoch), at)
        if lease is None:
            return None
        with self._lock:
            self._holds.pop(lease.id, None)  # the conversation begins: no countdown runs
        # Limit: the cap of a session, or what is left of the lease if that is less.
        return Grant(lease.id, lease.epoch, min(SESSION_S, (lease.deadline - at).total_seconds()))

    def ended(self, lease_id: str, reason: str, seconds: float) -> None:
        """Settle the lease of a session that the relay has ended: it is billed the time for which it held the slot,
        from its claim until now, whatever the session did with that time."""
        at = self.now()
        lease = self.ledger.poll(lease_id, at, False)  # read only: the lease of a session does not wait
        held = self.ledger.limits.lease_seconds - (lease.deadline - at).total_seconds()
        self.ledger.settle(lease_id, self.cost(held), at)
        log.info("lease %s ended after %.1f s of session: %s", lease_id, seconds, reason)

    def _mac(self, body: bytes) -> str:
        return hmac.new(self.key, body, "sha256").hexdigest()


@dataclass
class _Hold:
    """The countdown of a lease that is ready while the engine builds its head."""

    claimed: datetime  # when the lease claimed the slot: what it held is billed from then
    since: datetime  # when the countdown began: the estimate of the head counts from then
    phase: str  # choose | wait | press | late
    until: datetime  # the end of the phase: the slot goes `GRACE_S` later, or for `wait` once `late` is over
    cut: datetime  # the slot goes then at the latest: `CUT_S` before the deadline of the lease

    def move(self, at: datetime, building: bool, wait: bool) -> None:
        """Move on to `at`, at which the head is still `building` or not, and the visitor waits for it or not."""
        if self.phase == "wait" and at >= self.until:  # the most to wait for the head: start without it, or go
            self.phase, self.until = "late", self.until + timedelta(seconds=PRESS_S)
        if self.phase in ("choose", "wait") and not building:
            self.phase, self.until = "press", at + timedelta(seconds=PRESS_S)
        elif self.phase == "choose" and wait:  # from the end of `choose` at the latest: a press in its grace
            self.phase, self.until = "wait", min(at, self.until) + timedelta(seconds=HEAD_WAIT_S)

    def over(self, at: datetime) -> bool:
        """Whether the slot goes at `at`: the grace after the end of the phase, or of the `late` after a `wait`, or
        the cut before the deadline of the lease if that is sooner."""
        ends = self.until + timedelta(seconds=(PRESS_S if self.phase == "wait" else 0) + GRACE_S)
        return at >= min(ends, self.cut)


def _whole_seconds(left: timedelta) -> int:
    return math.ceil(left.total_seconds())


async def _request(receive) -> dict | None:
    """Return the request of a POST, `{key, bot}`, or None if the body is not one."""
    body, more = b"", True
    # Limit: the size of a request.
    while more and len(body) <= MAX_BODY_BYTES:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
    if len(body) > MAX_BODY_BYTES:
        return None
    try:
        request = json.loads(body)
    except (ValueError, RecursionError):  # not JSON, not UTF-8, or nested deeper than the interpreter follows
        return None
    if (
        isinstance(request, dict)
        and request.keys() == {"key", "bot"}
        and isinstance(request["key"], str)
        and isinstance(request["bot"], str)
        and 0 < len(request["key"]) <= 64
        and request["key"].isascii()
    ):
        return request
    return None
