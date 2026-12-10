"""Admission: the HTTP API in front of the single slot, and the tickets of the relay (docs/spec/07-serving.md).

A comment that begins with "Limit:" marks the place where a limit of spec 07 is enforced.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from collections.abc import Callable, Collection
from datetime import datetime

from saplex.serve.ledger import Lease, Ledger, Refusal
from saplex.serve.relay import SILENCE_S, Grant

TICKET_S = 60  # a ticket is valid this long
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
        now: Callable[[], datetime],
    ) -> None:
        self.ledger, self.key, self.salt, self.origins, self.cost = ledger, key, salt, origins, cost
        self.bot_check, self.is_open, self.warm, self.building, self.now = bot_check, is_open, warm, building, now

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
            # Limit: opening hours and kill switch.
            if not self.is_open(at):
                return 403, {"reason": "closed"}
            # Limit: bot check.
            if not self.bot_check(request["bot"]):
                return 403, {"reason": "bot"}
            # The address of the visitor goes no further than this line: the ledger keeps the hash.
            visitor = hmac.new(self.salt, scope["client"][0].encode(), "sha256").hexdigest()
            lease = self.ledger.reserve(request["key"], visitor, self.cost(self.ledger.limits.lease_seconds), at)
            return (403, {"reason": lease.reason}) if isinstance(lease, Refusal) else (202, self._session(lease, at))
        lease, at = None, self.now()
        if method == "GET" and path.startswith("/api/session/"):
            # Limit: opening hours and kill switch. While admission is closed, nobody takes the slot from the queue.
            lease = self.ledger.poll(path.removeprefix("/api/session/"), at, self.is_open(at))
        elif method == "DELETE" and path.startswith("/api/session/"):
            lease = self.ledger.cancel(path.removeprefix("/api/session/"), at)
        return (200, self._session(lease, at)) if lease else (404, {"reason": "unknown"})

    def _session(self, lease: Lease, at: datetime) -> dict:
        """Return the session of the lease as the page sees it. While it waits or is ready, `building` is there,
        true, if the engine builds its head: the page then offers no head (spec 07, "The head's switch").

        Nothing else asks the engine to start or makes a ticket. A `Lease` comes out of a transaction of the ledger
        that has committed, so the engine starts for no lease whose claim of the slot is not in the store.
        """
        session = {"id": lease.id, "state": STATES[lease.state]}
        if lease.state == "queued":
            session["position"] = lease.position
        elif lease.state == "reserved" and self.warm():
            body = f"{lease.id}.{lease.epoch}.{int(at.timestamp()) + TICKET_S}"
            session.update(state="ready", ticket=f"{body}.{self._mac(body.encode())}")
        if lease.state in ("queued", "reserved") and self.building():
            session["building"] = True
        return session

    def redeem(self, ticket: str) -> Grant | None:
        """Take the ticket out of use and return its grant, or None if the ticket is unknown, expired or used."""
        at = self.now()
        body, _, mac = ticket.encode(errors="replace").rpartition(b".")
        if not hmac.compare_digest(mac, self._mac(body).encode()):  # in constant time
            return None
        lease_id, epoch, expiry = body.decode().split(".")
        # Limit: a ticket is good for 60 s.
        if at.timestamp() >= int(expiry):
            return None
        # Limit: single-use ticket. The ledger begins the session of a lease once.
        lease = self.ledger.activate(lease_id, int(epoch), at)
        if lease is None:
            return None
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
