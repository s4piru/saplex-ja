"""The gateway: admission and the front of the relay behind one address, built from the settings of a deployment
(docs/spec/07-serving.md, section "Deployment"). The conversation of a session is held by the worker: `forward`
passes its messages on.

Nothing here imports the client of the provider: `saplex.serve.cloud_app` passes in what only the provider knows.
A setting or a secret is read from the environment by its name, and no value of a secret is logged. A comment that
begins with "Limit:" marks the place where a limit of spec 07 is enforced.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
from datetime import datetime, time, timedelta, timezone
from fractions import Fraction
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from saplex.serve.admission import MAX_BODY_BYTES, RESTORE_S, SESSION_S, START_S, TICKET_S, Admission
from saplex.serve.ledger import Ledger, Limits
from saplex.serve.relay import relay_app
from saplex.serve.worker import BUILDING

# The settings of a deployment and what each is when the command of the deployment does not set it: closed.
SETTINGS = {
    "SAPLEX_OPEN": "0",  # the kill switch: admission is open only while this is "1"
    "SAPLEX_HOURS": "",  # the opening hours in Japan time, as "19:00-23:00"; empty is the whole day
    "SAPLEX_ORIGINS": "",  # the origins of the page that may call the gateway, separated by commas
    "SAPLEX_CLIENT_HEADER": "x-forwarded-for",  # where the proxy of the provider names the address of the visitor
    # Limits of the ledger for a test of the caps (docs/reports/M6-03-tests.md); empty is the limit of spec 07.
    "SAPLEX_DAY_CENTS": "",  # the cap of a day in cents; empty: the price of 60 GPU-minutes of the worker's host
    "SAPLEX_MONTH_CENTS": "",  # the cap of a month in cents; empty: 10000
    "SAPLEX_VISITOR_SESSIONS": "",  # the sessions of one visitor a day; empty: 2
    "SAPLEX_RECORD": "0",  # "1": the worker of the paper engine keeps its conversations (`recording`)
    "SAPLEX_HEAD": "",  # the head pack of the paper engine, which the visitor may choose; empty offers no choice
    # Limits of a session for a measurement that needs longer ones (`scripts/check_live.py`). Each is read where its
    # module is imported, in the environment of the process.
    "SAPLEX_SESSION_S": "",  # the cap of a session in seconds; empty: 60 (`saplex.serve.admission.SESSION_S`)
    "SAPLEX_SILENCE_S": "",  # the seconds without user speech that end one; empty: 20 (`saplex.serve.relay.SILENCE_S`)
}
# The secrets of a deployment, in the secret store of the provider.
SECRETS = (
    "SAPLEX_TICKET_KEY",  # key of the HMAC of the tickets
    "SAPLEX_VISITOR_SALT",  # key of the HMAC that turns the address of a visitor into the visitor hash
    "SAPLEX_LEDGER_DSN",  # connection string of the store of the ledger
    "SAPLEX_WORKER_KEY",  # the proxy token that opens the worker: its ID
    "SAPLEX_WORKER_SECRET",  # and its secret
    "SAPLEX_TURNSTILE_SECRET",  # secret key of the bot check
)

IDLE_S = 180  # the worker stops this long after its last request, and is billed until then
# The provider stops a server by its HTTP requests: an open WebSocket keeps none (seen on 2026-12-07, issue #19).
PING_S = 30.0  # so the gateway asks the worker this often while it holds a conversation there
FRONT_IDLE_S = TICKET_S + int(SESSION_S) + 60  # and stops itself only when a ticket and its session are over
FRONT_GRACE_S = int(SESSION_S) + 30  # with this long for what is in flight then: a session, should it stop sooner
TEARDOWN_S = 20  # and for its end: the provider billed 10 to 20 s more than a job ran (docs/reports/M1b-02-baseline.md)
SWEEP_S = 60.0  # between two sweeps of the ledger
EXPIRE_S = 1.0  # and between two looks at the countdowns of admission
WARM_S = 2.0  # `warm` waits this long for the worker; the proxy answers at once while no container is ready
BOT_S = 3.0  # and the bot check this long for its verdict
DIAL_S = 5.0  # the handshake of a connection to the worker ends within this time
HANGUP_S = 1.0  # and its close within this one, or the connection is cut off
SITEVERIFY = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
JST = timezone(timedelta(hours=9))  # Japan has no daylight saving time

log = logging.getLogger(__name__)


def build(environ, db, worker: str, usd_per_second: Fraction, cold_s: float):
    """Return the ASGI app of the gateway of a deployment.

    environ         the environment: the settings and the secrets named above
    db              the store of the ledger, a DB-API connection
    worker          the address of the worker, which opens only to the proxy token of the secrets
    usd_per_second  the price of the host of the worker
    cold_s          the seconds that the worker may take to start: a lease has them, the 100 s of a ticket and the
                    60 s of a session
    """
    for name in SECRETS:
        if not environ[name]:  # an empty salt, for one, would let a reader of the store find the addresses
            raise ValueError(f"the secret {name} is empty")
    origins = frozenset(filter(None, environ["SAPLEX_ORIGINS"].split(",")))
    token = proxy_token(environ)

    def cost(seconds: float) -> int:
        # Limit: integer cents, and never less than the provider bills: the idle time and the end are counted in.
        return math.ceil(100 * usd_per_second * Fraction(seconds + IDLE_S + TEARDOWN_S))

    def now() -> datetime:
        return datetime.now(timezone.utc)

    # Whether the worker builds its head behind its start: what its last answer said. A worker with a head pack that
    # does not answer has not built it, as on a cold start, which always ends with the head still to build.
    headed = bool(environ["SAPLEX_HEAD"])
    building = [headed]

    def ask() -> str | None:
        """Ask the worker by HTTP: that starts it, and keeps it. Return None if it answered, or else what came in
        place of its answer: a status of the proxy, or the name of an error. An answer says whether the worker
        builds its head (`building`)."""
        try:
            with urlopen(Request(worker, headers=token), timeout=WARM_S) as answer:
                building[0] = answer.read() == BUILDING
            return None
        except HTTPError as error:
            failed = str(error.code)
        except OSError as error:
            failed = type(error).__name__
        building[0] |= headed
        return failed

    def warm() -> bool:
        failed = ask()
        if failed and failed.isdigit() and failed != "503":  # 503: no container is ready, and one is asked for
            log.warning("the worker answered %s", failed)
        return not failed

    # Limit: 60 GPU-minutes a day, as cents at the price of the host of the worker; $100 a month and two sessions
    # of a visitor a day are the defaults of `Limits`. A deployment that tests the caps names others.
    named = {"day_cents": "SAPLEX_DAY_CENTS", "month_cents": "SAPLEX_MONTH_CENTS"}
    named = {field: int(environ[name]) for field, name in named.items() if environ[name]}
    if environ["SAPLEX_VISITOR_SESSIONS"]:
        named["visitor_sessions"] = int(environ["SAPLEX_VISITOR_SESSIONS"])
    limits = Limits(
        **{"day_cents": math.ceil(360_000 * usd_per_second), **named}, lease_seconds=cold_s + TICKET_S + SESSION_S
    )
    ledger = _Serial(Ledger(db, limits))
    admission = Admission(
        ledger,
        key=environ["SAPLEX_TICKET_KEY"].encode(),
        salt=environ["SAPLEX_VISITOR_SALT"].encode(),
        origins=origins,
        cost=cost,
        bot_check=turnstile(environ["SAPLEX_TURNSTILE_SECRET"]),
        is_open=opening(environ["SAPLEX_OPEN"], environ["SAPLEX_HOURS"]),
        warm=warm,
        building=lambda: building[0],
        start_s=RESTORE_S if snapped(environ) else START_S[headed],
        now=now,
    )
    relay = relay_app(
        forward(worker.replace("http", "ws", 1), token, ask),
        origins=origins,
        redeem=admission.redeem,
        slot_epoch=ledger.slot_epoch,
        ended=admission.ended,
    )
    sweeps = {SWEEP_S: lambda: ledger.reap(now()), EXPIRE_S: lambda: admission.expire(now())}
    return route(admission, relay, sweeps, environ["SAPLEX_CLIENT_HEADER"].lower().encode())


def proxy_token(environ) -> dict:
    """Return the headers that open the worker: the proxy token of the secrets, refused if it is not one word."""
    key, secret = environ["SAPLEX_WORKER_KEY"], environ["SAPLEX_WORKER_SECRET"]
    # One word each: the HTTP client quotes a header value with a line end in its error.
    if [key] != key.split() or [secret] != secret.split():
        raise ValueError("SAPLEX_WORKER_KEY or SAPLEX_WORKER_SECRET is empty or has white space in it")
    return {"Modal-Key": key, "Modal-Secret": secret}


def snapped(environ) -> bool:
    """Whether the worker starts from its memory snapshot: that of the paper engine, with `SAPLEX_SNAPSHOT` "1"
    (`saplex.serve.cloud_app`, decision 0138); unset, it is off."""
    return environ.get("SAPLEX_ENGINE") == "paper_ja" and environ.get("SAPLEX_SNAPSHOT") == "1"


def recording(environ) -> bool:
    """Whether the worker keeps its conversations, for the owner's own sessions (`saplex.serve.recordings`).

    Limit: a public visitor is never recorded. With SAPLEX_RECORD and SAPLEX_OPEN both "1" this raises, where the
    deployment is made and where a worker starts: nothing of such a deployment runs."""
    if environ.get("SAPLEX_RECORD", "0") != "1":
        return False
    if environ.get("SAPLEX_OPEN", "0") == "1":
        raise ValueError("SAPLEX_RECORD=1 with SAPLEX_OPEN=1: an open deployment records nobody")
    return True


def log_to(stream, form: str = "%(message)s") -> logging.Handler:
    """Write the log of the package to `stream`, each line as `form`, and return the handler that does. The lines
    at INFO are those of a conversation's end, in the relay and here; not those of admission, which name a lease."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(form))
    logging.getLogger("saplex").addHandler(handler)
    for name in (__name__, relay_app.__module__):
        logging.getLogger(name).setLevel(logging.INFO)
    return handler


def forward(url: str, headers: dict, ping):
    """Return `converse` of `relay_app` for the worker at `url`: one connection to it per session, opened with
    `headers` (docs/spec/07-serving.md, section "Worker link").

    The worker is told what the ticket grants and holds the conversation. From then on the messages of the browser
    go to the worker and those of the worker to the browser, each way as they come: neither waits for the other,
    so the time of the way to the worker delays a session and does not pace it. The reason of the session is the
    one of the `closed` of the worker; `engine` if the worker is not reached or goes without one. Meanwhile `ping`
    (an HTTP request to the worker: None if it was answered, or else the name of what failed) is called in a thread,
    at once and then every PING_S: the requests keep the worker from stopping under the conversation. The end is
    one line of the log, of numbers only: how the messages of either direction came.
    """

    async def converse(grant, began, receive, send) -> str:
        try:
            worker = await dial(url, headers)
        except Exception as error:  # whatever the client raises: a refusal of the proxy, no route, no answer in time
            log.warning("the worker is not reached: %s", type(error).__name__)  # the name only: no address, no key
            return "engine"
        loop = asyncio.get_running_loop()
        left = began + grant.seconds - loop.time()
        came, went = _Flow(loop.time), _Flow(loop.time)  # from the browser, from the worker
        pings = [0, 0]  # sent, answered
        granted = json.dumps({"epoch": grant.epoch, "seconds": left, "head": grant.head})
        up = asyncio.ensure_future(_up(worker, granted, receive, came))
        down = asyncio.ensure_future(_down(worker, send, went))
        kept = asyncio.ensure_future(_keep(ping, pings))
        reason = "cut off"  # from outside: the cap of the session
        try:
            await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            reason = down.result() if down.done() else up.result() or await down
            return reason
        except OSError:  # of a `send` to the browser, which has gone
            reason = "disconnect"
            raise
        finally:
            log.info(
                "forwarded: %s after %.1f s; %d messages of the browser, the largest gap %.0f ms at %.1f s; %d of the"
                " worker, the largest gap %.0f ms at %.1f s; %d pings, %d answered",
                reason,
                loop.time() - began,
                came.count,
                1000 * came.gap,
                came.at - began,
                went.count,
                1000 * went.gap,
                went.at - began,
                *pings,
            )
            kept.cancel()
            up.cancel()
            down.cancel()
            # At once: a connection that stays open keeps the worker, and its bill, running. Limit: a close that
            # waits for a way that takes no more (a browser that has stopped reading backs it up) is cut off.
            try:
                await asyncio.wait_for(worker.close(), HANGUP_S)
            except asyncio.TimeoutError:
                worker.transport.abort()

    return converse


class _Flow:
    """How the messages of one direction came: how many, and the longest time between two of them and its end."""

    def __init__(self, clock) -> None:
        self.count, self.gap, self.at, self._last, self._clock = 0, 0.0, clock(), None, clock

    def note(self) -> None:
        now = self._clock()
        if self._last is not None and now - self._last > self.gap:
            self.gap, self.at = now - self._last, now
        self.count, self._last = self.count + 1, now


async def _keep(ping, pings: list) -> None:
    """Call `ping` in a thread now and every PING_S after its answer, until cancelled, and count in `pings` those
    sent and those answered. One that fails is a line of the log and ends nothing."""
    while True:
        pings[0] += 1
        failed = await asyncio.to_thread(ping)
        if failed:
            log.warning("a ping of the worker failed: %s", failed)
        pings[1] += not failed
        await asyncio.sleep(PING_S)


async def _up(worker, granted: str, receive, came: _Flow) -> str | None:
    """Send `granted` to the worker, and then every message of the browser. Return `disconnect` when the browser
    has left, or None when the worker takes no more: `_down` then finds the reason."""
    data = granted
    while True:
        try:
            await worker.send(data)
        except Exception:
            return None
        message = await receive()
        if message["type"] != "websocket.receive":
            return "disconnect"
        came.note()
        data = message["text"] if message.get("bytes") is None else message["bytes"]


async def _down(worker, send, went: _Flow) -> str:
    """Send every message of the worker to the browser until the worker says `closed`, and return its reason."""
    while True:
        try:
            data = await worker.recv()
        except Exception as error:  # the connection ended without `closed`: the worker or the way to it broke
            log.warning("the worker is gone: %s", type(error).__name__)
            return "engine"
        went.note()
        if isinstance(data, bytes):
            await send({"type": "websocket.send", "bytes": data})
        elif (told := json.loads(data))["type"] == "closed":
            return told["reason"]
        else:
            await send({"type": "websocket.send", "text": data})


class _Serial:
    """The ledger for the threads of the gateway: one call at a time, because the store is one connection."""

    def __init__(self, ledger: Ledger) -> None:
        self._ledger, self._lock = ledger, threading.Lock()

    def __getattr__(self, name):
        value = getattr(self._ledger, name)
        if not callable(value):  # `limits`
            return value

        def call(*args):
            with self._lock:
                return value(*args)

        return call


def route(admission, relay, sweeps: dict, client_header: bytes):
    """Return the ASGI app of the gateway: an HTTP request goes to `admission`, a WebSocket at /ws to `relay`.

    `admission` answers each request in a thread and each sweep runs in one: what they wait for (the store, the bot
    check, the worker) does not hold up the event loop, on which the relay passes the messages of a conversation
    on. A request without `client_header` is not a visitor's (the probe of the provider sends such): it is
    answered with 200 and reaches nothing.

    sweeps         seconds -> what is called that often while the server runs: `Ledger.reap`, which settles the
                   leases past their deadline, once a minute, and `Admission.expire`, which releases the slot of a
                   countdown that is over, every second
    client_header  the header, in lower case, whose last entry is the address of the visitor as the proxy of the
                   provider saw it. Admission finds it in `scope["client"]`; an earlier entry is what the visitor sent.
    """

    async def app(scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await receive()  # lifespan.startup
            running = [asyncio.ensure_future(_sweep(call, every)) for every, call in sweeps.items()]
            await send({"type": "lifespan.startup.complete"})
            await receive()  # lifespan.shutdown
            for sweep in running:
                sweep.cancel()
            await send({"type": "lifespan.shutdown.complete"})
        elif scope["type"] == "http":
            headers = dict(scope["headers"])
            if client_header not in headers:
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b""})
                return
            address = headers[client_header].decode("latin-1").rpartition(",")[2].strip()
            body, more, answer = b"", True, []
            while more and len(body) <= MAX_BODY_BYTES:  # admission refuses a longer one
                message = await receive()
                body, more = body + message.get("body", b""), message.get("more_body", False)

            async def read() -> dict:
                return {"type": "http.request", "body": body}

            async def write(message) -> None:
                answer.append(message)

            await asyncio.to_thread(asyncio.run, admission({**scope, "client": (address, 0)}, read, write))
            for message in answer:
                await send(message)
        elif scope["path"] == "/ws":
            await relay(scope, receive, send)
        else:
            await receive()  # websocket.connect
            await send({"type": "websocket.close"})  # the server answers the handshake with 403

    return app


async def _sweep(call, every: float) -> None:
    """Limit: every lease has its deadline, and every countdown its end. Call `call` every `every` seconds, so that
    the books are current when nobody asks; a sweep that fails is logged and the next one is tried."""
    while True:
        await asyncio.sleep(every)
        try:
            await asyncio.to_thread(call)
        except Exception:
            log.exception("a sweep failed")


def opening(switch: str, hours: str):
    """Return `is_open` of admission. Limit: the kill switch and the opening hours.

    Admission is open while `switch` is "1" and the time in Japan is within `hours`: "19:00-23:00" is from 19:00
    until just before 23:00, "22:00-01:00" goes over midnight, and "" is the whole day.
    """
    first, last = (time.fromisoformat(part) for part in hours.split("-")) if hours else (time.min, time.min)

    def is_open(at: datetime) -> bool:
        clock = at.astimezone(JST).time()
        return switch == "1" and (first <= clock < last if first < last else not last <= clock < first)

    return is_open


def turnstile(secret: str):
    """Return `bot_check` of admission. Limit: the bot check.

    Turnstile says whether the token is one that its widget gave to a visitor of the page; without its yes the
    answer is no. Only the token is sent: the address of the visitor is not.
    """

    def bot_check(token: str) -> bool:
        form = urlencode({"secret": secret, "response": token}).encode()
        try:
            with urlopen(Request(SITEVERIFY, form), timeout=BOT_S) as answer:
                return json.load(answer).get("success") is True
        except (OSError, ValueError):
            return False

    return bot_check


async def dial(url: str, headers: dict):
    """Return a new WebSocket connection to the worker. websockets comes with the extra `serve`."""
    from websockets.asyncio.client import connect

    return await connect(url, additional_headers=headers, compression=None, open_timeout=DIAL_S, close_timeout=HANGUP_S)
