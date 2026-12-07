"""Check the stack of the demo inside one container of the provider, without a deployment
(docs/reports/M1b-05-deploy.md, "Before the next session").

    MODAL_PROFILE=saplex-demo modal run scripts/check_stack.py

The app of this script is one plain function: no server, no web endpoint, no tunnel, nothing that is reached from
outside. Its container serves the worker (the fake engine) and the gateway on the loopback interface, the gateway
on the real store of the ledger with admission open for an origin of its own, and is the visitor of
`smoke_deploy.py visit` four times: for 40 s straight, with a count of the requests by which the gateway keeps the
worker awake meanwhile; for 40 s with 150 ms on each way between the gateway and the worker; for 40 s with a
microphone that sends in bursts of 0.24 s, inside the 0.4 s of slack of the relay; and with bursts of 0.5 s, which
the relay must end with `stale`. It also times the transactions of the ledger, sends a request as the probe of the
provider does, and prints the line that the worker and the gateway log at the end of each conversation.

A line begins with `ok` or `FAIL`, and the status of the command is 1 if any check failed. The secrets are read in
the container only, and no value of one is printed. One core for about three minutes: under a cent. Each of the
four sessions is a lease of the real ledger with a visitor of its own, and books a cent on its day and its month:
the day of the fake engine has 6, so the check needs a day that holds at most 2 (one that holds 3 already fails it
with `budget`), and the rows stay until the test store is started again (docs/reports/M1b-05-deploy.md, step 8).
"""

import asyncio
import contextlib
import io
import json
import logging
import os
import random
import statistics
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import modal
import smoke_deploy

from saplex import locks
from saplex.serve import gateway, store
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.ledger import Ledger, Limits
from saplex.serve.protocol import MAX_CONTROL_BYTES
from saplex.serve.worker import worker_app

SECRET = "saplex-demo"  # the Modal Secret with the keys `saplex.serve.gateway.SECRETS`
LOCKS = "/root/locks"  # where the image holds the directory `locks` of the repository
ORIGIN = "https://check-stack.invalid"  # the one origin that the gateway of the check lets in
PASSES = "1x0000000000000000000000000000000AA"  # the public test key of Turnstile that says yes to every token
SECONDS = 40.0  # of each session: the second ping of the gateway is sent after 30 s
DELAY_S = 0.15  # on each way between the gateway and the worker, in the second session
# How long the microphone of the third and of the fourth session holds its packets back. Input waits as long as its
# burst and what is short of a frame: 0.24 s are three frames and leave 0.16 s of the slack for a shared core
# (0.3 s would leave 0.04 s), and 25 packets at once are more than the 0.4 s that the relay keeps.
BURST_S, LONG_BURST_S = 0.24, 0.5
WORKER, SLOW_WORKER, GATEWAY, SLOW_GATEWAY = 8001, 8002, 8003, 8004  # ports on the loopback interface
COLD_S = 60  # what a lease gives the worker of the fake engine to start (`saplex.serve.cloud_app.ENGINES`)

# The pinned versions of `saplex.serve.cloud_app`, for the same servers.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("uvicorn==0.55.0", "websockets==16.1.1", "numpy==2.5.5", "psycopg[binary]==3.3.9")
    .add_local_python_source("saplex", "smoke_deploy")
    .add_local_dir(Path(__file__).resolve().parents[1] / "locks", LOCKS)
)
app = modal.App("saplex-check-stack", image=image, tags={"task": "M1b-05"})


def settings(environ) -> dict:
    """Return the environment of the gateway of the check: the secrets of `environ` and an open admission for
    ORIGIN. Two secrets are not used: the bot check has the test key, and the worker, on the loopback interface,
    is opened by no token."""
    secrets = {name: environ[name] for name in gateway.SECRETS}
    made_up = {"SAPLEX_WORKER_KEY": "wk-check", "SAPLEX_WORKER_SECRET": "ws-check", "SAPLEX_TURNSTILE_SECRET": PASSES}
    return {**gateway.SETTINGS, **secrets, **made_up, "SAPLEX_OPEN": "1", "SAPLEX_ORIGINS": ORIGIN}


def timings(db) -> None:
    """Print the median time of the two transactions of the ledger that change nothing, five of each."""
    ledger = Ledger(db, Limits(day_cents=0, lease_seconds=0.0))  # neither transaction reads the limits

    def median(call) -> float:
        took = []
        for _ in range(5):
            at = time.monotonic()
            call()
            took.append(1000 * (time.monotonic() - at))
        return statistics.median(took)

    print(f"      the ledger: slot_epoch takes {median(ledger.slot_epoch):.0f} ms (median of 5)")
    print(
        f"      the ledger: reap takes {median(lambda: ledger.reap(datetime.now(timezone.utc))):.0f} ms (median of 5)"
    )


def serve(asgi, port: int, **how) -> None:
    """Serve the ASGI app at `port` of the loopback interface from a thread, and return once the server listens."""
    import uvicorn

    config = uvicorn.Config(asgi, host="127.0.0.1", port=port, access_log=False, log_level="warning", **how)
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    began = time.monotonic()
    while not server.started:
        if time.monotonic() - began > 10:
            raise RuntimeError(f"no server listens at port {port}")
        time.sleep(0.05)


async def late(reader, writer, delay: float) -> None:
    """Pass what `reader` gives on to `writer`, each piece `delay` seconds after it came and in its order, and
    close `writer` as long after the end of `reader`."""
    loop = asyncio.get_running_loop()
    pieces = asyncio.Queue()

    async def write() -> None:
        while True:
            due, piece = await pieces.get()
            await asyncio.sleep(due - loop.time())
            if not piece:
                return writer.close()
            writer.write(piece)

    writing = asyncio.ensure_future(write())
    while True:
        try:
            piece = await reader.read(65536)
        except OSError:  # the connection broke: its end, for the other side
            piece = b""
        pieces.put_nowait((loop.time() + delay, piece))
        if not piece:
            return await writing


def slow(port: int, to: int, delay: float) -> None:
    """Listen at `port` of the loopback interface, from a thread, and pass every connection on to the port `to`,
    `delay` seconds late in either direction. Return once it listens."""
    listening = threading.Event()

    async def connection(reader, writer) -> None:
        there_reader, there_writer = await asyncio.open_connection("127.0.0.1", to)
        await asyncio.gather(late(reader, there_writer, delay), late(there_reader, writer, delay))

    async def listen() -> None:
        async with await asyncio.start_server(connection, "127.0.0.1", port) as server:
            listening.set()
            await server.serve_forever()

    threading.Thread(target=asyncio.run, args=(listen(),), daemon=True).start()
    if not listening.wait(10):
        raise RuntimeError(f"nothing listens at port {port}")


def counted(asgi, seen: dict):
    """Return the ASGI app `asgi`, which also counts in `seen["pings"]` the HTTP requests that reach it while a
    WebSocket is open there: for a worker, the requests of the gateway that holds a conversation."""

    async def app(scope, receive, send) -> None:
        if scope["type"] == "http":
            seen["pings"] += seen["open"] > 0
        seen["open"] += scope["type"] == "websocket"
        try:
            await asgi(scope, receive, send)
        finally:
            seen["open"] -= scope["type"] == "websocket"

    return app


def attempt(step, *args) -> bool:
    """Run a step of the check and return whether it ran to its end. One that stops or raises is a line that fails."""
    try:
        step(*args)
    except SystemExit as error:  # `smoke_deploy.visit` stops with a line of its own
        print(error)
    except Exception as error:  # its text is not printed: it may quote an address or a key
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(f"FAIL  {type(error).__name__} at {Path(frame.filename).name}:{frame.lineno}")
    else:
        return True
    return False


def session(port: int, hold: float = 0.0, ends: str = "end") -> None:
    """Be one visitor of the gateway at `port`, with an address of its own: a visitor has two sessions a day. With
    `hold` its microphone sends in bursts that long, and the session must end with `ends`."""
    address = f"198.18.{random.randrange(256)}.{random.randrange(1, 255)}"  # of the range for benchmarks
    smoke_deploy.visit(f"http://127.0.0.1:{port}", ORIGIN, smoke_deploy.DUMMY, SECONDS, address, hold, ends)


def pinged(seen: dict) -> None:
    text = f"{seen['pings']} requests of the gateway reached the worker while it held the conversation"
    smoke_deploy.check(seen["pings"] >= 2, f"{text} (one at its start, then one every {gateway.PING_S:.0f} s)")


def probe(port: int) -> None:
    status = smoke_deploy.ask("GET", f"http://127.0.0.1:{port}/", {})[0]
    smoke_deploy.check(status == 200, f"a request without X-Forwarded-For, as the probe sends one, gets {status}")


def stack(seen: dict) -> None:
    """Serve the worker and two gateways: one that reaches the worker straight, one through the slow way. The
    worker counts in `seen` the requests of a gateway that holds a conversation there."""
    environ = settings(os.environ)
    price = locks.usd_per_second(json.loads(Path(LOCKS, "prices.json").read_text(encoding="utf-8")), None, 1, 1)
    worker = counted(worker_app(FakeEngine(), "none", str), seen)
    serve(worker, WORKER, lifespan="off", ws_max_size=MAX_CONTROL_BYTES)
    slow(SLOW_WORKER, WORKER, DELAY_S)
    for port, worker in ((GATEWAY, WORKER), (SLOW_GATEWAY, SLOW_WORKER)):
        db = store.connect(environ["SAPLEX_LEDGER_DSN"])  # a connection each: a ledger takes one call at a time
        front = gateway.build(environ, db, f"http://127.0.0.1:{worker}", price, COLD_S)
        serve(front, port, ws_max_size=MAX_CONTROL_BYTES)


def check() -> list:
    """Run the check in this process and return its lines."""
    out, seen = io.StringIO(), {"open": 0, "pings": 0}
    logged = gateway.log_to(
        out, "      %(message)s"
    )  # the end of each conversation, as the worker and the gateway saw it
    with contextlib.redirect_stdout(out):
        region, cloud = os.environ.get("MODAL_REGION", "unknown"), os.environ.get("MODAL_CLOUD_PROVIDER", "unknown")
        print(f"      the container runs in the region {region} of the cloud {cloud}")
        attempt(lambda: timings(store.connect(os.environ["SAPLEX_LEDGER_DSN"])))
        if attempt(stack, seen):  # without its servers a visitor would wait ten minutes for an answer
            print(f"      a session of {SECONDS:.0f} s, the worker reached straight:")
            attempt(session, GATEWAY)
            attempt(pinged, seen)
            attempt(probe, GATEWAY)
            print(f"      a session of {SECONDS:.0f} s, {1000 * DELAY_S:.0f} ms on each way to the worker and back:")
            attempt(session, SLOW_GATEWAY)
            print(f"      a session of {SECONDS:.0f} s, the microphone in bursts of {BURST_S:.2f} s: inside the slack")
            attempt(session, GATEWAY, BURST_S)
            print(f"      a session with the microphone in bursts of {LONG_BURST_S:.2f} s: `stale` is its end")
            attempt(session, GATEWAY, LONG_BURST_S, "stale")
    logging.getLogger("saplex").removeHandler(logged)
    return out.getvalue().splitlines()


@app.function(
    secrets=[modal.Secret.from_name(SECRET, required_keys=list(gateway.SECRETS))], cpu=1, memory=1024, timeout=600
)
def check_job() -> list:
    return check()


@app.local_entrypoint()
def main():
    lines = check_job.remote()
    print("\n".join(lines))
    if any(line.startswith("FAIL") for line in lines):
        raise SystemExit(1)
