"""Check a deployment of the demo from outside (docs/reports/M1b-05-deploy.md says when, and what it costs).

    python scripts/smoke_deploy.py worker <address of the worker>
    python scripts/smoke_deploy.py visit <address of the gateway> --origin <origin of the page>

`worker` needs the proxy token in SAPLEX_WORKER_KEY and SAPLEX_WORKER_SECRET, the `modal` command of the profile
that deployed, and a worker without a container (4 minutes after its last request). It checks that a request and a
WebSocket handshake without the token are refused with 401 and start no container, measures the cold start with
the token, and holds a conversation of 4 s with the worker as the gateway does.

`visit` needs the connection string of the ledger in SAPLEX_LEDGER_DSN and an open admission. It is one visitor:
it asks for a session, waits for its ticket, speaks a tone for 50 s in real time (a session has 60 s from its
ticket on, and the relay ends a longer one with `deadline`), ends the session, and reads in
the ledger that the lease is settled. Before it speaks it measures what a transaction of the ledger costs a poll.
A session that ends without `closed` is named by its close code: 1006 is how a server that the provider stops shows.

Both say how long after the end of a frame of the tone its answer came: the time of the way there and back.

`worker` and `refused` count the containers of the app `saplex-demo`: for a deployment under another name, set
SAPLEX_APP as its `modal deploy` had it, or a container that starts there is not seen.

A line begins with `ok` or `FAIL`, and the status of the command is 1 if any check failed. No secret, ticket or
session ID is printed. The packages of the extra `serve` are needed.
"""

import argparse
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from saplex.serve import gateway, store
from saplex.serve.protocol import MIC, MIC_SAMPLES, SAMPLE_RATE, VERSION, pack_audio, pack_control, unpack_audio

APP = os.environ.get("SAPLEX_APP", "saplex-demo")  # the app whose containers are counted
WORKER_S = 4.0  # the conversation with the worker
QUIET_S = 20  # between the refused requests and the second look at the containers
START_S = 600  # a worker or a session that is not ready by then has failed
MIN_S, MAX_S = 0.06, 0.24  # what waits in the playout of the page before it is played (web/site/playout-worklet.js)
PAGE = Path(__file__).resolve().parent.parent / "web/site/app.js"  # its `limits` are what the notice of the page says
DUMMY = "XXXX.DUMMY.TOKEN.XXXX"  # the token that the test keys of Turnstile accept and a real key refuses


def check(ok: bool, text: str) -> bool:
    print(("ok    " if ok else "FAIL  ") + text)
    return bool(ok)


def tone(first: int, samples: int) -> np.ndarray:
    """Return int16 samples of a 440 Hz tone at a quarter of full scale, from sample `first` of its stream."""
    return np.round(8192 * np.sin(2 * np.pi * 440 * np.arange(first, first + samples) / SAMPLE_RATE)).astype(np.int16)


def ask(method: str, url: str, headers: dict, body=None):
    """Send one HTTP request. Return the status and the answer as JSON, or None for an answer that is not JSON.

    The status is 0 if no answer came within 10 s.
    """
    data = None if body is None else json.dumps(body).encode()
    try:
        with urlopen(Request(url, data, headers, method=method), timeout=10) as answer:
            status, raw = answer.status, answer.read()
    except HTTPError as error:
        status, raw = error.code, error.read()
    except OSError:
        return 0, None
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


def dial(url: str, headers: dict):
    """Return a new WebSocket connection, with the waits of the gateway for its handshake and its close."""
    from websockets.sync.client import connect

    return connect(
        url,
        additional_headers=headers,
        compression=None,
        open_timeout=gateway.DIAL_S,
        close_timeout=gateway.HANGUP_S,
    )


def handshake(url: str) -> int:
    """Return the status with which a WebSocket handshake without a token is refused, or 101 if it is accepted."""
    from websockets.exceptions import InvalidStatus

    try:
        dial(url, {}).close()
    except InvalidStatus as error:
        return error.response.status_code
    return 101


def containers() -> set:
    """Return the IDs of the running containers of the app, as the profile of the `modal` command sees them."""
    listed = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, check=True)
    return {row["container_id"] for row in json.loads(listed.stdout) if row["app_name"] == APP}


def worker(url: str) -> list:
    token = gateway.proxy_token(os.environ)
    before = containers()
    status = ask("GET", url, {})[0]
    ok = [check(status == 401, f"a request without a proxy token is answered with {status} (401: refused)")]
    status = handshake(url.replace("http", "ws", 1))
    ok.append(check(status == 401, f"a WebSocket handshake without a proxy token is answered with {status}"))
    time.sleep(QUIET_S)
    started = len(containers() - before)
    ok.append(check(not started, f"{started} container(s) of {APP} started in the {QUIET_S} s after these requests"))

    began = time.monotonic()
    status = ask("GET", url, token)[0]
    # 503 is the proxy without a container. A worker that was running would make the three lines above say nothing.
    cold = check(status == 503, f"the first request with the token is answered with {status} (503: no container)")
    while status in (503, 0) and time.monotonic() - began < START_S:
        time.sleep(1)
        status = ask("GET", url, token)[0]
    if status != 200:
        raise SystemExit(f"FAIL  the worker is not ready {time.monotonic() - began:.0f} s later: it answers {status}")
    if cold:
        print(f"      cold start: {time.monotonic() - began:.1f} s from that request to the first 200")
    ok.append(cold)

    try:
        socket = dial(url.replace("http", "ws", 1), token)
        # What the gateway says first (docs/spec/07-serving.md, "Worker link"): the seed, and the seconds left.
        found = summary(converse(socket, json.dumps({"epoch": 0, "seconds": 60.0}), WORKER_S))
        socket.close()
    except Exception as error:  # whatever the client or the proxy raises: the line names it
        ok.append(check(False, f"a conversation over a WebSocket with the token: {type(error).__name__}: {error}"))
        return ok
    engine = found["ready"] and f"{found['ready']['engine']} {found['ready']['revision']}"
    ok.append(check(found["ready"], f"the worker is ready with the engine {engine} after {found['ready_s']:.2f} s"))
    ok.append(check(found["seconds"] >= WORKER_S - 1, f"{WORKER_S:.0f} s of a tone went up and {heard(found)}"))
    ok.append(check(found["reason"] == "end", f"the worker closed the conversation with {ending(found)}"))
    return ok


def converse(socket, first: str, seconds: float, hold: float = 0.0, voice=tone) -> list:
    """Hold one session on the connection `socket` and return every message that came, each with the seconds
    since `first` was sent.

    Say `first` (the `hello` of a browser to the relay, or what the gateway says to the worker), wait for `ready`,
    send `voice` (a tone, or what gives the int16 samples from a sample of the stream on, as `tone` does) in
    packets of 20 ms, each at its time, for `seconds`, and say `end`. With `hold`, the packets of
    that many seconds leave together, at the time of the last of them: a microphone that sends in bursts. The
    session is over when the other end says `closed` or closes the connection; a connection that closes without
    `closed` leaves its close code as the last entry (1006: it was cut off, as under a server that is stopped).
    """
    from websockets.exceptions import ConnectionClosed

    heard, sent = [], time.monotonic()

    def listen(wait: float) -> bool:  # until nothing comes for `wait` seconds; True when `closed` has come
        try:
            while not (heard and isinstance(heard[-1][1], str) and json.loads(heard[-1][1])["type"] == "closed"):
                message = socket.recv(wait)
                heard.append((time.monotonic() - sent, message))
        except TimeoutError:
            return False
        return True

    try:
        socket.send(first)
        message = socket.recv(10)  # `ready`: the worker has started a conversation
        began = time.monotonic()
        heard.append((began - sent, message))
        burst = max(1, round(hold * SAMPLE_RATE / MIC_SAMPLES))  # packets that leave together
        for seq in range(round(seconds * SAMPLE_RATE / MIC_SAMPLES)):
            leaves = (seq // burst + 1) * burst - 1  # with the last packet of its burst
            time.sleep(max(0.0, began + leaves * MIC_SAMPLES / SAMPLE_RATE - time.monotonic()))
            socket.send(pack_audio(MIC, seq, seq * MIC_SAMPLES, voice(seq * MIC_SAMPLES, MIC_SAMPLES)))
            if listen(0):
                return heard
        socket.send(pack_control("end"))
        listen(10)
    except ConnectionClosed as error:
        try:
            listen(0)  # what was said before the connection closed
        except ConnectionClosed:
            pass
        if not (heard and isinstance(heard[-1][1], str) and json.loads(heard[-1][1])["type"] == "closed"):
            heard.append((time.monotonic() - sent, error.rcvd.code if error.rcvd else 1006))
    return heard


def session(url: str, headers: dict, epoch: int, seconds: float, voice=tone) -> tuple:
    """One conversation with the worker at `url`, as the gateway holds one: `seconds` of `voice` with the seed
    `epoch`. Returns its `summary` and the tokens that came, each as (frame, id, text)."""
    socket = dial(url, headers)
    try:
        heard = converse(socket, json.dumps({"epoch": epoch, "seconds": seconds + 4.0}), seconds, voice=voice)
    finally:
        socket.close()
    told = (json.loads(message) for _, message in heard if isinstance(message, str))
    return summary(heard), [(said["frame"], said["id"], said["text"]) for said in told if said["type"] == "token"]


def lost(packets: list) -> float:
    """The seconds of the agent's audio that the page would not play as they were sent, for `packets` as (the time
    it came, its seconds of audio). It is the queue of web/site/playout-worklet.js: a packet that finds it empty
    puts MIN_S of silence before itself, and when more than MAX_S wait, the oldest is dropped until the newest
    packet is MIN_S away. Lost are the time the queue was empty, the silence played behind it, and the audio
    dropped; the silence before the first packet of a session is none."""
    quiet = audio = gone = 0.0  # the silence and the audio that wait, and what is lost
    gap, last = False, None  # whether `quiet` is heard as a gap, and when the last packet came
    for at, seconds in packets:
        spent = 0.0 if last is None else at - last
        played = min(spent, quiet)
        quiet, spent = quiet - played, spent - played
        played = min(spent, audio)
        audio, spent = audio - played, spent - played
        if quiet + audio < 1e-9:
            gap, quiet = last is not None, MIN_S
            gone += (spent + MIN_S) * gap
        audio += seconds
        if quiet + audio > MAX_S + 1e-9:
            dropped = quiet + audio - MIN_S - seconds
            silence = min(dropped, quiet)  # dropped before it was played: no gap after all
            quiet, audio = quiet - silence, audio - (dropped - silence)
            gone += dropped - silence - silence * gap
        last = at
    return gone


def summary(heard: list) -> dict:
    """What came in a session that `converse` held: its `ready` and the seconds until it, the audio, the tokens,
    the reason of its `closed`, the close code of a connection that ended without one, `late_ms`: for each
    agent packet, how long after the end of its frame of the tone it came (the tone starts with `ready`, and the
    last packet of a frame is sent 20 ms before the frame ends), and `lost`: the seconds of the audio that the
    playout of the page would not play as sent.
    """
    packets = [(at, *unpack_audio(message)[2:]) for at, message in heard if isinstance(message, bytes)]
    told = [(at, json.loads(message)) for at, message in heard if isinstance(message, str)]
    ready_s, ready = next(((at, message) for at, message in told if message["type"] == "ready"), (0.0, None))
    return {
        "ready": ready,
        "ready_s": ready_s,
        "seconds": sum(len(pcm) for _, _, pcm in packets) / SAMPLE_RATE,
        "loud": sum(int(np.abs(pcm.astype(np.int32)).max()) > 1024 for _, _, pcm in packets),
        "tokens": sum(message["type"] == "token" for _, message in told),
        "late_ms": [1000 * (at - ready_s - (first + len(pcm)) / SAMPLE_RATE) for at, first, pcm in packets],
        "lost": lost([(at, len(pcm) / SAMPLE_RATE) for at, _, pcm in packets]),
        "reason": told[-1][1]["reason"] if told and told[-1][1]["type"] == "closed" else None,
        "code": next((message for _, message in heard if isinstance(message, int)), None),
    }


def ending(found: dict) -> str:
    """How the session of a summary ended, as text: the reason of its `closed`, or the close code without one."""
    if found["reason"] or found["code"] is None:
        return f"the reason {found['reason']}"
    return f"no reason: the connection closed with the code {found['code']}"


def heard(found: dict) -> str:
    """The audio of a summary as text."""
    late = found["late_ms"]
    text = f"{found['seconds']:.1f} s of audio came back, {found['loud']} packets with sound, {found['tokens']} tokens"
    if late:
        text += (
            f"; a packet came {statistics.median(late):.0f} ms after its frame (median), the latest {max(late):.0f} ms"
        )
    return text


def hold_up(url: str, headers: dict) -> float:
    """Return the milliseconds that a transaction of the ledger adds to a request: the median of five polls of a
    session that is not there, less the median of five requests that admission answers without the ledger."""

    def median(path: str) -> float:
        took = []
        for _ in range(5):
            at = time.monotonic()
            ask("GET", url + path, headers)
            took.append(1000 * (time.monotonic() - at))
        return statistics.median(took)

    return median("/api/session/nobody") - median("/")


def visit(
    url: str,
    origin: str,
    bot: str,
    seconds: float,
    address: str = "203.0.113.1",
    hold: float = 0.0,
    ends: str = "end",
    dropouts: float | None = None,
    db=None,
    head: bool = False,
) -> list:
    """Be one visitor, and return what each check found. With `hold` the microphone sends in bursts of that many
    seconds (`converse`), and `ends` is the reason that the session must then end with. With `dropouts`, at most
    that share of the agent's audio may be lost at the loudspeaker (`lost`). `db` is the store of the ledger, if
    not that of SAPLEX_LEDGER_DSN (`scripts/check_release.py`: its gateway on the loopback interface). With `head`
    the session chooses the head (once it is built, else the relay starts it without)."""
    db = store.connect(os.environ["SAPLEX_LEDGER_DSN"]) if db is None else db
    # The entry of X-Forwarded-For is made up: a proxy that lets the entry of a visitor win gives every network of
    # this script one visitor hash, and the ledger shows it. Without a proxy, `address` is the visitor.
    headers = {"Origin": origin, "Content-Type": "application/json", "X-Forwarded-For": address}
    key = secrets.token_urlsafe(16)
    began = time.monotonic()
    status, session = ask("POST", url + "/api/session", headers, {"key": key, "bot": bot})
    while status in (503, 0) and time.monotonic() - began < START_S:  # the proxy: the gateway has no container yet
        time.sleep(1)
        status, session = ask("POST", url + "/api/session", headers, {"key": key, "bot": bot})  # safe: the same key
    if status != 202:
        raise SystemExit(f"FAIL  POST /api/session is answered with {status} {session}")
    print(f"      POST /api/session is answered after {time.monotonic() - began:.1f} s")
    state, poll = None, f"{url}/api/session/{session['id']}"
    try:
        while session["state"] != "ready":
            if session["state"] != state:
                state = session["state"]
                print(f"      {state} at {time.monotonic() - began:.1f} s")
            if state == "ended" or time.monotonic() - began > START_S:
                raise SystemExit(
                    f"FAIL  the session is {state} after {time.monotonic() - began:.1f} s and was never ready"
                )
            time.sleep(2)
            status, session = ask("GET", poll, headers)
            if status != 200:
                raise SystemExit(f"FAIL  a poll of the session is answered with {status}")
        print(f"      ready at {time.monotonic() - began:.1f} s")
        print(f"      a transaction of the ledger adds {hold_up(url, headers):.1f} ms to a poll")

        socket = dial(url.replace("http", "ws", 1) + "/ws", {"Origin": origin})
        try:
            hello = pack_control("hello", v=VERSION, ticket=session["ticket"], head=head)
            found = summary(converse(socket, hello, seconds, hold))
        finally:
            socket.close()
        engine = found["ready"] and f"{found['ready']['engine']} {found['ready']['revision']}"
        ok = [check(found["ready"], f"the relay is ready with the engine {engine} after {found['ready_s']:.2f} s")]
        if ends == "end":
            ok.append(check(found["seconds"] >= seconds - 1, f"{seconds:.0f} s of a tone went up and {heard(found)}"))
        else:  # the relay is to end the session before the tone does
            ok.append(check(found["seconds"] < seconds - 1, f"a tone went up until the relay closed; {heard(found)}"))
        ok.append(check(found["reason"] == ends, f"the relay closed the session with {ending(found)}"))
        if dropouts is not None:
            share = found["lost"] / found["seconds"] if found["seconds"] else 1.0
            text = f"{1000 * found['lost']:.0f} ms of the agent's audio are lost at the loudspeaker: {share:.2%}"
            ok.append(check(share <= dropouts, f"{text} (at most {dropouts:.0%})"))

        status, session = ask("GET", poll, headers)
        state = session["state"] if status == 200 else f"unknown: the poll is answered with {status}"
        ok.append(check(state == "ended", f"admission says that the session is {state}"))
        cur = db.cursor()
        cur.execute("SELECT state, reserved_cents, billed_cents FROM lease WHERE request_key = ?", (key,))
        state, reserved, billed = cur.fetchone() or ("not there", None, None)
        text = f"the lease is {state} in the ledger: {reserved} cent(s) reserved, {billed} billed"
        ok.append(check(state == "settled" and billed is not None, text))
        cur.execute("SELECT key, reserved_cents, billed_cents FROM period ORDER BY key")
        for period, reserved, billed in cur.fetchall():
            print(f"      {period}: {billed} cent(s) billed, {reserved} reserved")
        db.rollback()
        return ok
    finally:  # a visit that stops before its session began gives the slot back; a lease that began stays
        ask("DELETE", poll, headers)


def refused(url: str, origin: str, bot: str, reason: str) -> list:
    """Ask for a session that admission must refuse with `reason` (`budget` at a cap), and see that the refusal
    starts no container. The gateway alone must run before it: a worker that still runs would hide one that
    is asked for. The answer names the limits in force: they must be those of the page, whose notice is read before
    any request and so says its own."""
    ask("GET", url, {})  # the gateway runs from here on
    before = containers()
    ok = [check(len(before) == 1, f"{len(before)} container(s) of {APP} run before the request (1: the gateway alone)")]
    headers = {"Origin": origin, "Content-Type": "application/json", "X-Forwarded-For": "203.0.113.250"}
    status, answer = ask("POST", url + "/api/session", headers, {"key": secrets.token_urlsafe(16), "bot": bot})
    said, limits = (answer or {}).get("reason"), (answer or {}).get("limits")
    ok.append(check((status, said) == (403, reason), f"POST /api/session is answered with {status} {answer}"))
    (line,) = re.findall(r"^const limits = \{(.*)\};$", PAGE.read_text(encoding="utf-8"), re.MULTILINE)
    page = {name: float(number) for name, number in re.findall(r"(\w+): ([\d.]+)", line)}
    ok.append(check(limits == page, f"the limits in force are {limits} (the page's, `limits` of app.js: {page})"))
    time.sleep(QUIET_S)
    started = len(containers() - before)
    ok.append(check(not started, f"{started} container(s) of {APP} started in the {QUIET_S} s after the refusal"))
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a deployment of the demo from outside.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("worker", help="refused without a proxy token, the cold start, a conversation")
    command.add_argument("url", help="the address of the worker, as `modal deploy` printed it")
    command = commands.add_parser("visit", help="one session through the gateway, and its lease in the ledger")
    command.add_argument("url", help="the address of the gateway")
    command.add_argument("--origin", required=True, help="an origin that the gateway allows")
    command.add_argument("--bot", default=DUMMY, help="the token of the bot check (default: Turnstile's test token)")
    command.add_argument("--seconds", type=float, default=50, help="how long to speak (default: 50)")
    command.add_argument("--count", type=int, default=1, help="sessions, one behind the other (default: 1)")
    command.add_argument("--dropouts", type=float, help="the share of the agent's audio that a session may lose")
    command = commands.add_parser("refused", help="a request that admission must refuse, and no container for it")
    command.add_argument("url", help="the address of the gateway")
    command.add_argument("--origin", required=True, help="an origin that the gateway allows")
    command.add_argument("--bot", default=DUMMY, help="the token of the bot check (default: Turnstile's test token)")
    command.add_argument("--reason", default="budget", help="the reason of the refusal (default: budget)")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")
    if args.command == "worker":
        ok = worker(url)
    elif args.command == "refused":
        ok = refused(url, args.origin, args.bot, args.reason)
    else:
        ok = []
        for number in range(args.count):
            print(f"session {number + 1} of {args.count}")
            ok += visit(url, args.origin, args.bot, args.seconds, dropouts=args.dropouts)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
