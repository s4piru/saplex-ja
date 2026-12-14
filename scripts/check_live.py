"""E11 on the stack as it is served, in one container, without a deployment (task M6-08).

    SAPLEX_TASK=M6-08 modal run --detach scripts/check_live.py --data M1-10/<run id>,... \
        --ways '[["dev", 4, true], ["dev", 3, false], ["ojt", 4, true]]' \
        --other '{"ojt": ["/runs/M6-06/inputs/ojt", 4]}' --pages 3 --plain 2

One container with the host and the volumes of the worker of `saplex.serve.cloud_app` starts that worker as a
deployment does, with the debug recording on (SAPLEX_RECORD=1; SAPLEX_OPEN is not set), and holds conversations of
five questions with it over the loopback interface. Nothing is deployed and nothing is reached from outside.

- Level 2, `--ways`: a client of the worker, as the gateway is one, sends the mic packets of a visitor in real
  time, in the closed loop of E11 (`saplex.eval.live.Visitor`). A way is a set of questions (`dev`: the split
  `dev` of `--data`; a name of `--other`: a folder of audio files on a volume), its number of conversations, and
  whether the noise of a room lies under the microphone (false: digital silence between the questions).
- Level 3, `--pages` and `--plain`: the page of `web/site` as it is, in headless Chromium with a fake microphone
  that plays questions of `dev` with 6 s between them, through a gateway on the loopback interface (a ledger in
  memory, no bot check: the page has no widget). `--plain` sessions run without the noise suppression of the
  browser, as a comparison.

With `--head <file>`, the head pack on the volume of the runs (`SAPLEX_HEAD` of the worker, task M7-D4), every
conversation chooses the head: the first message of level 2 says `"head": true`, and the page of level 3 offers the
head and has it on. With `--off` too, every conversation chooses it off on that worker, and the page offers it off.
The worker stays that of a closed deployment. The conversations begin once the worker says that it has built its
head behind its start (`built`): one before that would run with the head off.

Every conversation is scored as E11 from its recording, which has what the engine heard; the result names the
recording (`scripts/fetch_recording.py`), the seconds until `ready`, and the lines that the worker logged. Each
conversation's row is printed as it ends, so that the log of the app keeps it. The WAV of the fake microphone
stays in the container.

The checks of the release run apart, with its limits of a session (60 s, 20 s without speech) and without the
debug recording (task M7-C5, decision 0163):

    SAPLEX_TASK=M7-C5 SAPLEX_LEMON=<checkout of Lemon> modal run --detach scripts/check_live.py --load 20 --lemon \
        --head /runs/M7-D3/<run id>/pack.pt

- `--load`: that many sessions through a gateway on the loopback interface, one behind the other, as the load test
  of a deployment holds them (`smoke_deploy.visit`: admission, the ticket, 50 s of a tone, `closed`, the lease
  settled in the ledger, at most 2 % of the agent's audio lost); the result says how many passed and why the others
  failed.
- `--lemon`: Lemon's live check (`tools/live-check.mjs` of the checkout in SAPLEX_LEMON, copied into the image)
  through a gateway of its own, at the revision that the profile names. With `--head`: in smart mode at once while
  the worker builds its head, then in direct and in smart mode once it is built; else in direct mode alone.

Their gateways ask Turnstile with the secret key that its documentation gives for tests, which passes the test
token of both clients, if the container reaches Turnstile; else their bot check says yes, and the result says so.
"""

import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import wave
from fractions import Fraction
from pathlib import Path

os.environ["SAPLEX_ENGINE"] = "paper_ja"  # before the app of the demo is imported: its worker is that of this engine
# And the limits of a session as M6-08 had them, so that its numbers compare: the release ends a session at 60 s and
# after 20 s without speech (decision 0120), and a conversation of five questions here has 176 s. The image of
# `release_job` sets RELEASE: its checks have the release's limits, which Lemon's client asks for.
os.environ |= {} if os.environ.get("SAPLEX_CHECK_RELEASE") else {"SAPLEX_SESSION_S": "180", "SAPLEX_SILENCE_S": "45"}

import modal
import numpy as np

from saplex import locks
from saplex.cloud import commonvoice, paper
from saplex.eval import chain, live
from saplex.serve import cloud_app, gateway, ledger, paper_worker, recordings
from saplex.serve.protocol import MAX_CONTROL_BYTES, MIC, pack_audio, pack_control, unpack_audio
from saplex.serve.relay import SPEECH_PEAK

TASK = os.environ.get("SAPLEX_TASK", "M6-08")
RELEASE = "SAPLEX_CHECK_RELEASE"
TURNS = 5  # questions of a conversation
SESSION_S = 176.0  # of a conversation, inside the 180 s that this check sets as the cap
FRONT, SITE = 8001, 8080  # on the loopback interface: the gateway, where `web/site/app.js` looks for it, and the page
LOAD = {"seconds": 50.0, "dropouts": 0.02, "sessions": "25"}  # of the load test of a deployment (M7-C5-release.md)
LEMON = os.environ.get("SAPLEX_LEMON", "")  # a checkout of Lemon, for `--lemon`
LEMON_S = 300  # Lemon's live check ends by then: a session, and the wait for the head before it
NODE = "22.14.0", "69b09dba5c8dcb05c4e4273a4340db1005abeafe3927efda2bc5b249e80437ec"  # Lemon's; nodejs.org's SHA-256
TURNSTILE_TEST = "1x0000000000000000000000000000000AA"  # the secret key of tests that passes every token (public)
ORIGIN = f"http://127.0.0.1:{SITE}"
CHECK_S, START_S, GAP_S = 1.5, 10.0, 6.0  # the fake microphone: speech for the check, the wait for a session, the gaps
CHROMIUM = (
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
    "--disable-features=AudioServiceSandbox",  # without it the fake microphone cannot read its file
    "--autoplay-policy=no-user-gesture-required",
    "--mute-audio",
    "--disable-audio-output",
)
# For the comparison: the page asks for its microphone without the noise suppression of the browser.
PLAIN = """const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = (how) => ask({ audio: { ...how.audio, noiseSuppression: false } });"""

checkout = Path(__file__).resolve().parents[1]
built = cloud_app.worker_built.uv_pip_install(*cloud_app.SERVER, "playwright==1.65.3").run_commands(
    "playwright install --with-deps chromium"
)
node = f"node-v{NODE[0]}-linux-x64"
released = built.apt_install("curl", "xz-utils").run_commands(
    f"curl -fsSLo /tmp/node.tar.xz https://nodejs.org/dist/v{NODE[0]}/{node}.tar.xz",
    f"echo '{NODE[1]}  /tmp/node.tar.xz' | sha256sum -c -",
    "tar -xJf /tmp/node.tar.xz -C /opt && rm /tmp/node.tar.xz",
    f"ln -s /opt/{node}/bin/node /opt/{node}/bin/npm /usr/local/bin/",
)
if LEMON:  # its packages as its lock has them
    ignored = ["node_modules", "**/node_modules", ".git", "dist", "dist-peer"]
    released = released.add_local_dir(LEMON, "/lemon", copy=True, ignore=ignored)
    released = released.run_commands("cd /lemon && npm ci --ignore-scripts")


def mounted(base):
    """`base` with the files of the checkout that the worker and the checks read."""
    return (
        base.add_local_dir(checkout / "configs" / "serve", str(Path(cloud_app.PROFILE).parent))
        .add_local_file(checkout / "configs" / "persona_ja.txt", "/configs/persona_ja.txt")  # of the head, as served
        .add_local_dir(checkout / "locks", cloud_app.LOCKS)
        .add_local_dir(checkout / "web" / "site", "/site")
        .add_local_python_source("saplex", "smoke_deploy", "replay")
    )


image, released = mounted(built), mounted(released.env({RELEASE: "1"}))
app = modal.App("saplex-check-live", tags={"task": TASK})
volumes = {mount: modal.Volume.from_name(name).with_mount_options(read_only=True) for mount, name in cloud_app.VOLUMES}
volumes |= {"/voices": modal.Volume.from_name(commonvoice.NAME).with_mount_options(read_only=True)}
volumes |= {recordings.MOUNT: cloud_app.recorded}


def kept(before: set) -> Path:
    """The folder of the recording that the worker has written since `before`, the names that were there."""
    for _ in range(100):
        new = sorted(set(os.listdir(recordings.MOUNT)) - before)
        if new and Path(recordings.MOUNT, new[-1], "frames.json").exists():
            return Path(recordings.MOUNT, new[-1])
        time.sleep(0.2)
    raise RuntimeError("the worker has written no recording")


def talk(epoch: int, clips, room, head: bool) -> tuple:
    """One conversation with the worker as the gateway holds one, with the head if `head`: the mic packets of a
    visitor who asks `clips`, each at its time. Returns the visitor, the text messages of the worker and the
    seconds until `ready`."""
    import smoke_deploy
    from websockets.exceptions import ConnectionClosed

    socket, visitor, texts = smoke_deploy.dial(f"ws://127.0.0.1:{cloud_app.PORT}", {}), live.Visitor(clips, room), []

    def listen(wait: float) -> None:  # until nothing comes for `wait` seconds
        try:
            while True:
                message = socket.recv(wait)
                if isinstance(message, str):
                    texts.append(message)
                else:
                    visitor.hears(bool(np.abs(unpack_audio(message)[3]).max() > SPEECH_PEAK * 32768))
        except (TimeoutError, ConnectionClosed):  # nothing more, or the worker has closed the connection
            pass

    try:
        asked = time.monotonic()
        socket.send(json.dumps({"epoch": epoch, "seconds": SESSION_S + 4, "head": head}))
        texts.append(socket.recv(30))  # `ready`
        began = time.monotonic()
        while visitor.sent * live.PACKET < SESSION_S * live.RATE and (packet := visitor.packet()) is not None:
            seq = visitor.sent - 1
            time.sleep(max(0.0, began + seq * live.PACKET / live.RATE - time.monotonic()))
            socket.send(pack_audio(MIC, seq, seq * live.PACKET, packet))
            listen(0)
        socket.send(pack_control("end"))
        listen(10)
    finally:
        socket.close()
    return visitor, texts, began - asked


def row(trace: dict, texts, more: dict) -> dict:
    """What the result says of one conversation: its trace of E11, the delay of each answer and the agent's text.
    Printed as well, for the log of the app."""
    said = live.said(trace["turns"], live.tokens(texts))
    found = more | trace | {"delays": live.answered(trace), "said": said}
    print(json.dumps({key: value for key, value in found.items() if key != "loud"}, ensure_ascii=False), flush=True)
    return found


def level2(sets: dict, ids: dict, ways, head: bool) -> list:
    rows, used = [], {}
    for name, count, room in ways:
        first = used.get(name, 0)
        used[name] = first + count
        for k in range(first, first + count):
            before = set(os.listdir(recordings.MOUNT))
            visitor, texts, ready = talk(1000 + len(rows), sets[name][k], live.noise(10.0, k) if room else None, head)
            folder = kept(before)
            heard = live.recorded(folder)
            # The turns are the visitor's own: a pause inside a question splits nothing.
            turns = [[first // live.FRAME, last // live.FRAME] for first, last in visitor.turns if last is not None]
            more = {"way": [name, room], "ids": ids[name][k], "recording": folder.name, "heard": len(heard["turns"])}
            more["ready_s"] = round(ready, 2)
            rows.append(row(heard | {"turns": turns}, texts, more))
    return rows


def serve(asgi, port: int) -> None:
    """Serve `asgi` on the loopback interface in a thread, and return once the server listens."""
    import uvicorn

    how = {"access_log": False, "log_level": "warning", "ws_max_size": MAX_CONTROL_BYTES}
    server = uvicorn.Server(uvicorn.Config(asgi, host="127.0.0.1", port=port, **how))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)


def gate(port: int, sessions: str, bot: bool, db: str = ":memory:") -> None:
    """A gateway on the loopback interface at `port`, open to the origin of the page alone, on a ledger in the file
    `db` with `sessions` of a visitor a day (empty: the release's 2) and caps that every session of the check fits
    in. With `bot` the bot check is Turnstile's with TURNSTILE_TEST, else it says yes to every token. The worker
    stays that of a closed deployment, and the gateway knows its head pack, as in a deployment."""
    made_up = dict.fromkeys(gateway.SECRETS, "made-up-for-the-check")
    limits = {"SAPLEX_DAY_CENTS": "1000000", "SAPLEX_MONTH_CENTS": "1000000", "SAPLEX_VISITOR_SESSIONS": sessions}
    # A browser sends no header of a proxy: the host, which every request has, stands for the visitor's address.
    environ = {**gateway.SETTINGS, **made_up, **limits, "SAPLEX_OPEN": "1", "SAPLEX_ORIGINS": ORIGIN}
    environ |= {"SAPLEX_CLIENT_HEADER": "host", "SAPLEX_RECORD": "0", "SAPLEX_HEAD": os.environ.get("SAPLEX_HEAD", "")}
    if bot:
        environ["SAPLEX_TURNSTILE_SECRET"] = TURNSTILE_TEST
    else:
        gateway.turnstile = lambda secret: lambda token: True
    store = sqlite3.connect(db, check_same_thread=False)
    ledger.create(store)
    worker = f"http://127.0.0.1:{cloud_app.PORT}"
    serve(gateway.build(environ, store, worker, Fraction(1, 500), cloud_app.COLD_S), port)  # a made-up price


def front(site="/site") -> None:
    """The gateway and the page, the files in `site`, on the loopback interface. Admission is open for the page
    alone, on a ledger in memory with room for every session of the check; the page has no widget of the bot check
    (its SITE_KEY is empty)."""
    gate(FRONT, "1000", False)
    command = [sys.executable, "-m", "http.server", str(SITE), "--bind", "127.0.0.1", "--directory", str(site)]
    subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def browse(track: np.ndarray, plain: bool, work: Path) -> list:
    """One session of the page in headless Chromium whose microphone plays `track` once; with `plain`, without the
    noise suppression of the browser. Returns the messages that the relay sent to the page."""
    from playwright.sync_api import sync_playwright

    with wave.open(str(work / "microphone.wav"), "wb") as file:
        file.setparams((1, 2, live.RATE, 0, "NONE", "not compressed"))
        file.writeframes(track.tobytes())
    heard = []
    with sync_playwright() as playwright:
        fake = f"--use-file-for-fake-audio-capture={work / 'microphone.wav'}%noloop"
        browser = playwright.chromium.launch(channel="chromium", headless=True, args=[*CHROMIUM, fake])
        page = browser.new_page()
        page.on("websocket", lambda socket: socket.on("framereceived", lambda payload: heard.append(payload)))
        if plain:
            page.add_init_script(PLAIN)
        page.goto(ORIGIN)
        page.check("#consent")
        page.click("#check")
        began = time.monotonic()  # the microphone plays from here on
        page.wait_for_function("!document.getElementById('start').disabled", timeout=20_000)
        # The session starts behind the clip of the check, so that the engine hears nothing of it.
        page.wait_for_timeout(1000 * max(0.0, CHECK_S + 1.0 - (time.monotonic() - began)))
        page.click("#start")
        page.wait_for_selector("section[data-state=conversation]:not([hidden])", timeout=60_000)
        page.wait_for_timeout(1000 * max(0.0, track.size / live.RATE - (time.monotonic() - began)))
        page.click("section[data-state=conversation] button[data-leave=end]")
        page.wait_for_selector("section[data-state=ended]:not([hidden])", timeout=20_000)
        browser.close()
    return heard


def built(log: Path) -> None:
    """Wait until the worker whose log is the file `log` says that it has built its head behind its start, at most
    `paper.BUILT_S`: a conversation that begins before that runs with the head off. RuntimeError if it does not."""
    ends = time.monotonic() + paper.BUILT_S
    while paper.BUILT not in log.read_text(encoding="utf-8"):
        if time.monotonic() > ends:
            raise RuntimeError(f"the worker did not build its head within {paper.BUILT_S:.0f} s")
        time.sleep(0.5)


def offered(work: Path, on: bool) -> str:
    """A copy of the page in `work` that offers the head, on at first if `on`, as a deployment with a head pack
    serves it."""
    site = work / "site"
    shutil.copytree("/site", site)
    text = (site / "app.js").read_text(encoding="utf-8")
    for name in ("HEAD", "HEAD_ON")[: 1 + on]:
        if f"const {name} = false;\n" not in text:
            raise RuntimeError(f"app.js has no `const {name} = false;`")
        text = text.replace(f"const {name} = false;\n", f"const {name} = true;\n")
    (site / "app.js").write_text(text, encoding="utf-8")
    return str(site)


def level3(sets: dict, ids: dict, pages: int, plain: int, work: Path, offer: bool, on: bool) -> list:
    front(offered(work, on) if offer else "/site")
    rows = []
    for k, bare in [(k, False) for k in range(pages)] + [(k, True) for k in range(plain)]:
        clips = sets["dev"][k]  # a session without the noise suppression asks what one with it has asked
        check = clips[0][: round(CHECK_S * live.RATE)]
        before = set(os.listdir(recordings.MOUNT))
        heard = browse(live.capture(check, clips, GAP_S, START_S), bare, work)
        folder = kept(before)
        more = {"way": ["page", "plain" if bare else "served"], "ids": ids["dev"][k], "recording": folder.name}
        rows.append(row(live.recorded(folder), heard, more))
    return rows


def load(count: int, db: str) -> dict:
    """`count` sessions through the gateway at FRONT, whose ledger is the file `db`, one behind the other, as the
    load test of a deployment holds them (LOAD, `smoke_deploy.visit`). Their lines are printed. Returns how many
    passed, and for each of the others its number and the lines of what failed."""
    import smoke_deploy

    failed, store, url = [], sqlite3.connect(db), f"http://127.0.0.1:{FRONT}"
    for k in range(count):
        said, ok = io.StringIO(), [False]
        with contextlib.redirect_stdout(said):
            try:
                seconds, dropouts = LOAD["seconds"], LOAD["dropouts"]
                ok = smoke_deploy.visit(url, ORIGIN, smoke_deploy.DUMMY, seconds, dropouts=dropouts, db=store)
            except SystemExit as error:  # a session that never began
                print(error.code)
        print(f"session {k + 1} of {count}\n{said.getvalue()}", end="", flush=True)
        if not all(ok):
            lines = [line for line in said.getvalue().splitlines() if "FAIL" in line]
            failed.append({"session": k + 1, "lines": lines})
    return {"passed": count - len(failed), "of": count, "failed": failed}


def lemon(mode: str, port: int, bot: bool) -> dict:
    """Lemon's live check in `mode` (direct, smart) through a gateway of its own at `port`, on a new ledger with the
    release's 2 sessions of a visitor a day, which its client asks for, at the revision that the profile names.
    Returns its JSON summary, which is printed, or what it said if it gave none."""
    gate(port, "", bot)
    revision = re.search(paper_worker.PACK, Path(cloud_app.PROFILE).read_text(encoding="utf-8")).group(1)
    command = ["node", "tools/live-check.mjs", "--gateway", f"http://127.0.0.1:{port}", "--origin", ORIGIN]
    command += ["--mode", mode, "--expect-revision", revision]
    began = time.monotonic()
    try:
        done = subprocess.run(command, cwd="/lemon", capture_output=True, text=True, timeout=LEMON_S)
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        found = {"ok": False, "said": f"no summary within {LEMON_S} s"}
    except (IndexError, ValueError):
        found = {"ok": False, "said": (done.stdout + done.stderr)[-2000:]}
    found |= {"seconds": round(time.monotonic() - began, 1)}
    print(json.dumps({"lemon": found}, ensure_ascii=False), flush=True)
    return found


@contextlib.contextmanager
def worker(work: Path):
    """The worker started as a deployment starts it, its log in the file `work/worker`, for the block; ended
    behind it. The end of the log of a worker that does not start is printed."""
    with (work / "worker").open("w") as log:
        try:
            child = cloud_app._paper(log)
        except RuntimeError:
            print((work / "worker").read_text()[-4000:])  # why the worker ended
            raise
        try:
            yield
        finally:
            child.terminate()
            child.wait()


def logged(work: Path) -> list:
    """The lines of the worker's log in `work` that the result keeps."""
    kept = ("cold start:", "steps:", "turns:", "conversation:", "the head", "the engine")
    return [line for line in (work / "worker").read_text().splitlines() if line.startswith(kept)]


host = {
    "gpu": cloud_app.GPU,
    "cpu": cloud_app.CORES,
    "memory": 1024 * cloud_app.GIB,
    "volumes": volumes,
    "max_containers": 1,
    "retries": 0,
    "timeout": 2700,  # the ceiling of a run: 45 minutes of the host of the worker
}


@app.function(image=image, **host)
def check_job(
    folders: list, ways: list, other: dict, pages: int, plain: int, deadline: float, head: str = "", off: bool = False
) -> dict:
    began, work = time.time(), Path(tempfile.mkdtemp())
    os.environ["SAPLEX_RECORD"] = "1"  # of the worker, whose deployment is closed: SAPLEX_OPEN is not set
    os.environ["SAPLEX_HEAD"] = head  # empty: no head pack
    (work / "questions").mkdir()
    dev = max(sum(count for name, count, _ in ways if name == "dev"), pages, plain)
    args = {"folders": folders, "count": dev, "turns": TURNS, "other": other, "out": str(work / "questions")}
    paper.call("questions", args, deadline)
    ids = json.loads((work / "questions" / "index.json").read_text(encoding="utf-8"))
    sets = {
        name: [list(np.load(work / "questions" / f"{name}-{k}.npz").values()) for k in range(len(found))]
        for name, found in ids.items()
    }
    with worker(work):
        listening = time.time() - began
        if head:
            built(work / "worker")
        on = bool(head) and not off
        rows = level2(sets, ids, ways, on)
        rows += level3(sets, ids, pages, plain, work, bool(head), on) if pages + plain else []
    cloud_app.recorded.commit()
    by_way = {}
    for one in rows:
        by_way.setdefault(json.dumps(one["way"]), []).append(one)
    scores = [{"way": json.loads(way)} | chain.e11(found) for way, found in by_way.items()]
    for one in rows:
        del one["loud"]  # by frame: in the recording
    found = {"E11": scores, "conversations": rows, "worker": logged(work)}
    return found | {"listening_s": listening, "seconds": time.time() - began}


@app.function(image=released, **host)
def release_job(count: int, checks: bool, head: str = "") -> dict:
    """The checks of the release (`--load`, `--lemon`) on a worker without the debug recording."""
    import smoke_deploy

    began, work = time.time(), Path(tempfile.mkdtemp())
    os.environ["SAPLEX_HEAD"] = head  # empty: no head pack
    bot = gateway.turnstile(TURNSTILE_TEST)(smoke_deploy.DUMMY)  # Turnstile is reached, and passes its test token
    found = {"bot_check": "Turnstile, test key" if bot else "yes to every token: Turnstile not reached", "lemon": []}
    with worker(work):
        found["listening_s"] = time.time() - began
        ports = iter(range(FRONT + 1, FRONT + 4))
        if checks and head:  # while the head is built
            found["lemon"].append(lemon("smart", next(ports), bot) | {"while": "building"})
        if head:
            built(work / "worker")
        for mode in ("direct", "smart")[: 1 + bool(head)] if checks else ():
            found["lemon"].append(lemon(mode, next(ports), bot))
        if count:
            gate(FRONT, LOAD["sessions"], bot, str(work / "ledger.db"))
            found["load"] = load(count, str(work / "ledger.db"))
    return found | {"worker": logged(work), "seconds": time.time() - began}


@app.local_entrypoint()
def main(
    data: str = "",
    ways: str = "[]",
    other: str = "{}",
    pages: int = 0,
    plain: int = 0,
    minutes: int = 40,
    head: str = "",
    off: bool = False,
    load: int = 0,
    lemon: bool = False,
):
    late = time.time() + 60 * minutes
    if load or lemon:
        if json.loads(ways) or pages or plain:
            raise SystemExit("levels 2 and 3 run with the limits of M6-08, --load and --lemon with the release's")
        if lemon and not LEMON:
            raise SystemExit("--lemon needs SAPLEX_LEMON, the folder of a checkout of Lemon")
        call = release_job.spawn(load, lemon, head)
    else:
        call = check_job.spawn(data.split(","), json.loads(ways), json.loads(other), pages, plain, late, head, off)
    found = call.get()
    print(json.dumps(found, ensure_ascii=False, indent=1))
    prices = json.loads((checkout / "locks" / "prices.json").read_text(encoding="utf-8"))
    host = locks.usd_per_second(prices, cloud_app.GPU, cloud_app.CORES, cloud_app.GIB)
    print(f"${float(host) * found['seconds']:.2f}")
