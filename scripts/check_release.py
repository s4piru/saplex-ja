"""The checks of the release on the stack as it is served, in one container, without a deployment (tasks M7-C5 and
M7-L2, decision 0163).

    SAPLEX_TASK=M7-C5 SAPLEX_LEMON=<checkout of Lemon> modal run --detach scripts/check_release.py --load 20 --lemon \
        --head /runs/M7-D3/<run id>/pack.pt

One container with the host and the volumes of the worker of `saplex.serve.cloud_app` starts that worker as a
deployment does (`scripts/check_live.py`: the worker and the gateways), closed and without the debug recording, with
the release's limits of a session (60 s, 20 s without speech), and holds its checks over the loopback interface.
Nothing is deployed and nothing is reached from outside.

- `--load`: that many sessions through a gateway, one behind the other, as the load test of a deployment holds them
  (`smoke_deploy.visit`: admission, the ticket, 50 s of a tone, `closed`, the lease settled in the ledger, at most
  2 % of the agent's audio lost). With `--head` they choose the head on and off in turn, from on, once it is built;
  without, all are off. The result says how many passed, which had the head, and why the others failed.
- `--lemon`: Lemon's live check, `tools/live-check.mjs` of the checkout in SAPLEX_LEMON (only the files it reads,
  LEMON_FILES, go into the image), through a gateway of its own, at the revision that the profile names. With
  `--head`: in smart mode at once, while the worker builds its head, then in direct and in smart mode once it is
  built; else in direct mode alone.

The gateways ask Turnstile with the secret key that its documentation gives for tests, which passes the test token of
both clients, if the container reaches Turnstile; else their bot check says yes, and the result says so. Every check
is printed as it ends, so that the log of the app keeps it.
"""

import contextlib
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

os.environ["SAPLEX_CHECK_RELEASE"] = "1"  # before check_live is imported: the release's limits of a session

import check_live
import modal
from check_live import FRONT, ORIGIN, TURNSTILE_TEST, built, gate, logged, worker

from saplex import locks
from saplex.serve import cloud_app, gateway, paper_worker

TASK = os.environ.get("SAPLEX_TASK", "M7-C5")
LOAD = {"seconds": 50.0, "dropouts": 0.02, "sessions": "25"}  # of the load test of a deployment (M7-C5-release.md)
LEMON = os.environ.get("SAPLEX_LEMON", "")  # a checkout of Lemon, for `--lemon`
# What its live check reads: its modules, its settings, its packages, the clip it speaks. No secret is among them.
LEMON_FILES = ("package.json", "package-lock.json", "config", "src", "tools", "tests/local-voice/talk.pcm.gz")
LEMON_S = 300  # Lemon's live check ends by then: a session, and the wait for the head before it
NODE = "22.14.0", "69b09dba5c8dcb05c4e4273a4340db1005abeafe3927efda2bc5b249e80437ec"  # Lemon's; nodejs.org's SHA-256

node = f"node-v{NODE[0]}-linux-x64"
layers = check_live.layers.apt_install("curl", "xz-utils").run_commands(
    f"curl -fsSLo /tmp/node.tar.xz https://nodejs.org/dist/v{NODE[0]}/{node}.tar.xz",
    f"echo '{NODE[1]}  /tmp/node.tar.xz' | sha256sum -c -",
    "tar -xJf /tmp/node.tar.xz -C /opt && rm /tmp/node.tar.xz",
    f"ln -s /opt/{node}/bin/node /opt/{node}/bin/npm /usr/local/bin/",
)
for name in LEMON_FILES if LEMON else ():
    add = layers.add_local_dir if Path(LEMON, name).is_dir() else layers.add_local_file
    layers = add(Path(LEMON, name), f"/lemon/{name}", copy=True)
if LEMON:  # its packages as its lock has them
    layers = layers.run_commands("cd /lemon && npm ci --ignore-scripts")
image = check_live.mounted(layers).add_local_python_source("check_live")
app = modal.App("saplex-check-release", tags={"task": TASK})


def load(count: int, db: str, head: bool) -> dict:
    """`count` sessions through the gateway at FRONT, whose ledger is the file `db`, one behind the other, as the
    load test of a deployment holds them (LOAD, `smoke_deploy.visit`); with `head` the head on and off in turn, from
    on. Their lines are printed. Returns how many passed, whether each had the head, and for each of the others its
    number and the lines of what failed."""
    import smoke_deploy

    heads = [head and k % 2 == 0 for k in range(count)]
    failed, store, url = [], sqlite3.connect(db), f"http://127.0.0.1:{FRONT}"
    for k, on in enumerate(heads):
        said, ok = io.StringIO(), [False]
        with contextlib.redirect_stdout(said):
            try:
                seconds, dropouts = LOAD["seconds"], LOAD["dropouts"]
                ok = smoke_deploy.visit(url, ORIGIN, smoke_deploy.DUMMY, seconds, dropouts=dropouts, db=store, head=on)
            except SystemExit as error:  # a session that never began
                print(error.code)
        print(f"session {k + 1} of {count}, the head {'on' if on else 'off'}\n{said.getvalue()}", end="", flush=True)
        if not all(ok):
            lines = [line for line in said.getvalue().splitlines() if "FAIL" in line]
            failed.append({"session": k + 1, "head": on, "lines": lines})
    return {"passed": count - len(failed), "of": count, "head": heads, "failed": failed}


def lemon(mode: str, port: int, bot: bool) -> dict:
    """Lemon's live check in `mode` (direct, smart) through a gateway of its own at `port`, on a new ledger with the
    release's 2 sessions of a visitor a day, which its client asks for, at the revision that the profile names.
    Returns its JSON summary, which is printed; `ok` only if it said so and ended well. A check that gives no
    summary, or one without `ok`, has failed: the result has what it said."""
    gate(port, "", bot)
    revision = re.search(paper_worker.PACK, Path(cloud_app.PROFILE).read_text(encoding="utf-8")).group(1)
    command = ["node", "tools/live-check.mjs", "--gateway", f"http://127.0.0.1:{port}", "--origin", ORIGIN]
    command += ["--mode", mode, "--expect-revision", revision]
    began, found = time.monotonic(), None
    try:
        done = subprocess.run(command, cwd="/lemon", capture_output=True, text=True, timeout=LEMON_S)
    except subprocess.TimeoutExpired:
        done = subprocess.CompletedProcess(command, None, "", f"no summary within {LEMON_S} s")
    with contextlib.suppress(IndexError, ValueError):
        found = json.loads(done.stdout.strip().splitlines()[-1])
    ok = done.returncode == 0 and isinstance(found, dict) and found.get("ok") is True
    if not isinstance(found, dict) or "ok" not in found:
        found = {"said": (done.stdout + done.stderr)[-2000:]}
    found |= {"ok": ok, "seconds": round(time.monotonic() - began, 1)}
    print(json.dumps({"lemon": found}, ensure_ascii=False), flush=True)
    return found


@app.function(image=image, **check_live.host | {"timeout": 4500})  # 75 minutes of the host of the worker
def release_job(count: int, checks: bool, head: str = "") -> dict:
    import smoke_deploy

    began, work = time.time(), Path(tempfile.mkdtemp())
    os.environ |= {"SAPLEX_RECORD": "0", "SAPLEX_HEAD": head}  # of the worker: nothing is recorded; empty: no head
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
            found["load"] = load(count, str(work / "ledger.db"), bool(head))
    return found | {"worker": logged(work), "seconds": time.time() - began}


@app.local_entrypoint()
def main(load: int = 0, lemon: bool = False, head: str = ""):
    if not load and not lemon:
        raise SystemExit("nothing to check: --load <sessions>, --lemon or both")
    if lemon and not LEMON:
        raise SystemExit("--lemon needs SAPLEX_LEMON, the folder of a checkout of Lemon")
    found = release_job.spawn(load, lemon, head).get()
    print(json.dumps(found, ensure_ascii=False, indent=1))
    prices = json.loads((check_live.checkout / "locks" / "prices.json").read_text(encoding="utf-8"))
    host = locks.usd_per_second(prices, cloud_app.GPU, cloud_app.CORES, cloud_app.GIB)
    print(f"${float(host) * found['seconds']:.2f}")
