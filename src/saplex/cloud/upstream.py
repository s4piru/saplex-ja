"""The authors' English demo, run and measured from outside (task M0-10).

Their server, their headless client and their offline entry point run as child processes of one cloud job, in their
own environment. Nothing of their code is imported here, copied or changed. `measure` is the body of the job: one
new container, which is one cold start. What it reads from `/proc` was checked in a container of the provider: the
sandbox counts CPU time and memory for the whole container and keeps no high-water mark, so both are sampled.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from saplex.cloud import volume

CHECKOUT = Path("/opt/awaken")  # the authors' repository in the image, at the commit of locks/code.json
BIN = CHECKOUT / ".venv" / "bin"  # their environment (`uv sync --locked`), on their Python 3.10
RELEASE = "openmartdev/AwakenFullDuplex-Qwen3Omni"  # their weights: resolved offline in the cache of the model volume
PORT = 8998  # of their server, which listens on 127.0.0.1 unless a caller of `serving` asks for more
PROC = Path("/proc")
LDCONFIG = ["/sbin/ldconfig", "-p"]
SMI = ["nvidia-smi", "--format=csv,noheader,nounits"]
POLL = 0.5  # seconds between two questions to the server, and between two samples
TAIL = 3.0  # seconds of silence that their client and their offline run feed after a recording (their default)
KEEP = ("timing.json", "meta.json", "stream.json", "codes.npz", "agent.wav", "transcript.txt")  # of a session folder
COLUMNS = ("time", "gpu_mib", "cpu_s", "used_kib", "anon_kib", "cached_kib", "compiled")
# `awaken-offline` in the process that asks: its console script does the same call, and only this process knows the
# peaks of its own allocator.
OFFLINE = """\
import json, sys, torch
from duplexaudio.serving.realtime import offline
offline.main(sys.argv[1:])
peak = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
print("TORCH " + json.dumps(peak), flush=True)
"""


def rate(prices, gpu, cores, gib):
    """USD per second of a container with one GPU of the kind `gpu`, `cores` physical cores and `gib` GiB of memory.

    `prices` is the content of `locks/prices.json`, where a price is an exact quotient such as "4.99/3600".
    """
    unit = prices["usd_per_second"]
    counts = [(unit["gpu"][gpu], 1), (unit["cpu_core"], cores), (unit["memory_gib"], gib)]
    return float(sum(count * Fraction(*map(Fraction, price.split("/"))) for price, count in counts))


def libcuda(listing, folder):
    """The variable that shows Triton the new `folder`, which gets a link `libcuda.so` to the driver's library.

    Triton, which `torch.compile` uses, links its launchers with `-lcuda`, and the linker wants that unversioned name,
    which need not exist next to the `libcuda.so.1` of a container. `listing` is the output of `ldconfig -p`; if it
    names no such library, nothing is made and Triton looks for the library by itself.
    """
    found = [line.split()[-1] for line in listing.splitlines() if "libcuda.so.1" in line and "x86-64" in line]
    if not found:
        return {}
    folder.mkdir()
    (folder / "libcuda.so").symlink_to(found[0])
    return {"TRITON_LIBCUDA_PATH": str(folder)}


def environment(work):
    """The environment of the authors' processes: the pinned models offline, the compiler's files below `work`.

    Nothing of the provider's runtime passes: its PYTHONPATH belongs to another Python, and one of its MODAL_
    variables is a credential.
    """
    listing = subprocess.run(LDCONFIG, capture_output=True, text=True, check=True).stdout
    (work / "inductor").mkdir()
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH" and not key.startswith("MODAL_")}
    env |= {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor")}
    return env | libcuda(listing, work / "libcuda")


def convert(recording, wav, seconds):
    """Write the user's side of a demo recording as the mono WAV file that the authors' entry points read.

    The recordings are stereo AAC with the user on the left channel; their reader would average both channels. With
    `seconds` above 0 only that much of the start is kept.
    """
    cut = ["-t", str(seconds)] if seconds else []
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", recording, "-af", "pan=1c|c0=c0", *cut, wav]
    subprocess.run(command, check=True)


def sample():
    """One reading of the whole container, in the order of COLUMNS[2:6].

    The CPU seconds used so far, and memory in KiB: in use, of that anonymous, of that pages of files.
    """
    ticks = (PROC / "stat").read_text().split("\n", 1)[0].split()[1:4]  # user, nice, system
    lines = (line.split(":") for line in (PROC / "meminfo").read_text().splitlines())
    kib = {key: int(value.split()[0]) for key, value in lines}
    cpu = sum(map(int, ticks)) / os.sysconf("SC_CLK_TCK")
    return [cpu, kib["MemTotal"] - kib["MemFree"], kib["AnonPages"], kib["Cached"]]


def host() -> dict:
    """What the outputs of an engine in this container may depend on and the container can see: the provider's
    cloud and region, the GPU, its driver and the CUDA of that driver, the authors' torch with its CUDA, and the CPU.
    Outputs vary between containers with the same code and cache (task M7-C7): every run that keeps hashes of
    outputs keeps this beside them."""
    smi = subprocess.run(SMI[:1], capture_output=True, text=True, check=True).stdout
    query = subprocess.run([*SMI, "--query-gpu=name,driver_version"], capture_output=True, text=True, check=True)
    gpu, driver = query.stdout.splitlines()[0].split(", ")
    (version,) = (CHECKOUT / ".venv").glob("lib/python*/site-packages/torch/version.py")
    torch = dict(re.findall(r"^(__version__|cuda)\b.*= '([^']+)'", version.read_text(), re.M))
    return {
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "region": os.environ.get("MODAL_REGION"),
        "gpu": gpu,
        "driver": driver,
        "cuda": re.search(r"CUDA Version: ([\d.]+)", smi).group(1),
        "torch": f"{torch['__version__']} (CUDA {torch['cuda']})",
        "cpu": re.search(r"^model name\s*: (.+)$", (PROC / "cpuinfo").read_text(), re.M).group(1),
    }


@contextmanager
def sampling(cache):
    """While the block runs, collect one row of COLUMNS every POLL seconds; the block gets the list.

    A row is the time, the MiB in use on the GPU as `nvidia-smi` prints them, `sample()`, and the number of entries
    in the compiler's folder `cache`, whose first entry marks the start of the first compilation. What stops the
    reader of the rows is raised when the block ends, and so is an end of `nvidia-smi` by itself: the rows would
    cover a part of the block only.
    """
    rows = []

    def read(lines):
        for line in lines:
            rows.append([time.time(), int(line), *sample(), len(os.listdir(cache))])

    command = [*SMI, "--query-gpu=memory.used", f"--loop-ms={int(1000 * POLL)}"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as smi, ThreadPoolExecutor(1) as pool:
        reading = pool.submit(read, smi.stdout)
        try:
            yield rows
            status = smi.poll()
        finally:
            smi.kill()
        reading.result()
        if status is not None:
            raise RuntimeError(f"nvidia-smi ended with status {status} after {len(rows)} rows")


@contextmanager
def serving(sessions, env, log, *options):
    """The authors' server as a child process while the block runs; the block gets the process.

    It listens on PORT, loads the models in the background and records every conversation below `sessions`; its
    output goes to the open file `log`. It never ends by itself: the end of the block sends SIGTERM, which its web
    server turns into an orderly exit with the status -15.
    """
    command = [BIN / "awaken-server", "--model", RELEASE, "--port", str(PORT), "--rec-root", sessions, *options]
    server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        yield server
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def wait_ready(server, deadline):
    """Ask the server for its status until it says "ready"; return the times of its first answer and of that one.

    The port answers long before the models are loaded, and a failed load leaves the process running with the
    state "error". Raises RuntimeError with the server's message in that case and when the process has ended, and
    TimeoutError at `deadline`.
    """
    listening = None
    while True:
        volume.check_deadline(deadline)
        if server.poll() is not None:
            raise RuntimeError(f"the server ended with status {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2) as answer:
                status = json.load(answer)
        except OSError:  # not listening yet, or busy with the load
            status = {"state": None}
        else:
            listening = listening or time.time()
        if status["state"] == "ready":
            return listening, time.time()
        if status["state"] == "error":
            raise RuntimeError(f"the server did not load: {status.get('msg')}")
        time.sleep(POLL)


def run(command, env, log, deadline):
    """Run a child process to its end with its output in the open file `log`; raise if it fails or `deadline` passes."""
    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=deadline - time.time())


def keep(session, out):
    """Copy the files of a session that task M0-11 reads from `session` to the new folder `out`.

    `user.wav` and `stereo.wav`, the recordings of what the engine heard, are never copied. `transcript.txt` exists
    for the offline session only: the authors' server writes none.
    """
    out.mkdir()
    for name in KEEP:
        if (session / name).exists():
            shutil.copy(session / name, out)


def serve(wav, work, out, env, deadline, marks):
    """One conversation at real-time pace through the authors' server, driven by their client in the same container.

    Fills `marks` as each is taken, so that a failure keeps what was measured before it: the times of the marks
    (seconds since the epoch), `rchar` (the bytes the server got from read calls until it was ready; pages of mapped
    files are not among them), the rows of `sampling`, the exit status of the server, its `meta.json` and the summary
    of the client's `client.json`.
    """
    sessions, client = work / "sessions", work / "client"
    marks["spawned"] = time.time()
    with (work / "server.log").open("w") as log, sampling(work / "inductor") as marks["rows"]:
        with serving(sessions, env, log) as server:
            marks["listening"], marks["ready"] = wait_ready(server, deadline)
            marks["rchar"] = int((PROC / str(server.pid) / "io").read_text().split()[1])
            command = [BIN / "awaken-client", "--url", f"ws://127.0.0.1:{PORT}/ws", "--wav", wav, "--out", client]
            run(command, env, log, deadline)
            marks["ended"] = time.time()
    (session,) = sessions.iterdir()
    keep(session, out / "server")
    shutil.copy(client / "client.json", out / "server")
    meta = json.loads((session / "meta.json").read_text())
    summary = json.loads((client / "client.json").read_text())["summary"]
    marks |= {"status": server.returncode, "meta": meta, "client": summary}


def offline(wav, work, out, env, deadline):
    """One session through the authors' offline entry point, which loads the models again in a process of its own.

    Returns the times of its start and end, the rows of `sampling`, the peaks of its allocator in bytes and its
    `meta.json`.
    """
    log, session = work / "offline.log", work / "offline"
    command = [BIN / "python", "-c", OFFLINE, "--model", RELEASE, "--input", wav, "--out", session]
    marks = {"spawned": time.time()}
    with log.open("w") as sink, sampling(work / "inductor") as rows:
        run(command, env, sink, deadline)
    marks["ended"] = time.time()
    keep(session, out / "offline")
    torch = next(line for line in reversed(log.read_text().splitlines()) if line.startswith("TORCH "))
    meta = json.loads((session / "meta.json").read_text())
    return {**marks, "rows": rows, "torch": json.loads(torch.removeprefix("TORCH ")), "meta": meta}


def measure(out, deadline, commit, recording, seconds):
    """One cold start in a new container: the server until it is ready, a paced session, then an offline session.

    `out` is a new folder on a volume that `commit` makes durable; `recording` is the index of the demo recording
    that both sessions hear and `seconds` what `convert` keeps of it. The files of both sessions that are in KEEP,
    `client.json`, both logs and `result.json` go to `out`; everything else stays in the container. The end of
    both logs is printed, because the reason of a failed load is only there.

    Returns the content of `result.json`: the container, the GPU, the times, what `serve` fills and what `offline`
    returns. `booted`, the start of the container, is the time of the first statement minus the age of the sandbox.
    A start that fails leaves the logs and, in `result.json`, what was measured before the failure.
    """
    body = time.time()
    booted = body - float((PROC / "uptime").read_text().split()[0])
    out, source = Path(out), sorted((CHECKOUT / "assets" / "demos").glob("*.m4a"))[recording]
    volume.claim(out / "claimed", commit)
    volume.check_deadline(deadline)
    work = Path(tempfile.mkdtemp())  # in the container only: the authors' server records the audio it hears
    names = ("TASK_ID", "REGION", "CLOUD_PROVIDER", "IMAGE_ID")
    result = {
        "container": {name: os.environ.get(f"MODAL_{name}") for name in names},
        "cores": os.cpu_count(),
        "release": volume.MODELS[RELEASE],
        "recording": source.stem,
        "booted": booted,
        "body": body,
    }
    try:
        convert(source, work / "user.wav", seconds)
        gpu = [*SMI, "--query-gpu=name,driver_version,memory.total"]
        result["gpu"] = subprocess.run(gpu, capture_output=True, text=True, check=True).stdout.strip()
        env = environment(work)
        result["server"] = {}
        serve(work / "user.wav", work, out, env, deadline, result["server"])
        result["offline"] = offline(work / "user.wav", work, out, env, deadline)
        result["ended"] = time.time()
    finally:
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        for log in sorted(work.glob("*.log")):
            print(f"--- the end of {log.name}", *log.read_text(errors="replace").splitlines()[-30:], sep="\n")
            shutil.copy(log, out)
        commit()
    return result


def busy(first, last):
    """Cores busy on average between two rows of `sampling`."""
    return round((last[2] - first[2]) / (last[0] - first[0]), 2)


def numbers(meta, rows):
    """One session: its frame times as the authors' `meta.json` states them, and the largest samples of `rows`.

    `tick_ms` is p50, p90 and p99 of the time of a frame without the first five frames; `rtf_p90` is its p90 over
    the 80 ms of a frame. The peaks are MiB on the GPU and KiB of the container.
    """
    ticks, columns = meta["tick_ms_ex_first5"], ("gpu_mib", "used_kib", "anon_kib", "cached_kib")
    return {
        "frames": meta["frames"],
        "reason": meta["reason"],
        "tick_ms": [ticks[p] for p in ("p50", "p90", "p99")],
        "rtf_p90": meta["rtf_p90"],
        "component_p50_ms": {name: found["p50"] for name, found in meta["component_ms"].items()},
        "arm_gb": meta["arm"].get("mem_gb"),
    } | {f"{name}_peak": max(row[COLUMNS.index(name)] for row in rows) for name in columns}


def figures(start):
    """The numbers of one start for the tables of the report, from what `measure` returned.

    Times are seconds since the container started. `ready_s` is the cold start: it ends with the first answer of the
    server that says "ready". `cores_busy` holds the average of the load, the average of the paced session, and the
    largest average over ten samples in a row.
    """
    paced, unpaced, booted = start["server"], start["offline"], start["booted"]
    rows = paced["rows"]
    load = [row for row in rows if row[0] <= paced["ready"]]
    talk = [row for row in rows if paced["ready"] <= row[0] <= paced["ended"]]
    compiling = next((row[0] for row in rows if row[-1]), None)
    return {
        "container": start["container"]["TASK_ID"],
        "recording": start["recording"],
        "body_s": round(start["body"] - booted, 1),
        "spawned_s": round(paced["spawned"] - booted, 1),
        "listening_s": round(paced["listening"] - booted, 1),
        "compiling_s": compiling and round(compiling - booted, 1),
        "ready_s": round(paced["ready"] - booted, 1),
        "seconds": round(start["ended"] - booted, 1),
        "cores": start["cores"],
        "cores_busy": {
            "load": busy(load[0], load[-1]),
            "session": busy(talk[0], talk[-1]),
            "peak": max(busy(first, last) for first, last in zip(rows, rows[9:], strict=False)),
        },
        "rchar_gib": round(paced["rchar"] / 2**30, 2),
        "server": numbers(paced["meta"], rows)
        | {"in_out_ms": paced["client"]["in_out_ms_p50_p90_p99"], "max_queue": paced["client"]["max_queue"]},
        "offline": numbers(unpaced["meta"], unpaced["rows"])
        | {"load_s": round(unpaced["ended"] - unpaced["spawned"] - unpaced["meta"]["wall_sec"], 1)}
        | {"torch_gib": [round(unpaced["torch"][key] / 2**30, 2) for key in ("allocated", "reserved")]},
    }


def estimate(start, seconds):
    """Seconds that a start like `start` (what `measure` returned) takes with a recording of `seconds` seconds.

    Both sessions are fed the recording and TAIL seconds of silence, and their time grows with what they are fed;
    the start of the container and both loads stay as they were.
    """
    grown = 0.0
    for part in ("server", "offline"):
        meta = start[part]["meta"]
        grown += ((seconds + TAIL) / meta["seconds"] - 1) * meta["wall_sec"]
    return start["ended"] - start["booted"] + grown
