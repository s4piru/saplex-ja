"""Run the authors' English demo on one H200 and measure it (task M0-10): `saplex.cloud.upstream` as a cloud job.

    modal run scripts/fetch_models.py::verify                                     first: the volume against the lock
    modal run scripts/run_upstream.py::main                                       smoke run: one cold start, 10 s
    modal run scripts/run_upstream.py::main --starts 3 --seconds 0 --minutes 75   three cold starts, whole recordings

A start is a new container: the authors' server until it is ready, one conversation at real-time pace through their
headless client, then one session through their offline entry point. Start k hears demo recording k (at most 3:
the authors' repository has three). The command prints one line of JSON per start (`saplex.cloud.upstream.figures`,
and the list price of the start) and leaves the files of the sessions on the volume `saplex-runs`, below
`M0-10/<run id>/start<k>/`. It starts the starts one after the other, so it has to stay alive; everything ends at
the deadline, `--minutes` after the command started.

`talk` is for the owner alone and no agent ever runs it: `docs/reports/M0-10-english-baseline.md`, "For the owner".
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import modal

from saplex.cloud import upstream, volume

ROOT = Path(__file__).resolve().parents[1]
GPU = "H200"
CORES = (8, 24)  # physical cores: the request, and the most a container may use (the provider's default, 16 more)
GIB = (128, 192)  # memory: the request, and the limit at which the provider stops the container
WHOLE = 45.0  # seconds: the longest demo recording has 44.4
TALK_MINUTES = 20
OWNER = "talk opens a public URL to a GPU that records what it hears: the owner alone starts it, with --i-am-the-owner"
REVISION = "import json; print(json.load(open('/locks/code.json'))['third_party/awaken']['revision'])"

models = modal.Volume.from_name(volume.NAME)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    # The Modal client 1.7 refuses an image on the authors' Python 3.10. `debian_slim` installs gcc and g++, which
    # `torch.compile` in the authors' engine calls at run time.
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("uv==0.13.12")
    .add_local_file(ROOT / "locks" / "code.json", "/locks/code.json", copy=True)
    .run_commands(
        "git clone https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni /opt/awaken",
        f'git -C /opt/awaken checkout --detach "$(python -c "{REVISION}")"',
        # The authors' own environment, on a Python 3.10 that uv fetches: never on PATH, run as child processes only.
        # The image builder points uv at a mirror of PyPI, which `--locked` takes for a change of the lock.
        "cd /opt/awaken && env -u UV_INDEX_URL UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked",
    )
    .add_local_python_source("saplex")
)
app = modal.App("saplex-run-upstream", image=image, tags={"task": "M0-10"})
machine = {
    "gpu": GPU,
    "cpu": CORES,
    "memory": tuple(1024 * gib for gib in GIB),
    "retries": 0,
    "max_containers": 1,
    "single_use_containers": True,  # a start is a new container, and none waits with its GPU for a next input
    "volumes": {volume.MOUNT: models.with_mount_options(read_only=True), volume.RUNS_MOUNT: runs},
}


# `timeout` counts the seconds of one attempt; `main` replaces it with the seconds that are left to its deadline.
@app.function(**machine, timeout=600)
def start(out: str, deadline: float, recording: int, seconds: float) -> dict:
    return upstream.measure(out, deadline, runs.commit, recording, seconds)


@app.local_entrypoint()
def main(starts: int = 1, seconds: float = 10.0, minutes: int = 30):
    if starts > 3:
        sys.exit("--starts is at most 3: start k hears demo recording k and the authors' repository has three")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    deadline = time.time() + 60 * minutes
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    usd, most = (upstream.rate(prices, GPU, cores, gib) for cores, gib in zip(CORES, GIB, strict=True))
    print(f"run {run_id}: {3600 * usd:.2f} USD an hour at list price, at most {60 * minutes * most:.2f} USD")
    for k in range(starts):
        volume.check_deadline(deadline)
        called = time.time()
        out = f"{volume.RUNS_MOUNT}/M0-10/{run_id}/start{k}"
        call = start.with_options(timeout=int(deadline - called) + 1).spawn(out, deadline, k, seconds)
        print(f"start {k}: function call {call.object_id}")
        result = call.get()
        line = upstream.figures(result) | {"queued_s": round(result["booted"] - called, 1)}
        line |= {"ready_usd": round(usd * line["ready_s"], 2), "usd": round(usd * line["seconds"], 2)}
        if seconds:  # a smoke run: what a start with a whole recording takes and costs
            whole = upstream.estimate(result, WHOLE)
            line |= {"whole_s": round(whole, 1), "whole_usd": round(usd * whole, 2)}
        print(json.dumps(line))


# OWNER ONLY. A public URL without a password in front of a GPU whose server records the voice it hears. The
# recordings stay in the container and end with it; nothing reaches a volume but the marker of the attempt.
@app.function(**machine, timeout=60 * TALK_MINUTES)
def talk_job(marker: str, deadline: float, i_am_the_owner: bool = False):
    if not i_am_the_owner:
        raise PermissionError(OWNER)
    volume.claim(marker, runs.commit)
    volume.check_deadline(deadline)
    work = Path(tempfile.mkdtemp())
    public = ("--host", "0.0.0.0", "--allow-non-loopback")  # every interface: where the tunnel arrives is not stated
    with (work / "server.log").open("w") as log:
        with upstream.serving(work / "sessions", upstream.environment(work), log, *public) as server:
            upstream.wait_ready(server, deadline)
            with modal.forward(upstream.PORT) as tunnel:
                print(f"{tunnel.url} is open until {time.strftime('%H:%M:%S', time.gmtime(deadline))} UTC")
                while server.poll() is None and time.time() < deadline:
                    time.sleep(1)


@app.local_entrypoint()
def talk(i_am_the_owner: bool = False):
    if not i_am_the_owner:
        sys.exit(OWNER)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    talk_job.remote(f"{volume.RUNS_MOUNT}/M0-10/{run_id}/talk", time.time() + 60 * TALK_MINUTES, True)
