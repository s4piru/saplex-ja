"""Format diagnosis on the released model (task M0-11): `saplex.cloud.format_diag` over the sessions of M0-10.

    modal run scripts/format_diag.py::tabulate                  no GPU: step 1, the tabulations of the six sessions
    modal run scripts/format_diag.py::roundtrip                 smoke run on an L4: step 2 for the first session
    modal run scripts/format_diag.py::roundtrip --sessions 6    step 2 for the six sessions
    modal run scripts/format_diag.py::roundtrip --gpu ""        the smoke run on the CPU, to check the image

The sessions are the ones that the full run of M0-10 left on the volume `saplex-runs`: three demo recordings of the
authors, each once through their offline entry point and once through their server. Audio and codes stay on the
volume; the commands print tables of counts (docs/reports/M0-11-format.md says what they are). `tabulate` reads the
frames of the user's words from the cards of the recordings in `third_party/awaken`. `roundtrip` leaves what it
returns, with the time of every word, in /runs/M0-11/<run id>/result.json. A job ends at its deadline, `--minutes`
after the command started; a round trip is attempted once per run.
"""

import json
import sys
import time
from pathlib import Path

import modal
import replay

from saplex.cloud import format_diag, japanese, volume
from saplex.stream import Spec

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
PRICES = ROOT / "locks" / "prices.json"
CARDS = ROOT / "third_party" / "awaken" / "assets" / "demos"
RUN = "M0-10/20261203T162915Z"  # the full run of M0-10 on the volume of the runs: start k heard demo recording k
SESSIONS = {f"start{k}/{entry}": k for k in range(3) for entry in ("offline", "server")}
CORES, GIB = 4, 16  # the host of the aligner, which has 1.84 GB of weights: the request and the limit

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("qwen-asr==0.0.6", "torch==2.8.0")  # pyproject.toml declares them as the extra `align`
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"})  # no job of this app asks the hub for anything
    .add_local_python_source("saplex", "replay")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-format-diag", image=image, tags={"task": "M0-11"})


# Writes nothing and uses no GPU, so a second attempt costs its own seconds only and no marker is needed. Cores and
# memory are (request, limit): a job is billed for the larger of its request and its use, and the limit bounds that.
@app.function(
    cpu=(1, 1),
    memory=(2048, 2048),
    retries=0,
    timeout=600,
    volumes={volume.RUNS_MOUNT: runs.with_mount_options(read_only=True)},
)
def tabulate_job(deadline: float, sessions: dict) -> dict:
    import numpy as np

    volume.check_deadline(deadline)
    spec, out = Spec.from_first_id(), {}
    for name, user in sessions.items():
        session = Path(volume.RUNS_MOUNT, RUN, name)
        stream, meta = (
            json.loads((session / file).read_text(encoding="utf-8")) for file in ("stream.json", "meta.json")
        )
        level = format_diag.levels(replay.read_wav(session / "agent.wav"))
        codes = np.load(session / "codes.npz")["agent_codes"].tolist()
        out[name] = format_diag.tabulate(stream, meta["validate_violations"], level, codes, user, spec)
    return out


# The entry point adds the GPU. `timeout` counts the seconds of one attempt; the entry point replaces it with the
# minutes it is given.
@app.function(
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,  # the container ends with the job and bills no idle minute
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def roundtrip_job(run_id: str, deadline: float, names: list) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, "M0-11", run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    format_diag.verify("/root/locks/models.json")
    verified = time.time()
    aligner, tok, versions = format_diag.load()
    loaded = time.time()
    spec, sessions = Spec.from_first_id(), {}
    for name in names:
        volume.check_deadline(deadline)
        session = Path(volume.RUNS_MOUNT, RUN, name)
        stream = json.loads((session / "stream.json").read_text(encoding="utf-8"))
        sessions[name] = format_diag.align(stream, replay.read_wav(session / "agent.wav"), tok, aligner, spec)
    seconds = {"verify": verified - began, "load": loaded - verified, "job": time.time() - began}
    result = {"run": run_id, "versions": versions, "seconds": seconds, "sessions": sessions}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


@app.local_entrypoint()
def tabulate(minutes: int = 10):
    cards = sorted(CARDS.glob("*.card.json"))
    if len(cards) != 3:
        sys.exit(f"{CARDS} has no cards of the three demo recordings: run `git submodule update --init` first")
    user = [[word[:2] for word in json.loads(card.read_text(encoding="utf-8"))["words"]["user"]] for card in cards]
    sessions = {name: user[k] for name, k in SESSIONS.items()}
    print(
        format_diag.render(tabulate_job.with_options(timeout=60 * minutes).remote(time.time() + 60 * minutes, sessions))
    )


@app.local_entrypoint()
def roundtrip(sessions: int = 1, gpu: str = "L4", minutes: int = 10):
    if not 1 <= sessions <= len(SESSIONS):
        sys.exit(f"--sessions is 1 to {len(SESSIONS)}: the full run of M0-10 left six sessions")
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, gpu or None)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: {3600 * usd:.2f} USD an hour at list price, at most {60 * minutes * usd:.2f} USD")
    job = roundtrip_job.with_options(gpu=gpu or None, timeout=60 * minutes)
    call = job.spawn(run_id, time.time() + 60 * minutes, list(SESSIONS)[:sessions])
    print(f"function call {call.object_id}")
    print(format_diag.render_round_trip(call.get(), usd, len(SESSIONS)))
