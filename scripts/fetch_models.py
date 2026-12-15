"""Fetch the pinned models to the model volume, or check the volume against `locks/models.json`.

    modal run scripts/fetch_models.py::fetch                                 smoke run: files up to 20 MB, below smoke/
    modal run --detach scripts/fetch_models.py::fetch --full --minutes 120   the download, about 110 GB
    modal run scripts/fetch_models.py::verify                                saplex.locks.verify on the mounted volume
    modal run --detach scripts/fetch_models.py::fetch --release --full       only the models of the release, about 87 GB

`fetch` writes `locks/models.json` and the table of `docs/reports/M0-09-models.md` from what the job returns, also in
a smoke run (the records of a smoke run are never committed). `--release` fetches only the base models that the
released model reads (`saplex.release.BASES`) and writes neither. The jobs use no GPU. A job ends at its deadline,
`--minutes` after the command started; a fetch is attempted once per run.
"""

import json
import sys
import time
from pathlib import Path

import modal

from saplex import locks
from saplex.cloud import volume
from saplex.release import BASES

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
REPORT = ROOT / "docs" / "reports" / "M0-09-models.md"

models = modal.Volume.from_name(volume.NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # pyproject.toml declares this pin as the extra `fetch`.
    .uv_pip_install("huggingface_hub==1.14.0")  # the version the authors' code pins: it reads the cache this one writes
    .add_local_python_source("saplex")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-fetch-models", image=image, tags={"task": "M0-09"})


# `timeout` counts the seconds of one attempt; the entry points below replace it with the minutes they are given.
@app.function(
    cpu=4,
    memory=8192,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],  # read by huggingface_hub itself
)
def fetch_job(run_id: str, deadline: float, smoke: bool, repos: tuple = tuple(volume.MODELS)) -> list:
    return volume.fetch(run_id, deadline, models.commit, smoke, repos)


# Writes nothing, so a second attempt costs its own seconds only and no marker is needed.
@app.function(
    cpu=1, memory=1024, retries=0, timeout=600, volumes={volume.MOUNT: models.with_mount_options(read_only=True)}
)
def verify_job(deadline: float) -> list:
    volume.check_deadline(deadline)
    return locks.verify({"/root/locks/models.json": volume.MOUNT})


@app.local_entrypoint()
def fetch(minutes: int = 10, full: bool = False, release: bool = False):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    repos = BASES if release else tuple(volume.MODELS)
    call = fetch_job.with_options(timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, not full, repos)
    print(f"run {run_id}, function call {call.object_id}")
    result = call.get()
    if release:  # the lock and its report keep every pinned model
        return
    LOCK.write_text(json.dumps(volume.lock(result), indent=2) + "\n", encoding="utf-8")
    report = volume.fill(REPORT.read_text(encoding="utf-8"), result, time.strftime("%Y-%m-%d"))
    REPORT.write_text(report, encoding="utf-8")


@app.local_entrypoint()
def verify(minutes: int = 10):
    if not json.loads(LOCK.read_text(encoding="utf-8")):
        sys.exit(f"{LOCK} holds no record: run fetch first")
    problems = verify_job.with_options(timeout=60 * minutes).remote(time.time() + 60 * minutes)
    if problems:
        sys.exit("\n".join(problems))
