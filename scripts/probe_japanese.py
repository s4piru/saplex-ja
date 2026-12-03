"""The Japanese of the frozen thinker (task M0-12): the Common Voice clips, then the probe on one H200.

    modal run scripts/probe_japanese.py::check                                 no GPU: the probe with stand-ins
    modal run --detach scripts/probe_japanese.py::download                     no GPU: the 200 clips, once
    modal run --detach scripts/probe_japanese.py::probe                        smoke run: 32 rows per step
    modal run --detach scripts/probe_japanese.py::probe --full --minutes 45    200 clips, 200 messages, 50 questions

`check` runs the whole probe with a small random thinker and clips of noise, and prints its tables. `download`
spends one of the seven downloads a day that the platform allows and writes the manifest of the clips,
`docs/reports/M0-12-clips.json`. `probe` writes the section "Smoke run" or "Results" of
`docs/reports/M0-12-japanese.md`; what the thinker wrote stays on the volume of the runs, below `M0-12/<run id>/`.
A job ends at its deadline, `--minutes` after the command started; a download and a probe are attempted once per run.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, volume

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
PRICES = ROOT / "locks" / "prices.json"
REPORT = ROOT / "docs" / "reports" / "M0-12-japanese.md"
MANIFEST = ROOT / "docs" / "reports" / "M0-12-clips.json"
PERSONA = ROOT / "configs" / "persona_ja.txt"
MESSAGES = ROOT / "tests" / "fixtures" / "probe_ja_messages.txt"
QUESTIONS = ROOT / "tests" / "fixtures" / "probe_ja_questions.txt"
# The host of the probe: the 59 GiB of the thinker's weights pass through its memory on their way to the GPU.
GPU, CORES, GIB = "H200", 8, 96
SMOKE = 32  # the rows of each step in a smoke run

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name(commonvoice.NAME, create_if_missing=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
slim = modal.Image.debian_slim(python_version="3.12").add_local_python_source("saplex")
image = (
    modal.Image.debian_slim(python_version="3.12")
    # pyproject.toml declares these pins as the extra `thinker`.
    .uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "soundfile==0.14.0", "soxr==1.2.0")
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"})  # no job of this app asks the hub for anything
    .add_local_python_source("saplex")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-probe-japanese", image=image, tags={"task": "M0-12"})


# `download` takes its marker before the request that spends a download. `timeout` counts the seconds of one
# attempt; the entry points below replace it with the minutes they are given.
@app.function(
    image=slim,
    cpu=2,
    memory=4096,
    retries=0,
    timeout=600,
    volumes={commonvoice.MOUNT: data},
    secrets=[modal.Secret.from_name("mdc", required_keys=["MDC_API_KEY"])],
)
def download_job(run_id: str, deadline: float) -> dict:
    return commonvoice.download(run_id, deadline, os.environ["MDC_API_KEY"], data.commit)


@app.function(
    gpu=GPU,
    cpu=CORES,
    memory=1024 * GIB,
    retries=0,
    timeout=600,
    single_use_containers=True,  # the container ends with the job and bills no idle minute
    volumes={
        volume.MOUNT: models,
        commonvoice.MOUNT: data.with_mount_options(read_only=True),
        volume.RUNS_MOUNT: runs,
    },
)
def probe_job(run_id: str, deadline: float, inputs: dict) -> dict:
    out = Path(volume.RUNS_MOUNT, "M0-12", run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    return japanese.run(out, runs.commit, deadline, "/root/locks/models.json", commonvoice.ROOT, inputs, False)


# Writes to its own disk only and uses no GPU, so a second attempt costs its own seconds and no marker is needed.
@app.function(cpu=4, memory=8192, retries=0, timeout=600, volumes={volume.MOUNT: models})
def check_job(deadline: float, inputs: dict) -> dict:
    volume.check_deadline(deadline)
    root = tempfile.mkdtemp()
    inputs["clips"] = japanese.stand_in_clips(root, len(inputs["messages"]))
    return japanese.run(root, lambda: None, deadline, "/root/locks/models.json", root, inputs, True)


def texts() -> dict:
    """The persona, the user messages and the questions that this task wrote for the probe."""
    persona, messages, questions = (path.read_text(encoding="utf-8") for path in (PERSONA, MESSAGES, QUESTIONS))
    return {"persona": persona, "messages": messages.splitlines(), "questions": questions.splitlines()}


@app.local_entrypoint()
def check():
    inputs = texts()
    inputs |= {name: japanese.spread(inputs[name], 12) for name in ("messages", "questions")}
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), 4, 8)
    print(japanese.render(check_job.remote(time.time() + 600, inputs), usd))


@app.local_entrypoint()
def download(minutes: int = 60):
    if MANIFEST.exists():
        sys.exit(f"{MANIFEST} is there: the clips were downloaded, and a second run would spend another download")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = download_job.with_options(timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes)
    print(f"run {run_id}, function call {call.object_id}")
    MANIFEST.write_text(json.dumps(call.get(), indent=1) + "\n", encoding="utf-8")


@app.local_entrypoint()
def probe(minutes: int = 20, full: bool = False):
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} is missing: run download first")
    inputs = texts() | {"clips": json.loads(MANIFEST.read_text(encoding="utf-8"))["clips"]}
    rows = tuple(len(inputs[name]) for name in ("clips", "messages", "questions"))
    if not full:
        inputs["clips"] = dict(japanese.spread(list(inputs["clips"].items()), SMOKE))
        inputs |= {name: japanese.spread(inputs[name], SMOKE) for name in ("messages", "questions")}
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, GPU)
    report = REPORT.read_text(encoding="utf-8")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = probe_job.with_options(timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, inputs)
    print(f"run {run_id}, function call {call.object_id}")
    section = japanese.render(call.get(), usd, None if full else rows)
    print(section)
    REPORT.write_text(japanese.fill(report, "## Results" if full else "## Smoke run", section), encoding="utf-8")
