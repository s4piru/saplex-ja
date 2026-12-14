"""The native-mode thinker on stored sets (task M7-A7, gate 1 of plan v2): facts and transcripts on one H200.

    modal run scripts/native_facts.py::speak                                           no GPU: the pilot sets
    modal run --detach scripts/native_facts.py::main --sets /runs/M7-A7/pilot-set,/runs/M7-A7/pilot-cer
    modal run --detach scripts/native_facts.py::main --sets /data/sets/<name>,/runs/M7-A1/sets/<name> --minutes 30

`main` loads the frozen thinker once and runs every set given (kind `facts` or `cer`; a sealed set needs
`--gate 4`); the rows are in `/runs/<task>/<run id>/result.json`, one per item, by the id of the item. `speak`
writes the sets of `configs/eval/native_pilot.json` in the voice of Open JTalk. A job ends at its deadline,
`--minutes` after the command started, and is attempted once per run. Before a run, hash the weights on a CPU:
`modal run scripts/fetch_models.py::verify` (decision 0009).
"""

import json
import os
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, volume
from saplex.eval import native
from saplex.eval.sets import RATE

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M7-A7")
GPU, CORES, GIB = "H200", 8, 96  # the 59 GiB of the thinker's weights pass through the memory of the host

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
data = modal.Volume.from_name(commonvoice.NAME).with_mount_options(read_only=True)
base = modal.Image.debian_slim(python_version="3.12")
env = {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK}  # no job asks the hub for anything
image = (
    # pyproject.toml declares these pins as the extra `thinker`: the image of the other jobs of the native ear.
    base.uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "soundfile==0.14.0", "soxr==1.2.0")
    .env(env)
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
voice = (
    # pyproject.toml declares these pins as the extra `openjtalk`. The package is built from its source, and its
    # first call downloads the dictionary: both happen here, once.
    base.apt_install("build-essential", "cmake")
    .uv_pip_install("pyopenjtalk==0.4.1", "soxr==1.2.0")
    .run_commands("python -c 'import pyopenjtalk; pyopenjtalk.tts(\"あ\")'")
    .env({"SAPLEX_TASK": TASK})
    .add_local_python_source("saplex")
)
app = modal.App("saplex-native-facts", image=image, tags={"task": TASK})


@app.function(
    gpu=GPU,
    cpu=CORES,
    memory=1024 * GIB,
    retries=0,
    timeout=600,
    single_use_containers=True,  # the container ends with the job and bills no idle minute
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, commonvoice.MOUNT: data},
)
def facts_job(run_id: str, deadline: float, folders: list, gate: int, persona: str, size: int) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    runs.reload()  # the lines of sets.USED that jobs before this one committed, before it adds its own
    volume.check_deadline(deadline)
    return native.run(out, runs.commit, deadline, "/root/locks/models.json", folders, gate, persona, size)


# Uses no GPU and writes the same files again, so a second attempt costs its own seconds and no marker is needed.
@app.function(image=voice, cpu=2, memory=4096, retries=0, timeout=600, volumes={volume.RUNS_MOUNT: runs})
def speak_job(sets: list) -> list:
    import numpy as np
    import pyopenjtalk
    import soxr

    def speak(text):
        samples, rate = pyopenjtalk.tts(text)  # in the range of 16 bits
        return np.clip(soxr.resample(samples, rate, RATE), -32768, 32767).astype("<i2").tobytes()

    folders = [str(Path(volume.RUNS_MOUNT, TASK, index["name"])) for index in sets]
    for folder, index in zip(folders, sets, strict=True):
        native.store(folder, index, speak)
    runs.commit()
    return folders


def usd() -> float:
    """The list price of a second of the host of `facts_job`."""
    return japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), CORES, GIB, GPU)


@app.local_entrypoint()
def speak():
    print(speak_job.remote(json.loads((ROOT / "configs" / "eval" / "native_pilot.json").read_text(encoding="utf-8"))))


@app.local_entrypoint()
def main(sets: str, gate: int = 0, size: int = 8, minutes: int = 20):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on {GPU}: at most ${60 * minutes * usd():.2f} at list price")
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    job = facts_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, sets.split(","), gate, persona, size).get()
    for one in result["sets"]:
        print(json.dumps({key: value for key, value in one.items() if key != "rows"}, ensure_ascii=False))
    print(f"{result['seconds']}, ${result['seconds']['job'] * usd():.2f}")
