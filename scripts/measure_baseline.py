"""Measure the baseline engine on a GPU: one Japanese clip replayed through LLM-jp-Moshi-v1.

    modal run scripts/measure_baseline.py --frames 100 --minutes 5   smoke run on an L4: the first 100 frames (8 s)
    modal run --detach scripts/measure_baseline.py                   the clip and 20 s of silence on an L4
    modal run --detach scripts/measure_baseline.py --gpu A10         the same on an A10
    SAPLEX_TASK=M3-04 modal run --detach scripts/measure_baseline.py::evaluate --data M1-10/<run id>,M1-10/<run id>

The job takes the first clip of Common Voice Japanese on the data volume (in the order of the paths), writes it as a
24 kHz file with SILENCE seconds of silence after it and replays that file with `scripts/replay.py`. The reply and
the numbers go to /runs/M1b-02/<run id>/ on the runs volume, and the command prints the numbers
(docs/reports/M1b-02-baseline.md says what they are). A job ends at its deadline, `--minutes` after the command
started; a run is attempted once.

`evaluate` runs the engine offline over the items of JA-FDB-mini that the single turns of `dev` give, at most
`--count` as they are and `--paused` with a thinking pause, or `--barged` items of E4 from the run `--plain`, and
writes `traces.json` and `result.json`, the scores, below `<task>/<run id>/`
(`saplex.eval.run`). The task is M1b-02 unless SAPLEX_TASK names another. SAPLEX_MOSHI=0.2.2 builds the image with
the packages of the model card in the place of the pinned ones (decision 0013).
"""

import json
import os
import resource
import time
import wave
from importlib.metadata import version
from pathlib import Path

import modal
import numpy as np
import replay

from saplex import locks
from saplex.cloud import volume
from saplex.eval import run

TASK = os.environ.get("SAPLEX_TASK", "M1b-02")
MOSHI = os.environ.get("SAPLEX_MOSHI", "0.2.13")
# pyproject.toml declares the first as the extra `moshi`; the second is the installation line of the model card.
PACKAGES = {"0.2.13": ("moshi==0.2.13", "torch==2.8.0"), "0.2.2": ("moshi==0.2.2", "sphn==0.1.12")}
LOCK = Path(__file__).resolve().parents[1] / "locks" / "models.json"
CLIPS = "/data/common-voice-27.0-ja"  # where M0-12 put its clips of Common Voice Japanese on the volume saplex-data
SILENCE = 20  # seconds of silence after the clip, in which the model answers

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name("saplex-data").with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*PACKAGES[MOSHI], "soundfile==0.14.0")
    # A container imports this file again and reads its task and its packages here.
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK, "SAPLEX_MOSHI": MOSHI})
    .add_local_python_source("saplex", "replay")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-measure-baseline", image=image, tags={"task": TASK})


# 4 cores and 16 GiB are the host of the baseline in the cost model of spec 07. The entry point sets the GPU.
@app.function(
    gpu="L4",
    cpu=4,
    memory=16384,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, "/data": data, volume.RUNS_MOUNT: runs},
)
def measure(run_id: str, deadline: float, frames: int) -> dict:
    import sphn
    import torch

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    engine = replay.ENGINES["llm_jp_moshi"]()
    # Only the records of the model that this job loads: 15.8 GB of the 110 GB on the volume.
    lock = json.loads(Path("/root/locks/models.json").read_text(encoding="utf-8"))
    mine = {path: record for path, record in lock.items() if Path(volume.MOUNT, path).parent == engine.root}
    (out / "models.json").write_text(json.dumps(mine, indent=2), encoding="utf-8")
    if problems := locks.verify({out / "models.json": volume.MOUNT}):
        raise RuntimeError("\n".join(problems))
    verified = time.time()

    clip = sorted(Path(CLIPS).rglob("*.mp3"))[0]
    speech, _ = sphn.read(clip, sample_rate=replay.SAMPLE_RATE)  # float32 [channels, samples], resampled
    pcm = np.concatenate([speech[0], np.zeros(SILENCE * replay.SAMPLE_RATE, np.float32)])
    replay.write_wav("/tmp/in.wav", pcm[: frames * engine.frame_samples or None])  # stays in the container
    volume.check_deadline(deadline)
    engine.open()
    loaded = time.time()
    volume.check_deadline(deadline)

    def clock():
        torch.cuda.synchronize()  # the GPU has finished what it was given before the time is read
        return time.perf_counter()

    outs, seconds = replay.replay(engine, replay.read_wav("/tmp/in.wav"), clock)
    replayed = time.time()
    replay.write_wav(out / "reply.wav", np.concatenate([step.pcm for step in outs]))
    with wave.open(str(out / "reply.wav"), "rb") as f:
        rate, samples = f.getframerate(), f.getnframes()
    numbers = replay.stats(outs, seconds, engine.token_text)
    free, total = torch.cuda.mem_get_info()
    result = {
        "run": run_id,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {name: version(name) for name in ("torch", "moshi", "sphn", "sentencepiece", "numpy")},
        "clip": {"name": clip.name, "sha256": locks.sha256(clip), "seconds": speech.shape[1] / replay.SAMPLE_RATE},
        "seconds": {
            "verify": verified - began,
            "load": loaded - verified,
            "replay": replayed - loaded,
            "job": time.time() - began,
        },
        "gpu_bytes": {
            "allocated_peak": torch.cuda.max_memory_allocated(),
            "reserved_peak": torch.cuda.max_memory_reserved(),
            "in_use": total - free,
            "total": total,
        },
        "host_peak_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **numbers,
        "reply": {"sample_rate": rate, "samples": samples, **numbers["reply"]},
    }
    (out / "step_ms.json").write_text(json.dumps([1000 * s for s in seconds]), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    runs.commit()
    return result


@app.function(
    gpu="L4", cpu=4, memory=16384, retries=0, timeout=600, volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs}
)
def evaluate_job(run_id: str, deadline: float, folders: list, count: int, paused: int, barged: int, plain: str) -> dict:
    began = time.time()
    volume.check_deadline(deadline)
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    plain = str(Path(volume.RUNS_MOUNT, plain))
    result = run.main(replay.ENGINES["llm_jp_moshi"](), folders, count, paused, out, barged, plain)
    runs.commit()
    return result | {"moshi": version("moshi"), "torch": version("torch"), "seconds": time.time() - began}


@app.local_entrypoint()
def evaluate(data: str, count: int = 1000, paused: int = 0, barged: int = 0, plain: str = "", minutes: int = 60):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-moshi{MOSHI}"
    job = evaluate_job.with_options(timeout=60 * minutes)
    print(f"run {run_id}")
    call = job.spawn(run_id, time.time() + 60 * minutes, data.split(","), count, paused, barged, plain)
    print(json.dumps(call.get(), indent=1))


@app.local_entrypoint()
def main(gpu: str = "L4", frames: int = 0, minutes: int = 10):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{gpu}"
    call = measure.with_options(gpu=gpu, timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, frames)
    print(f"run {run_id}, function call {call.object_id}")
    print(json.dumps(call.get(), ensure_ascii=False, indent=2))
