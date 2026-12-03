"""Measure the baseline engine on a GPU: one Japanese clip replayed through LLM-jp-Moshi-v1.

    modal run scripts/measure_baseline.py --frames 100 --minutes 5   smoke run on an L4: the first 100 frames (8 s)
    modal run --detach scripts/measure_baseline.py                   the clip and 20 s of silence on an L4
    modal run --detach scripts/measure_baseline.py --gpu A10         the same on an A10

The job takes the first clip of Common Voice Japanese on the data volume (in the order of the paths), writes it as a
24 kHz file with SILENCE seconds of silence after it and replays that file with `scripts/replay.py`. The reply and
the numbers go to /runs/M1b-02/<run id>/ on the runs volume, and the command prints the numbers
(docs/reports/M1b-02-baseline.md says what they are). A job ends at its deadline, `--minutes` after the command
started; a run is attempted once.
"""

import json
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
from saplex.serve.relay import SPEECH_PEAK
from saplex.text.charset import ALLOWED

TASK = "M1b-02"
LOCK = Path(__file__).resolve().parents[1] / "locks" / "models.json"
CLIPS = "/data/common-voice-27.0-ja"  # where M0-12 put its clips of Common Voice Japanese on the volume saplex-data
SILENCE = 20  # seconds of silence after the clip, in which the model answers

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name("saplex-data").with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("moshi==0.2.13", "torch==2.8.0")  # pyproject.toml declares these pins as the extra `moshi`
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"})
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
    reply = np.concatenate([step.pcm for step in outs])
    replay.write_wav(out / "reply.wav", reply)
    with wave.open(str(out / "reply.wav"), "rb") as f:
        rate, samples = f.getframerate(), f.getnframes()
    loud = [k for k, step in enumerate(outs) if np.abs(step.pcm).max() > SPEECH_PEAK]  # what the relay calls speech
    text = "".join(engine.token_text(step.token) for step in outs if step.token is not None)
    ms = 1000 * np.array(seconds)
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
        "frames": len(outs),
        "step_ms": {
            "mean": float(ms.mean()),
            **dict(zip(("p50", "p90", "p99"), np.percentile(ms, [50, 90, 99]).tolist(), strict=True)),
            "max": float(ms.max()),
            "over_80": int((ms > 80).sum()),
        },
        "gpu_bytes": {
            "allocated_peak": torch.cuda.max_memory_allocated(),
            "reserved_peak": torch.cuda.max_memory_reserved(),
            "in_use": total - free,
            "total": total,
        },
        "host_peak_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "reply": {
            "sample_rate": rate,
            "samples": samples,
            "peak": float(np.abs(reply).max()),
            "rms": float(np.sqrt(np.mean(reply**2))),
            "loud_frames": len(loud),
            "first_loud": loud[0] if loud else None,
            "last_loud": loud[-1] if loud else None,
        },
        "text": text,
        "text_tokens": sum(step.token is not None for step in outs),
        "japanese_chars": sum(c in ALLOWED for c in text),
        "other_chars": sum(c not in ALLOWED and not c.isspace() for c in text),
    }
    (out / "step_ms.json").write_text(json.dumps(ms.tolist()), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    runs.commit()
    return result


@app.local_entrypoint()
def main(gpu: str = "L4", frames: int = 0, minutes: int = 10):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{gpu}"
    call = measure.with_options(gpu=gpu, timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, frames)
    print(f"run {run_id}, function call {call.object_id}")
    print(json.dumps(call.get(), ensure_ascii=False, indent=2))
