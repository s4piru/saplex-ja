"""The keys of the talker candidates on the real checkpoint, and the frame time and memory of candidate D on an H200.

    modal run scripts/measure_talker.py::keys                                           no GPU: the key audit
    modal run --detach scripts/measure_talker.py::measure                               smoke run: 100 frames
    modal run --detach scripts/measure_talker.py::measure --frames 3000 --minutes 25    the measurement

`keys` builds all four candidates on the device "meta" from the files on the model volume, so moshi's own classes are
checked against the classification and no weight stays in memory; it writes `tests/fixtures/llm_jp_moshi_v1_keys.json`
and the key tables of `docs/reports/M0-13-talker-keys.md`. `measure` writes the table of speed and memory of that
report, also in a smoke run. A job ends at its deadline, `--minutes` after the command started; `measure` is attempted
once per run and keeps what it measured on the volume of the runs.
"""

import json
import tempfile
import time
from pathlib import Path

import modal

from saplex import locks
from saplex.cloud import volume
from saplex.model import talker_keys, talker_report
from saplex.stream import Spec

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
REPORT = ROOT / "docs" / "reports" / "M0-13-talker-keys.md"
FIXTURE = ROOT / "tests" / "fixtures" / "llm_jp_moshi_v1_keys.json"
MOSHI = ("llm-jp/llm-jp-moshi-v1", "model.safetensors")
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
SPEC = Spec.from_first_id()
CONTROL = range(SPEC.pad, SPEC.se + 1)  # the ids of the 17 control tokens
CORES, GIB = 8, 64  # the host of an H200 in spec 08, $5.88 an hour with the GPU
# The stand-in for the thinker fills this much of the GPU: the peak of the authors' whole demo on an H200, "about
# 112 GB", read as GiB, which is the larger reading.
THINKER_BYTES = 112 * 2**30

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "moshi==0.2.13")  # pyproject.toml declares them as the extra `moshi`
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"})  # no job of this app asks the hub for anything
    .add_local_python_source("saplex")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-measure-talker", image=image, tags={"task": "M0-13"})


def config(device):
    """The `cfg` of `build_talker` for the two checkpoints on the mounted volume, after `verify` has checked them.

    `verify` gets the records of these two files only (20.4 GB): a pass over the whole volume takes about 150 s.
    """
    files = [
        Path(volume.HF_HOME, "hub", "models--" + repo.replace("/", "--"), "snapshots", volume.MODELS[repo], name)
        for repo, name in (MOSHI, QWEN)
    ]
    lock = json.loads(Path("/root/locks/models.json").read_text(encoding="utf-8"))
    mine = Path(tempfile.mkdtemp(), "models.json")
    mine.write_text(json.dumps({key: lock[key] for key in (str(f.relative_to(volume.MOUNT)) for f in files)}))
    if problems := locks.verify({mine: volume.MOUNT}):
        raise RuntimeError("\n".join(problems))
    return {"moshi": files[0], "qwen": files[1], "lm": {}, "control": CONTROL, "device": device}


# Writes nothing and uses no GPU, so a second attempt costs its own seconds only and no marker is needed.
@app.function(cpu=2, memory=8192, retries=0, timeout=600, volumes={volume.MOUNT: models})
def keys_job(deadline: float) -> dict:
    from saplex.model.talker_build import build_talker

    started = time.time()
    volume.check_deadline(deadline)
    cfg = config("meta")
    seconds = {"verify": time.time() - started, "build": {}}
    for candidate in talker_keys.LAYERS:
        volume.check_deadline(deadline)
        begun = time.time()
        build_talker(candidate, cfg)
        seconds["build"][candidate] = round(time.time() - begun, 1)
    return {
        "table": talker_keys.shapes(cfg["qwen"])[talker_keys.QWEN_TABLE],
        "sha256": talker_keys.sha256(cfg["qwen"], talker_keys.QWEN_TABLE),
        "checkpoint": talker_keys.shapes(cfg["moshi"]),
        "seconds": seconds,
    }


# `timeout` counts the seconds of one attempt; the entry point replaces it with the minutes it is given.
@app.function(
    gpu="H200",
    cpu=CORES,
    memory=1024 * GIB,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def measure_job(run_id: str, deadline: float, frames: int) -> dict:
    import torch
    from moshi.modules.lora import replace_lora_with_linear

    from saplex.model import talker_bench
    from saplex.model.talker_build import build_talker

    started = time.time()
    out = Path(volume.RUNS_MOUNT, "M0-13", run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    cfg = config("cuda")
    verified = time.time()
    lm, _ = build_talker("D", cfg)
    lm.eval()
    result = {
        "run": run_id,
        "frames": frames,
        "warmup": talker_bench.WARMUP,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "total": torch.cuda.mem_get_info()[1],
        "seconds": {"verify": verified - started, "build": time.time() - verified},
        "rows": [],
    }

    def row(name, make_stub=None):
        """Measure `frames` frames and keep the row on the volume. A row that runs out of GPU memory says so."""
        volume.check_deadline(deadline)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        begun = time.time()
        try:
            talker, before = talker_bench.frame_times(lm, frames, SPEC.pad, make_stub and make_stub())
        except torch.OutOfMemoryError as error:
            found = {"error": str(error)}
        else:
            found = {
                "talker": talker,
                "stub": before if make_stub else None,
                "allocated": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "used": result["total"] - torch.cuda.mem_get_info()[0],
            }
        result["rows"].append({"name": name, "seconds": time.time() - begun, **found})
        result["seconds"]["job"] = time.time() - started
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        runs.commit()

    row("D alone, LoRA not merged")
    with torch.no_grad():
        replace_lora_with_linear(lm.transformer)
    row("D alone, LoRA merged")
    row(
        "D with LoRA merged, next to the stand-in for the thinker",
        lambda: talker_bench.ThinkerStub(talker_bench.THINKER, THINKER_BYTES, lm.context, "cuda"),
    )
    return result


@app.local_entrypoint()
def keys(minutes: int = 10):
    found = keys_job.with_options(timeout=60 * minutes).remote(time.time() + 60 * minutes)
    print(f"{found['seconds']['verify']:.0f} s for verify; to build on meta: {found['seconds']['build']}")
    lines = ",\n".join(f"{json.dumps(name)}: {json.dumps(shape)}" for name, shape in found["checkpoint"].items())
    table = f'"table": {json.dumps(found["table"])},\n"sha256": "{found["sha256"]}"'
    FIXTURE.write_text(f'{{\n{table},\n"checkpoint": {{\n{lines}\n}}\n}}\n', encoding="utf-8")
    tables = talker_report.key_tables(found["checkpoint"], found["table"], found["sha256"], len(CONTROL))
    REPORT.write_text(
        talker_report.section(REPORT.read_text(encoding="utf-8"), "## Key tables", tables), encoding="utf-8"
    )


@app.local_entrypoint()
def measure(frames: int = 100, minutes: int = 10):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = measure_job.with_options(timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, frames)
    print(f"run {run_id}, function call {call.object_id}")
    result = call.get()
    body = talker_report.speed(result, CORES, GIB)
    unit = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))["usd_per_second"]
    host = ((1, unit["gpu"]["H200"]), (CORES, unit["cpu_core"]), (GIB, unit["memory_gib"]))
    usd = sum(count * float(price.removesuffix("/3600")) / 3600 for count, price in host)
    print(f"{body}\n{talker_report.spend(result, usd)}")
    REPORT.write_text(
        talker_report.section(REPORT.read_text(encoding="utf-8"), "## Speed and memory", body), encoding="utf-8"
    )
