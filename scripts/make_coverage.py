"""Coverage sentences (task M1-10): their text, and what the records of them cover.

    SAPLEX_TASK=M1-10 modal run --detach scripts/make_coverage.py::text                              smoke run: 64
    SAPLEX_TASK=M1-10 modal run --detach scripts/make_coverage.py::text --count 15000 --minutes 90   the sentences
    python scripts/make_coverage.py <folder> [<records.json> ...]                                    the table

`text` has Gemma 4 31B write the sentences on one H200 (`saplex.datagen.coverage`) and leaves them below
`<task>/<run id>/` on the volume of the runs, in the form of a text generation run:
`scripts/tts_bakeoff.py::records --stage talker` makes their records. The job ends at its deadline, `--minutes` after
the command started, with the sentences it has, and is attempted once per run. `<folder>` is that run
(`modal volume get saplex-runs <task>/<run id>`); with the `records.json` of the runs that made the records, the
table counts the sentences in the records alone.
"""

import json
import os
import sys
import time
from pathlib import Path

import modal

from saplex.cloud import japanese, volume
from saplex.datagen import coverage

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M1-10")
GPU, CORES, GIB = "H200", 8, 96  # 58.3 GiB of weights pass through the memory of the host

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # pyproject.toml declares these pins as the extras `thinker` and `textgen`.
    .uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "fugashi==1.5.2", "unidic-lite==1.0.8")
    # No job of this app asks the hub for anything. A container imports this file again and reads its task here.
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-make-coverage", image=image, tags={"task": TASK})


# `timeout` counts the seconds of one attempt; `text` replaces it with its minutes and ten more, in which the job
# writes what it has at the deadline.
@app.function(
    gpu=GPU,
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,  # the container ends with the job and bills no idle minute
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def text_job(run_id: str, deadline: float, count: int, seed: int) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    return coverage.run(out, runs.commit, deadline, "/root/locks/models.json", count, seed, False)


@app.local_entrypoint()
def text(count: int = 64, seed: int = 0, minutes: int = 15):
    usd = japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), CORES, GIB, GPU)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = text_job.with_options(timeout=60 * minutes + 600).spawn(run_id, time.time() + 60 * minutes, count, seed)
    print(f"run {run_id}, function call {call.object_id}, at most ${(60 * minutes + 600) * usd:.2f}")
    result = call.get()
    print(json.dumps({name: result[name] for name in ("sentences", "counts", "coverage", "steps")}, ensure_ascii=False))
    print(f"{result['seconds']['job']:.0f} s, ${result['seconds']['job'] * usd:.2f} at list price")


if __name__ == "__main__":
    results = [json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[2:]]
    print(coverage.render(sys.argv[1], {row for result in results for row in result["kept"]} if results else None))
