"""Write the browser-path variants (`opus16`, `ns`) of the stored E11 and fact sets beside each set (task M7-A1;
`saplex.eval.variants`): the synthetic sets on the volume of the runs, the sets of real speech on the private data
volume, where they stay.

    SAPLEX_TASK=M7-A1 modal run --detach scripts/make_variants.py

One CPU job. It prints the items of every variant set it wrote, and its seconds.

    SAPLEX_TASK=M7-C8 modal run --detach scripts/make_variants.py::silence
    SAPLEX_TASK=M7-C8 modal run scripts/make_variants.py::split --run <task>/<run id> --folder <set folder>

`silence` writes the variant `silence` (the step of the training chain, M7-C8) of the sets of dev that the check of
decision 0140 reads: the E1 set and the two E11 sets of the timing check of C1. `split` reads the rows of a run of the
plan that read such a variant (`configs/eval/c8_silence.json` runs each set and its variant) and counts them for the silenced items and for the plain copies, apart.
"""

import json
import os
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, volume
from saplex.eval import variants

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M7-A1")
CORES, GIB = 4, 16
GROUPS = ("dev-voices", "sealed-voices", "ojt-dev", "ojt-sealed")
SETS = f"{volume.RUNS_MOUNT}/M7-A1/sets"  # the synthetic sets, whatever the task of the run
SYNTHETIC = [f"{kind}-{group}" for kind in ("e11", "facts") for group in GROUPS]
REAL = [f"{kind}-common-voice-{split}" for kind in ("e11", "facts") for split in ("dev", "sealed")]

runs = modal.Volume.from_name(volume.RUNS)
data = modal.Volume.from_name(commonvoice.NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("numpy>=1.26,<3", "fugashi==1.5.2", "unidic-lite==1.0.8")
    .add_local_python_source("saplex")
)
app = modal.App("saplex-make-variants", image=image, tags={"task": TASK})


@app.function(cpu=CORES, memory=1024 * GIB, timeout=3600, volumes={volume.RUNS_MOUNT: runs, commonvoice.MOUNT: data})
def make(folders: list, names: list) -> dict:
    began, made = time.time(), {}
    for folder in folders:
        made |= variants.write(folder, names)
        print(f"{folder}: {time.time() - began:.0f} s", flush=True)
    runs.commit()
    data.commit()
    return {"sets": made, "seconds": time.time() - began}


@app.local_entrypoint()
def main():
    folders = [f"{SETS}/{name}" for name in SYNTHETIC]
    folders += [f"{commonvoice.MOUNT}/sets/{name}" for name in REAL]
    result = make.remote(folders, list(variants.DEFAULT))
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    usd = result["seconds"] * japanese.price(prices, CORES, GIB)
    print(
        f"{len(result['sets'])} variant sets in {result['seconds']:.0f} s, ${usd:.2f} at list price: {result['sets']}"
    )


@app.local_entrypoint()
def silence():
    folders = [f"{commonvoice.MOUNT}/sets/{name}" for name in ("e1-jchat-dev-v2", "e11-common-voice-dev")]
    result = make.remote([*folders, f"{SETS}/e11-dev-voices"], ["silence"])
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    print(f"{result['seconds']:.0f} s, ${result['seconds'] * japanese.price(prices, CORES, GIB):.2f} at list price")
    print(json.dumps(result["sets"], indent=1))


@app.function(cpu=CORES, memory=1024 * GIB, volumes={volume.RUNS_MOUNT: runs, commonvoice.MOUNT: data})
def count(run: str, folder: str) -> dict:
    index = json.loads(Path(folder, "index.json").read_text(encoding="utf-8"))
    rows = json.loads(Path(volume.RUNS_MOUNT, run, "result.json").read_text(encoding="utf-8"))["runs"]
    return {one["name"]: variants.split(one["rows"], index) for one in rows if one["name"] == index["name"]}


@app.local_entrypoint()
def split(run: str, folder: str):
    print(json.dumps(count.remote(run, folder), indent=1))
