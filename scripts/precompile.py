"""The compiler's cache of the served engine, built and checked offline (task M7-C7).

    SAPLEX_TASK=M7-C7 modal run --detach scripts/precompile.py [--head /runs/M7-D3/<run id>/pack.pt]

One container with the image, the host and the models of the worker of `saplex.serve.cloud_app` starts the engine
of the served profile twice, with its head (`--head`: its head pack, for the conversations of the check): the
first start compiles and saves the cache of its steps, the second loads it, and both hold the check
(`saplex.cloud.precompile`). Only if the second left the tokens, the scripts and the codes of the first is the
cache copied to the volume of the runs, as `compiled/<key>.bin`, where a worker of the same image, code, profile
and GPU finds it (`saplex.serve.engines.compiled`). Run it again after a change of any of them, before a
deployment: a worker without the cache of its key compiles as before and says so.

The phases of both starts, the times of the steps and what the check found are written to
`<task>/<run id>/result.json` on the volume of the runs and printed, with the list price of the container.
"""

import json
import os
import time
from pathlib import Path

os.environ["SAPLEX_ENGINE"] = "paper_ja"  # before the app of the demo is imported: its worker is that of this engine

import modal

from saplex import locks
from saplex.cloud import precompile, volume
from saplex.serve import cloud_app
from saplex.serve.engines import compiled

TASK = os.environ.get("SAPLEX_TASK", "M7-C7")
QUESTIONS = "/runs/M6-06/inputs/ojt"  # the questions in the voice of Open JTalk (task M6-06)
checkout = Path(__file__).resolve().parents[1]
app = modal.App("saplex-precompile", tags={"task": TASK})
runs = modal.Volume.from_name(volume.RUNS)
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)


@app.function(
    image=cloud_app.worker_image,
    gpu=cloud_app.GPU,
    cpu=cloud_app.CORES,
    memory=1024 * cloud_app.GIB,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},  # the runs are written here: the result and the cache
    max_containers=1,
    retries=0,
    timeout=600,  # `main` replaces it with the seconds to its deadline
)
def precompile_job(run_id: str, deadline: float, args: dict) -> dict:
    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run_id)
    found = precompile.build(out, compiled.ROOT, args | {"profile": cloud_app.PROFILE}, deadline, runs.commit)
    return found | {"seconds": time.time() - began}


@app.local_entrypoint()
def main(head: str = "", questions: str = QUESTIONS, seconds: float = 36.0, minutes: int = 30):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    persona = (checkout / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    args = {"persona": persona, "pack": head or None, "folder": questions, "seconds": seconds}
    job = precompile_job.with_options(timeout=60 * minutes)
    found = job.remote(run_id, time.time() + 60 * minutes, args)
    print(json.dumps(found | {"run": f"{TASK}/{run_id}"}, ensure_ascii=False, indent=1))
    prices = json.loads((checkout / "locks" / "prices.json").read_text(encoding="utf-8"))
    host = locks.usd_per_second(prices, cloud_app.GPU, cloud_app.CORES, cloud_app.GIB)
    print(f"${float(host) * found['seconds']:.2f}")
