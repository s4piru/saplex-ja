"""The phases of the worker's cold start on its host, without a deployment (task M7-C7).

    SAPLEX_TASK=M7-C7 modal run --detach scripts/measure_start.py [--head /runs/M7-D3/<run id>/pack.pt] [--starts 2]

One new container with the image, the host and the volumes of the worker of `saplex.serve.cloud_app` starts that
worker as a deployment does (closed: SAPLEX_OPEN is not set), `--starts` times one after the other, and ends each
as soon as it listens: the first start reads its files for the first time on that host, the next ones read them
again (`saplex.cloud.paper.cold`). With `--head`, the head pack on the volume of the runs, the worker has its head
(`SAPLEX_HEAD`), and a start ends when the worker says that the head is built behind it. Nothing is deployed and
nothing is reached from outside.

What every start took by phase (`saplex.serve.paper_worker.phases`), with the peaks of its memory, is written to
`M7-C7/<run id>/starts.json` on the volume of the runs after each start, and printed with `queued_s`, the seconds
from the call to the start of the container (two clocks), and the list price of the container.
"""

import json
import os
import time
from pathlib import Path

os.environ["SAPLEX_ENGINE"] = "paper_ja"  # before the app of the demo is imported: its worker is that of this engine

import modal

from saplex import locks
from saplex.cloud import paper, volume
from saplex.serve import cloud_app

TASK = os.environ.get("SAPLEX_TASK", "M7-C7")
LIMIT_S = 900  # the ceiling of a container: two starts with the head take about 6 minutes, 11 without the cache
checkout = Path(__file__).resolve().parents[1]
app = modal.App("saplex-measure-start", tags={"task": TASK})
runs = modal.Volume.from_name(volume.RUNS)
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)


@app.function(
    image=cloud_app.worker_image,
    gpu=cloud_app.GPU,
    cpu=cloud_app.CORES,
    memory=1024 * cloud_app.GIB,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},  # the runs are written here: the file of the starts
    max_containers=1,
    single_use_containers=True,  # a new container for every call, and none waits with its GPU for a next one
    retries=0,
    timeout=LIMIT_S,
)
def start_job(out: str, head: str, starts: int) -> dict:
    os.environ["SAPLEX_HEAD"] = head  # of the worker; empty: no head pack
    return paper.cold(cloud_app._paper, starts, out, runs.commit, bool(head))


@app.local_entrypoint()
def main(head: str = "", starts: int = 2):
    out = f"{volume.RUNS_MOUNT}/{TASK}/{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}/starts.json"
    called = time.time()
    found = start_job.remote(out, head, starts)
    seconds = time.time() - found["booted"]
    print(json.dumps(found | {"out": out, "head": head, "queued_s": round(found["booted"] - called, 1)}, indent=1))
    prices = json.loads((checkout / "locks" / "prices.json").read_text(encoding="utf-8"))
    print(f"${float(locks.usd_per_second(prices, cloud_app.GPU, cloud_app.CORES, cloud_app.GIB)) * seconds:.2f}")
