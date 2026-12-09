"""The paper engine behind its worker on one H200, without a deployment (task M6-01).

    SAPLEX_TASK=M6-01 modal run --detach scripts/measure_live.py --data M3-03/20261206T150254Z

One container with the image, the host and the volumes of the worker of `saplex.serve.cloud_app` starts that worker
as a deployment does and is its client over the loopback interface, as the gateway is one: a conversation of 176 s
at real-time pace in the voices of the questions of the split `dev` in `--data` (a run of records on the volume of
the runs), then three short ones for the reset of the engine between two sessions (`saplex.cloud.paper.visit`).
Nothing is deployed or served to the outside, no ledger and no gateway run, and the way through the provider's
proxy is not in it. It prints what the client found, the seconds until the worker listened, and the lines of the
worker: its cold start, and for each conversation how long the steps of the engine took and how its input came.
"""

import json
import os
import time

os.environ["SAPLEX_ENGINE"] = "paper_ja"  # before the app of the demo is imported: its worker is that of this engine
# And the limits of a session as M6-01 had them: its conversation of 176 s is longer than the release allows.
os.environ |= {"SAPLEX_SESSION_S": "180", "SAPLEX_SILENCE_S": "45"}

import modal

from saplex.cloud import paper
from saplex.serve import cloud_app

TASK = os.environ.get("SAPLEX_TASK", "M6-01")
app = modal.App("saplex-measure-live", tags={"task": TASK})


@app.function(
    image=cloud_app.worker_image.add_local_python_source("smoke_deploy"),
    secrets=[modal.Secret.from_dict({"SAPLEX_ENGINE": "paper_ja"})],
    gpu=cloud_app.GPU,
    cpu=cloud_app.CORES,
    memory=1024 * cloud_app.GIB,
    volumes={
        mount: modal.Volume.from_name(name).with_mount_options(read_only=True) for mount, name in cloud_app.VOLUMES
    },
    max_containers=1,
    retries=0,
    timeout=1800,
)
def live_job(folders: list, deadline: float) -> dict:
    began = time.time()
    return paper.live(cloud_app._paper, folders, cloud_app.PORT, deadline) | {"seconds": time.time() - began}


@app.local_entrypoint()
def main(data: str, minutes: int = 20):
    found = live_job.remote(data.split(","), time.time() + 60 * minutes)
    print(json.dumps(found, ensure_ascii=False, indent=1))
