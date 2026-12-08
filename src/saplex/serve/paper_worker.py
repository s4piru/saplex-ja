"""The worker of the paper engine: a process of the authors' Python that opens the engine and serves it
(docs/spec/07-serving.md, "Operating mode").

    python -m saplex.serve.paper_worker <profile> <port>

The container of the worker starts it (`saplex.serve.cloud_app`): torch, moshi and the authors' package are in the
authors' environment alone, and that environment has the server and its WebSocket library too. The engine is
stepped by the thread that opened it. The process ends with its container.

The revision that the worker tells a client is the run of `scripts/run_paper.py::pack` whose files the profile
names, as `<task>/<run id>` on the volume of the runs.

With SAPLEX_RECORD=1 the engine keeps every conversation below `saplex.serve.recordings.MOUNT`, with its frame
log. The worker does not start if the deployment is open too (`saplex.serve.gateway.recording`).
"""

import os
import re
import sys
import time
from pathlib import Path

from saplex.serve import gateway, recordings
from saplex.serve.engines import paper_ja
from saplex.serve.protocol import MAX_CONTROL_BYTES
from saplex.serve.worker import worker_app

PACK = r"ckpt: /runs/(\S+)/checkpoints/thinker/"  # in a profile: the run whose files it names


def main(profile: str, port: str) -> None:
    import uvicorn

    began = time.monotonic()
    record = gateway.recording(os.environ)  # Limit: no recording in an open deployment
    revision = re.search(PACK, Path(profile).read_text(encoding="utf-8")).group(1)
    gateway.log_to(sys.stdout)
    engine = paper_ja.served(profile, watch=record, record=recordings.MOUNT if record else None)
    engine.open()  # their loader checks every file of the profile against its MD5
    print(f"cold start: the engine is open at {time.monotonic() - began:.1f} s")
    uvicorn.run(
        worker_app(engine, revision, engine.token_text),
        host="0.0.0.0",
        port=int(port),
        access_log=False,
        log_level="warning",
        lifespan="off",
        ws_max_size=MAX_CONTROL_BYTES,  # Limit: no message of a client is longer than 1024 bytes
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
