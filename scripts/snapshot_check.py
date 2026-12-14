"""The paper engine in a GPU memory snapshot, in a temporary deployed app (task M7-C7, step 4).

    SAPLEX_TASK=M7-C7 modal deploy scripts/snapshot_check.py      the app saplex-snapshot-check, no endpoint
    python scripts/snapshot_check.py <out.jsonl> [--cold]         one call, its result appended to <out.jsonl>
    modal app stop saplex-snapshot-check                           when done, and after any failure

Memory snapshots exist only in deployed apps. Before the snapshot (`snap=True`) the class starts the child of
`saplex.cloud.snapshot` on the image, the host and the files of the worker of `saplex.serve.cloud_app`: the
engine as the worker starts it, its head built (with the head pack of the release), and its check held
once. A container restored from the snapshot has that child as it was. Every call takes a new container (restored
once there is a snapshot), holds the check again in the child and, with `--cold`, in a new child on the same host.
Outputs vary between containers, so each is compared within one container. The class has no web endpoint: nothing
of the app is reachable from the internet.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["SAPLEX_ENGINE"] = "paper_ja"  # before the app of the demo is imported: its worker is that of this engine

import modal

from saplex.cloud import precompile, snapshot, upstream, volume
from saplex.serve import cloud_app

APP = "saplex-snapshot-check"
TASK = os.environ.get("SAPLEX_TASK", "M7-C7")
HEAD = "/runs/M7-D3/20261214T062358Z/pack.pt"  # the head pack of the release, of the C2 profile (decision 0162)
PERSONA = "/configs/persona_ja.txt"  # the head's system message, in the image of the worker
ARGS = {"profile": cloud_app.PROFILE, "pack": HEAD, "folder": "/runs/M6-06/inputs/ojt", "seconds": 36.0}
LIMIT_S = 900  # a start with the head and a check take about 5 minutes; a call with a second start about as long
app = modal.App(APP, tags={"task": TASK})


@app.cls(
    image=cloud_app.worker_image,
    gpu=cloud_app.GPU,
    cpu=cloud_app.CORES,
    memory=1024 * cloud_app.GIB,
    volumes={
        volume.MOUNT: modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True),
        volume.RUNS_MOUNT: modal.Volume.from_name(volume.RUNS).with_mount_options(read_only=True),
    },
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    max_containers=1,
    single_use_containers=True,  # every call a new container, and none waits with its GPU for a next one
    retries=0,
    timeout=LIMIT_S,
    startup_timeout=LIMIT_S,
)
class Check:
    @modal.enter(snap=True)
    def prepare(self) -> None:
        """Before the snapshot: the child started and its first check held, with the host that did it."""
        began, host = time.time(), upstream.host()  # first: what fails here costs no start of the engine
        self.args = ARGS | {"persona": Path(PERSONA).read_text(encoding="utf-8").strip()}
        self.child = snapshot.Child(self.args)
        self.made = {"began": began, "ready": time.time(), "host": host, "phases": self.child.phases()}
        self.made |= {"task": os.environ.get("MODAL_TASK_ID"), "check": self.child.first}

    @modal.enter(snap=False)
    def resume(self) -> None:
        self.resumed = time.time()
        self.booted = self.resumed - float((upstream.PROC / "uptime").read_text().split()[0])

    @modal.method()
    def check(self, cold: bool) -> dict:
        """The check held again in the child, and with `cold` in a new child too, with the host of this call."""
        found = {"made": self.made, "resumed": self.resumed, "booted": self.booted, "host": upstream.host()}
        found |= {"task": os.environ.get("MODAL_TASK_ID"), "again": self.child.check()}
        if cold:
            self.child.end()
            began = time.time()
            self.child = snapshot.Child(self.args)
            found["cold"] = {"seconds": time.time() - began, "phases": self.child.phases(), "check": self.child.first}
        return found | {"ended": time.time()}


def same(one: dict, other: dict) -> bool:
    return all(one[part] == other[part] for part in precompile.SAME)


def drive(out: str, cold: bool) -> dict:
    """One call of the deployed check: its result is appended to `out`, and what it says is returned."""
    called = time.time()
    found = modal.Cls.from_name(APP, "Check")().check.remote(cold)
    found |= {"called": called, "returned": time.time()}
    with open(out, "a", encoding="utf-8") as file:
        file.write(json.dumps(found, ensure_ascii=False) + "\n")
    return summary(found)


def summary(found: dict) -> dict:
    """What a call says: whether its container was restored, the seconds of the start before the snapshot and from
    the call to the restore, its host and whether the snapshot was made on that host, which checks agree, and the
    p99 of the steps of the check held again."""
    made, called = found["made"], found["called"]
    said = {"restored": made["ready"] < called, "made_s": round(made["ready"] - made["began"], 1)}
    said |= {"resumed_s": round(found["resumed"] - called, 1), "call_s": round(found["returned"] - called, 1)}
    said |= {"host": found["host"], "made_on_this_host": found["host"] == made["host"]}
    said["same"] = {"again": same(made["check"], found["again"])}
    if "cold" in found:
        said["same"] |= {"cold": same(made["check"], found["cold"]["check"])}
        said["same"] |= {"cold_again": same(found["again"], found["cold"]["check"])}
    said["p99"] = {name: steps["p99"] for name, steps in found["again"]["steps"].items()}
    return said


if __name__ == "__main__":
    print(json.dumps(drive(sys.argv[1], "--cold" in sys.argv[2:]), indent=1))
