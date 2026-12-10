"""A delegated turn end to end, offline, on one H200 (task M7-D1).

    SAPLEX_TASK=M7-D1 modal run --detach scripts/delegate.py --minutes 40

One container opens the engine as it is served (`configs/serve/profile_ja_live.yaml`) with its head and holds the
conversations of `saplex.cloud.delegated`: turns of the stored dev sets `--e11` and `--facts`, each delegated for
the mouth, and the conversations of task M7-A5 over `--questions` without the head and with a head that is never
asked. It writes `result.json` below `<task>/<run id>/` on the volume of the runs after every row and prints it.
The job ends at its deadline, `--minutes` after the command.

    SAPLEX_TASK=M7-D1 modal run --detach scripts/delegate.py::stopped --minutes 38

The same container for decision 0125 (`saplex.cloud.delegated.stopped`): the items of the dev fact sets `--facts`,
each held as the code was and as it is; `result.json` after every item.
"""

import json
import time
from pathlib import Path

import modal
from profile_step import OJT
from run_paper import CORES, GIB, ROOT, TASK, host, image, machine, runs, usd

from saplex.cloud import paper, volume

sources = image.add_local_python_source("run_paper", "profile_step")
app = modal.App("saplex-delegate", image=sources, tags={"task": TASK})


@app.function(**host, **machine)
def delegate_job(run_id: str, deadline: float, args: dict) -> dict:
    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True)
    failed = None
    try:
        # `saplex.cloud.delegated.main`, or `stopped`
        paper.call(args.pop("action", "delegated"), args | {"out": str(out), "deadline": deadline}, deadline)
    except Exception as error:  # the rows before a failure are in the file
        failed = str(error)[-paper.SHOWN :]
    finally:
        runs.commit()
    file = out / "result.json"
    result = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    return result | {"seconds": time.time() - began} | ({"failed": failed} if failed else {})


@app.local_entrypoint()
def main(questions: str = OJT, e11: str = "e11-dev-voices", facts: str = "facts-dev-voices", minutes: int = 40):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes, CORES[1], GIB[1]):.2f} at list price")
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    args = {"questions": questions, "e11": e11, "facts": facts, "persona": persona}
    job = delegate_job.with_options(timeout=60 * minutes + 300)
    result = job.spawn(run_id, time.time() + 60 * minutes, args).get()
    for one in result.get("rows", {}).values():  # the text of the scripts is in the file
        one.pop("scripts", None)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"${usd(result['seconds'], CORES[0], GIB[0]):.2f}")


@app.local_entrypoint()
def stopped(facts: str = "facts-dev-voices,facts-common-voice-dev", minutes: int = 38):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes + 300, CORES[1], GIB[1]):.2f} at list price")
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    args = {"action": "stopped", "facts": facts.split(","), "persona": persona}
    job = delegate_job.with_options(timeout=60 * minutes + 300)
    result = job.spawn(run_id, time.time() + 60 * minutes, args).get()
    print(f"{len(result.get('items', []))} items, ${usd(result['seconds'], CORES[0], GIB[0]):.2f}")
