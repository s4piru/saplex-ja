"""Measure the head on the GPU of the mouth, on one H200 (task M7-A6).

    SAPLEX_TASK=M7-A6 modal run --detach scripts/colocate.py --minutes 40

One container opens the engine as it is served (`configs/serve/profile_ja_live.yaml`) once and holds
`--conversations` conversations of `--seconds` seconds for every row of the result (`saplex.cloud.colocate`): the
mouth alone, with an idle head on its thinker, and with a head that answers without a pause, in each way of giving
it its time. The audio files of `--questions`, a folder on a volume, are the user's turns of the mouth and, cut
to 5 s and 15 s, those of the head. It writes `result.json` below `<task>/<run id>/` on the volume of the runs
after every row and prints it. The job ends at its deadline, `--minutes` after the command. `--pack` names a pack
on the volume of the runs whose thinker the engine serves in the place of the profile's, `--ways` the ways of
giving the head its time that are measured (`saplex.cloud.colocate.WAYS`; all without), and `--run` a run that
ended early: its rows are kept and the rest is measured.
"""

import json
import time
from pathlib import Path

import modal
from profile_step import OJT
from run_paper import CORES, GIB, ROOT, TASK, host, image, machine, runs, usd

from saplex.cloud import paper, volume

sources = image.add_local_python_source("run_paper", "profile_step")
app = modal.App("saplex-colocate", image=sources, tags={"task": TASK})


@app.function(**host, **machine)
def colocate_job(run_id: str, deadline: float, args: dict) -> dict:
    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)  # a run that ended early goes on
    failed = None
    try:
        paper.call("colocate", args | {"out": str(out), "deadline": deadline}, deadline)  # `saplex.cloud.colocate.main`
    except Exception as error:  # the rows before a failure are in the file
        failed = str(error)[-paper.SHOWN :]
    finally:
        runs.commit()
    file = out / "result.json"
    result = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    return result | {"seconds": time.time() - began} | ({"failed": failed} if failed else {})


@app.local_entrypoint()
def main(
    questions: str = OJT,
    conversations: int = 3,
    seconds: float = 60.0,
    minutes: int = 40,
    pack: str = "",
    ways: str = "",
    run: str = "",
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes, CORES[1], GIB[1]):.2f} at list price")
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    args = {"folder": questions, "conversations": conversations, "seconds": seconds, "persona": persona}
    args |= {"pack": str(Path(volume.RUNS_MOUNT, pack))} if pack else {}
    args |= {"ways": ways.split(",")} if ways else {}
    job = colocate_job.with_options(timeout=60 * minutes + 300)
    result = job.spawn(run_id, time.time() + 60 * minutes, args).get()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"${usd(result['seconds'], CORES[0], GIB[0]):.2f}")
