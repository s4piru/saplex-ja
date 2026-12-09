"""Profile the step of the paper engine and compare variants of it, on one H200 (task M7-A5).

    SAPLEX_TASK=M7-A5 modal run --detach scripts/profile_step.py --variants '[{"name": "theirs", "mimi": false,
        "ours": [], "collect": true, "modes": ["unpaced", "sleep", "host", "sync", "count"]}, {"name": "ours"}]'

One container opens the engine as it is served (`configs/serve/profile_ja_live.yaml`) once and holds, for every
variant of `--variants` (a list in JSON, `saplex.cloud.profile_step`), `--conversations` conversations of
`--seconds` seconds: the audio files of `--questions`, a folder on a volume, are the user's turns, at fixed times,
and the seed of a conversation is fixed. It writes `result.json`, `outputs.json` and `steps.json` below
`<task>/<run id>/` on the volume of the runs and prints the result: for every variant and mode the time of the
steps and of their parts, and where the outputs differ from those of the first variant. `--swap` adds what a swap
of the thinker's trained parts costs between two conversations. The job ends at its deadline, `--minutes` after
the command.
"""

import json
import time
from pathlib import Path

import modal
from run_paper import CORES, GIB, TASK, host, image, machine, runs, usd

from saplex.cloud import paper, volume

OJT = "/runs/M6-06/inputs/ojt"  # 40 questions in the voice of Open JTalk (task M6-06)

app = modal.App("saplex-profile-step", image=image.add_local_python_source("run_paper"), tags={"task": TASK})


@app.function(**host, **machine)
def profile_job(run_id: str, deadline: float, args: dict) -> dict:
    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True)
    try:
        paper.call("profile", args | {"out": str(out)}, deadline)  # `saplex.cloud.profile_step.main`
    finally:
        runs.commit()  # with what the variants before a failure left
    return json.loads((out / "result.json").read_text(encoding="utf-8")) | {"seconds": time.time() - began}


@app.local_entrypoint()
def main(
    variants: str,
    questions: str = OJT,
    conversations: int = 6,
    seconds: float = 60.0,
    swap: bool = False,
    minutes: int = 40,
):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes, CORES[1], GIB[1]):.2f} at list price")
    args = {"variants": json.loads(variants), "folder": questions, "conversations": conversations}
    job = profile_job.with_options(timeout=60 * minutes + 300)
    result = job.spawn(run_id, time.time() + 60 * minutes, args | {"seconds": seconds, "swap": swap}).get()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"${usd(result['seconds'], CORES[0], GIB[0]):.2f}")
