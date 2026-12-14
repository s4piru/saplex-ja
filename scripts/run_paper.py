"""Run our thinker and talker through the authors' runtime on one H200 (task M2-07): `saplex.cloud.paper` as jobs.

    modal run scripts/run_paper.py::pack --thinker M2-06/<run id> --talker M1-14/<run id> --voices M1-14/<run id>/train
    modal run --detach scripts/run_paper.py::main --data M1-10/<run id>,M1-10/<run id> --count 3
    modal run --detach scripts/run_paper.py::hear --run <run id>
    modal run --detach scripts/run_paper.py::evaluate --data M1-10/<run id>,M1-10/<run id>

`pack` writes the files of a profile to the volume of the runs, below `<task>/<run id>/`, and prints their paths
and MD5: they go into `configs/serve/profile_ja.yaml`, which the image of `main` holds. `main` lets the engine
`paper_ja` answer `--count` spoken questions of the split `dev` of the single turns, each a conversation of
`--seconds` seconds at real-time pace (`scripts/replay.py --pace`), and writes the questions, the answers and
`result.json` below `<task>/<run id>/`: the time of the steps, the parts of a step, the memory, the text. `hear`
adds `heard.json`: what Qwen3-ASR hears in every answer, and the kana of that against the kana of the thinker's text.
`evaluate` runs the engine offline over the items of JA-FDB-mini that the single turns of `dev` give, at most
`--count` as they are and `--paused` with a thinking pause, and writes `traces.json` and `result.json`, the scores
on E1 and E3 (`saplex.eval.run`). With `--barged` it runs that many items of E4 instead, where the user speaks
into the answer; `--plain <task>/<run id>` names the run over the items as they are. `--backs` runs that many items
of E5, a backchannel of the user's bank spoken into the answer (with `--plain` too), and `--monologues` that many
items of E2, the monologues of the records of stage 4b in `--data`. `--chains` runs that many conversations of E11
with the engine as it is served (`configs/serve/profile_ja_live.yaml`): `--turns` questions of one voice of `dev`,
the next one 1.5 s after the agent's audio stops; the traces have a log of every frame. `--how` is a list in JSON
that runs them once for each of its entries in the same container, for comparisons: `{"gap": 6}` asks 6 s after
the question, `{"lead": 10}` waits 10 s before the first one, `{"gain": -12}` makes the user 12 dB quieter,
`{"data": "/voices/common-voice-27.0-ja/clips"}` asks the audio files of a folder on a volume in the place of the
questions of `dev`, `{"floor": false}` leaves the room tone out, `{"mask": false}` the content mask,
`{"se_bias": 2}` changes the decoding (`saplex.serve.engines.paper_ja.PaperJaEngine.tune`).
`--plan <file>` runs the plan of a JSON file in one container on the engine as it is served (`saplex.eval.plan`):
a list of runs, each a stored set, `{"set": "<name or folder>", "how": {"nudge": 0}, "count": 5}`, or a mode over
the records of `dev` in `--data` or in its own `data`, `{"mode": "E3", "how": {}, "count": 40}`. `result.json` has
the scores and the outcome of every item of each run, and the `pack` and `head` it ran on; `--gate 4` lets the plan
read a sealed set, with `--pack` named, and the job commits the lines of the sets it reads (`saplex.eval.plan.record`)
before the plan runs. A run is attempted once (`attempt`). `--pack <task>/<run id>` runs the plan on the thinker of
another pack. `--head <task>/<run id>` runs it on the engine with its head and
the head LoRA of that run, at real-time pace (`saplex.eval.headed`; a plan of stored sets needs no `--data`): `how`
then also takes `"head"` (false: the pack as it is, the mouth cannot delegate; a plan that sets it ends without
`--head`), `"delegate": <bias>` and `"net":
true` (the safety net), and a run of a set of facts takes `"native": "/runs/M7-A7/<run id>/result.json"`, the rows
of native mode that it is scored against. `configs/eval/head_pilot.json` is the plan of the pilot of the head LoRA.
The task is M2-07 unless SAPLEX_TASK names another. Every job ends at its deadline, `--minutes` after the command.
"""

import contextlib
import json
import os
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, paper, upstream, volume

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M2-07")
GPU, CORES, GIB = "H200", (8, 24), (128, 192)  # the host of the authors' demo (scripts/run_upstream.py)
BANK = "/configs/backchannels.json"  # the user's backchannels of E5
CANON = "/data/talker_canon_ja.json"  # the table of the talker's canonicalizer
REVISION = "import json; print(json.load(open('/locks/code.json'))['third_party/awaken']['revision'])"

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
voices = modal.Volume.from_name(commonvoice.NAME).with_mount_options(read_only=True)  # recorded speech, for E11
# The image of scripts/run_upstream.py, layer for layer, with what our engine reads. `scripts/replay.py` looks for
# the profile two folders above itself, which is the root of the image.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("uv==0.13.12")
    .add_local_file(ROOT / "locks" / "code.json", "/locks/code.json", copy=True)
    .run_commands(
        "git clone https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni /opt/awaken",
        f'git -C /opt/awaken checkout --detach "$(python -c "{REVISION}")"',
        "cd /opt/awaken && env -u UV_INDEX_URL UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked",
    )
    .env({"SAPLEX_TASK": TASK})
    .add_local_python_source("saplex", "replay")
    .add_local_dir(ROOT / "configs" / "serve", "/configs/serve")
    .add_local_file(ROOT / "configs" / "persona_ja.txt", "/configs/persona_ja.txt")
    .add_local_file(ROOT / "configs" / "backchannels.json", BANK)
    .add_local_file(ROOT / "data" / "talker_canon_ja.json", CANON)
)
# The extras `align` (the recognizer) and `text` (the dictionary behind the kana) of pyproject.toml.
ears = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "qwen-asr==0.0.6", "fugashi>=1.3", "unidic-lite>=1.0.8")
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
    .add_local_python_source("saplex", "replay")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-run-paper", image=image, tags={"task": TASK})
host = {"retries": 0, "timeout": 600}
host["volumes"] = {volume.MOUNT: models, volume.RUNS_MOUNT: runs, "/voices": voices}  # /data is of the image
machine = {"gpu": GPU, "cpu": CORES, "memory": tuple(1024 * gib for gib in GIB), "max_containers": 1}


@app.function(**host, cpu=4, memory=1024 * 16)
def pack_job(run_id: str, deadline: float, thinker: str, talker: str, voices: str) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    files = paper.pack_models(
        out, thinker, talker, voices, "/configs/persona_ja.txt", "/configs/serve/talker_ja.yaml", CANON, deadline
    )
    runs.commit()
    return {str(out / name): md5 for name, md5 in files.items()}


@app.function(**host, **machine)
def answer_job(run_id: str, deadline: float, folders: list, count: int, seconds: float) -> dict:
    began = time.time()
    result = paper.measure(Path(volume.RUNS_MOUNT, TASK, run_id), folders, count, seconds, deadline)
    runs.commit()
    return result | {"seconds": time.time() - began}


@app.function(**host, **machine)
def evaluate_job(
    run_id: str,
    deadline: float,
    folders: list,
    count: int,
    paused: int,
    barged: int,
    plain: str,
    backs: int,
    mono: int,
    chains: list | None = None,
    plan: list | None = None,
    gate: int | None = None,
    head: str = "",
    pack: str = "",
) -> dict:
    began = time.time()
    out, plain = Path(volume.RUNS_MOUNT, TASK, run_id), str(Path(volume.RUNS_MOUNT, plain))
    volume.claim(out / "attempt", runs.commit)  # a restart by the provider would read the sealed sets again
    if gate:  # their lines in sets.USED, on the volume before the plan runs: a job beside this one keeps its own
        runs.reload()
        noted = paper.record(plan, gate, f"{TASK}/{run_id}", pack, head, deadline)
        runs.commit()
        print(f"noted {len(noted)} sealed sets: {' '.join(noted)}", flush=True)  # the next job may start
    found = (folders, count, paused, deadline, barged, plain, backs, BANK, mono, chains, plan, gate)
    try:
        result = paper.evaluate(out, *found, head, pack, "/configs/persona_ja.txt")
    finally:
        runs.commit()  # what the runs before a failure or the deadline wrote is kept
        with contextlib.suppress(FileNotFoundError, ValueError):  # none written, or cut while it was written
            written = json.loads((out / "result.json").read_text(encoding="utf-8"))
            (out / "result.json").write_text(json.dumps(written | {"pack": pack, "head": head}, ensure_ascii=False))
        runs.commit()  # and what it ran on
    return result | {"seconds": time.time() - began}


@app.function(**host, image=ears, gpu="L4", cpu=4, memory=1024 * 16)
def hear_job(run: str) -> dict:
    import numpy as np
    import replay
    import torch
    from qwen_asr import Qwen3ASRModel

    from saplex.cloud import tts_bakeoff

    out = Path(volume.RUNS_MOUNT, TASK, run)
    rows = json.loads((out / "result.json").read_text(encoding="utf-8"))["rows"]
    tts_bakeoff.verify("/root/locks/models.json", (tts_bakeoff.ASR,))
    where = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
    asr = Qwen3ASRModel.from_pretrained(str(volume.snapshot(tts_bakeoff.ASR)), max_new_tokens=256, **where)
    clips = []
    for number, row in enumerate(rows):  # the frames of the answer that sound; the recognizer takes no short clip
        first, last = row["reply"]["first_loud"] or 0, row["reply"]["last_loud"] or 0
        pcm = replay.read_wav(out / f"answer{number}.wav")[first * 1920 : (last + 1) * 1920]
        clips.append((np.pad(pcm, (0, max(0, replay.SAMPLE_RATE - pcm.size))), replay.SAMPLE_RATE))
    result = paper.compare(rows, [one.text for one in asr.transcribe(audio=clips, language="Japanese")])
    (out / "heard.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result


def usd(seconds, cores, gib) -> float:
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    return seconds * upstream.rate(prices, GPU, cores, gib)


@app.local_entrypoint()
def pack(thinker: str, talker: str, voices: str, minutes: int = 20):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    job = pack_job.with_options(timeout=60 * minutes)
    files = job.spawn(run_id, time.time() + 60 * minutes, thinker, talker, voices).get()
    print(f"run {run_id}")
    print(json.dumps(files, indent=1))


@app.local_entrypoint()
def main(data: str, count: int = 3, seconds: float = 48.0, minutes: int = 30):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes, CORES[1], GIB[1]):.2f} at list price")
    job = answer_job.with_options(timeout=60 * minutes + 300)
    result = job.spawn(run_id, time.time() + 60 * minutes, data.split(","), count, seconds).get()
    for row in result["rows"]:
        print(json.dumps({key: row[key] for key in ("record", "step_ms", "text")}, ensure_ascii=False))
    kept = {key: result[key] for key in ("open_seconds", "device_mib", "seconds")}
    print(f"{kept}, ${usd(result['seconds'], CORES[0], GIB[0]):.2f}")


@app.local_entrypoint()
def evaluate(
    data: str = "",
    count: int = 1000,
    paused: int = 0,
    barged: int = 0,
    plain: str = "",
    minutes: int = 120,
    backs: int = 0,
    monologues: int = 0,
    chains: int = 0,
    turns: int = 5,
    how: str = "[{}]",
    plan: str = "",
    gate: int = 0,
    head: str = "",
    pack: str = "",
):
    if (head or pack) and not plan:
        raise ValueError("--head and --pack are for a plan")
    if gate and not pack:
        raise ValueError("--gate needs --pack: the pack that a sealed set is read for is named")
    if (
        plan
        and not head
        and any("head" in entry.get("how", {}) for entry in json.loads(Path(plan).read_text(encoding="utf-8")))
    ):
        raise ValueError("a run of the plan sets the head: --head names it")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes, CORES[1], GIB[1]):.2f} at list price")
    job = evaluate_job.with_options(timeout=60 * minutes + 300)
    late = time.time() + 60 * minutes
    args = [run_id, late, data.split(","), count, paused, barged, plain, backs, monologues]
    chained = [chains, turns, json.loads(how)] if chains else None
    planned = [None, json.loads(Path(plan).read_text(encoding="utf-8")), gate or None] if plan else [chained]
    if plan:  # before a set is read: what the plan runs on
        hows = [entry.get("how", {}) for entry in planned[1]]
        print(json.dumps({"pack": pack, "head": head, "gate": gate or None, "how": hows}, ensure_ascii=False))
    more = [*planned, head, pack] if head or pack else planned
    result = job.spawn(*args, *more).get()
    for one in result.get("runs", []):
        del one["rows"]  # the outcome of every item is in `result.json`
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"${usd(result['seconds'], CORES[0], GIB[0]):.2f}")


@app.local_entrypoint()
def hear(run: str, minutes: int = 10):
    result = hear_job.with_options(timeout=60 * minutes).spawn(run).get()
    print(json.dumps(result, ensure_ascii=False, indent=1))
