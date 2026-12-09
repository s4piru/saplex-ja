"""Train and measure the streaming ear, a student of the thinker's own audio encoder (task M7-B5;
docs/spec/04-thinker-training.md, "Streaming ear").

    SAPLEX_TASK=M7-B5 modal run --detach scripts/streaming_ear.py::train --parts podcast-00000+podcast-00001
    SAPLEX_TASK=M7-B5 modal run --detach scripts/streaming_ear.py::train --parts ... --run <run id>     go on
    SAPLEX_TASK=M7-B5 modal run --detach scripts/streaming_ear.py::measure --model M7-B5/<run id>/model.pt
    SAPLEX_TASK=M7-B5 modal run scripts/streaming_ear.py::table --run <run id> --arm M7-B2/<run id>/measure-012000.json
    SAPLEX_TASK=M7-B8 modal run --detach scripts/streaming_ear.py::train --parts ... --read reazonspeech --share 0.75 \
        --start M7-B5/20261209T122543Z/model.pt --steps 10000                                  from a student

`train` teaches the student for `--steps` updates of 4 windows on `--hours` hours of the J-CHAT training parts
`--parts` (a held-out part or show ends the job) and, with `--read <corpus>`, of the read speech below
`read_windows.ROOT/<corpus>` (a held-out clip ends the job) as the share `--share` of the hours (fewer hours if a
source has too few for its share), on one L40S, from a new student or from the trained file `--start` (on the
volume of the runs): the teacher is the offline encoder on the same audio. It writes below `<task>/<run id>/` on
the volume of the runs `checkpoint.pt` and `log.jsonl` every `--every` updates, `dev.jsonl` (the distance on
training windows and on windows of the held-out parts of `dev`, and the peak of the GPU's memory),
`model-<step>.pt` every `--keep` updates and `model.pt` at the end. The job ends at its deadline, `--minutes` after
the command, with a checkpoint; the same command with `--run` goes on from the last checkpoint, and so does a start
that the provider repeats. The longest windows are the first batch.

`measure` loads the frozen thinker once on one H200 and hears, through each ear in the thinker's place (`offline`:
its own encoder, `before`: the student with the teacher's weights, `after`: the trained student of `--model`; a
student on the mel frames of a stream, `saplex.model.ear.causal`), the
stored sets `--sets` with the runners of the native mode (kind `cer` or `facts`, the first `--count` items of
each), and answers the fact probe (the records `--probe` of the split `dev`, as `train_thinker.py::answer` asks
them of the thinker's own ear). Every ear and set is kept as `<task>/<run id>/<ear>/<set>.json` when it is done;
the same command with `--run` leaves out what is there.

`table` (a CPU) pairs the kept rows of the measure run `--run` clip by clip: on each set of `--sets` every student
less the offline encoder and, with the measure file `--arm` of an arm of the Mimi ear (`measure_ear.py`), less the
arm, as `saplex.eval.paired.cer_shift` (a file of other clips or in another order ends it).

`shift` (a CPU) scores kept transcripts again, against the texts that the sets have now: the rows of any run
`--rows <task>/<run id>/<row>` less those of `--against` (such a folder, or the measure file of an arm).
"""

import json
import os
import time
from pathlib import Path

import modal
import train_thinker as base

from saplex.cloud import ear, japanese, jchat, read_windows, volume
from saplex.eval import scoring, tasks

TASK = os.environ.get("SAPLEX_TASK", "M7-B5")
SETS = "cer-common-voice-dev,cer-jchat-dev,facts-common-voice-dev"
PAIRED = "cer-common-voice-dev,cer-jchat-dev"  # of SETS, those of the kind `cer`: what `table` pairs
PROBE = "M3-03/20261206T150254Z"  # the records of the fact probe in the voices of `dev` (configs/eval/facts.json)
GPU, CORES, GIB = "L40S", 8, 32  # of `train`: the cheapest GPU that holds teacher and student with a wide margin
SIZE = 8  # conversations and questions in one batch of `measure`, as `native_facts.py` and `answer` have

image = base.image.add_local_python_source("train_thinker").add_local_file(
    base.ROOT / "configs" / "eval" / "facts.json", "/root/facts.json"
)
app = modal.App("saplex-streaming-ear", image=image, tags={"task": TASK})


@app.function(gpu=GPU, **base.HOST | {"cpu": CORES, "memory": 1024 * GIB, "retries": 2})
def train_job(run_id, deadline, parts, read, share, hours, steps, every, keep, start) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(read_windows.ROOT, read)
    found = ear.windows([(1 - share, ear.conversation(parts))] + [(share, ear.read(root))] * bool(read), hours, 0)
    begun = start and str(Path(volume.RUNS_MOUNT, start))
    result = ear.train(out, base.runs.commit, deadline, found, steps, 0, every, keep, begun)
    seconds = sum(last - first for file, first, last in found if Path(file).is_relative_to(root)) / jchat.RATE
    return result | {"start": start, "read hours": seconds / 3600}


@app.function(gpu="H200", **base.HOST)
def measure_job(run_id: str, deadline: float, model: str, sets: list, probe: str, persona: str, count: int) -> dict:
    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run_id)
    japanese.verify("/root/locks/models.json", weights=False)
    thinker, tok, extractor = japanese.load(False)  # the frozen thinker: no LoRA is in it
    tokens, records = japanese.vocabulary(), base.single_turns([probe], "dev")
    result = {"run": run_id, "model": model, "same": ear.same(thinker), "ears": {}}
    head, tail = base.turn_parts(tok, persona)
    asked = [base.question(record, head, tail, answer=False) for record in records]
    names = [record["meta"].id for record in records]
    facts = json.loads(Path("/root/facts.json").read_text(encoding="utf-8"))

    def kept(file, make):
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(make(), ensure_ascii=False, indent=1), encoding="utf-8")
            base.runs.commit()
        return json.loads(file.read_text(encoding="utf-8"))

    def answers(prepare, mel):
        texts = []
        for at in range(0, len(asked), SIZE):
            volume.check_deadline(deadline)
            part = asked[at : at + SIZE]
            counts, audio = japanese.features(thinker, mel, [prepare(one["wave"]) for one in part])
            written = japanese.generate(thinker, tok, base.own_prompts(part, counts), audio)
            texts += [japanese.text(tokens, ids) for ids in written]
        traces = [{"id": name, "text": text} for name, text in zip(names, texts, strict=True)]
        return scoring.facts(traces, facts, tasks.FACT) | {"rows": traces}

    for name, tower in ear.ears(thinker, model and str(Path(volume.RUNS_MOUNT, model))).items():
        with ear.through(thinker, tower, extractor) as (prepare, mel):
            found = {}
            for one in sets:
                folder = str(base.set_folder(one))
                found[one] = kept(
                    out / name / f"{one}.json",
                    lambda folder=folder, prepare=prepare, mel=mel: ear.alone(
                        thinker, tok, mel, tokens, folder, persona, SIZE, count, prepare, deadline
                    ),
                )
            found["probe"] = kept(out / name / "probe.json", lambda prepare=prepare, mel=mel: answers(prepare, mel))
        result["ears"][name] = {
            one: {key: value for key, value in numbers.items() if key != "rows"} for one, numbers in found.items()
        }
    result["seconds"] = time.time() - began
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    base.runs.commit()
    return result


@app.function(**base.HOST | {"cpu": 2, "memory": 1024 * 4})
def table_job(run_id: str, sets: list, arm: str) -> dict:
    from saplex.eval import native

    indexes = {one: native.read(str(base.set_folder(one)), 0) for one in sets}
    measured = json.loads(Path(volume.RUNS_MOUNT, arm).read_text(encoding="utf-8")) if arm else None
    return ear.table(Path(volume.RUNS_MOUNT, TASK, run_id), indexes, measured)


@app.function(**base.HOST | {"cpu": 2, "memory": 1024 * 4})
def shift_job(rows: str, against: str, sets: list) -> dict:
    from saplex.eval import native

    indexes = {one: native.read(str(base.set_folder(one)), 0) for one in sets}
    return ear.shift(volume.RUNS_MOUNT, indexes, rows, against)


@app.local_entrypoint()
def train(
    parts: str,
    read: str = "",
    share: float = 0.0,
    start: str = "",
    hours: float = 400.0,
    steps: int = 30000,
    minutes: int = 240,
    run: str = "",
    every: int = 500,
    keep: int = 5000,
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on {GPU}: at most ${60 * minutes * base.usd(GPU, CORES, GIB):.2f} at list price")
    job = train_job.with_options(timeout=60 * minutes + 600)
    deadline = time.time() + 60 * minutes
    result = job.spawn(run_id, deadline, parts.split("+"), read, share, hours, steps, every, keep, start).get()
    print(f"{result}, ${result['seconds'] * base.usd(GPU, CORES, GIB):.2f}")


@app.local_entrypoint()
def measure(model: str = "", sets: str = SETS, probe: str = PROBE, count: int = 0, minutes: int = 45, run: str = ""):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on H200: at most ${60 * minutes * base.usd('H200'):.2f} at list price")
    job = measure_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, model, sets.split(","), probe, base.persona(), count).get()
    print(json.dumps(result, ensure_ascii=False))
    print(f"${result['seconds'] * base.usd('H200'):.2f}")


@app.local_entrypoint()
def table(run: str, sets: str = PAIRED, arm: str = ""):
    print(json.dumps(table_job.remote(run, sets.split(","), arm), ensure_ascii=False))


@app.local_entrypoint()
def shift(rows: str, against: str, sets: str = PAIRED):
    print(json.dumps(shift_job.remote(rows, against, sets.split(","))))
