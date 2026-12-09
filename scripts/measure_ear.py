"""What a Mimi ear of stage 1a hears and keeps, per checkpoint, and two checkpoints compared clip by clip (task
M7-B2; docs/reports/M7-B2-ear-comparison.md).

    modal run --detach scripts/measure_ear.py::measure --models M7-B2/<run id>/model-004000.pt,M4-03/<run id>/model.pt
    modal run scripts/measure_ear.py::table --models start=M4-03/<run id>/model.pt,b=M7-B2/<run id>/model-004000.pt \
        --pairs start:b

`measure` loads the thinker once and writes, beside each model file, what its ear writes for the clips of the stored
sets and its answers to the fact probe: `measure.json`, for a file `model-<step>.pt` `measure-<step>.json`, with
`ids` (the clips of each set), `rows` (reference and written text of each clip, in that order) and `answers`. The
codes of the clips are those kept by `train_thinker.py::hear --sets`; kept of a set as it was before, they end it.
`table` reads these files on a CPU: the CER of each set and the facts of each model, and for each pair the second
less the first with the 95% interval of a paired bootstrap over the clips (`saplex.eval.paired.cer_shift`).
"""

import json
import time
from pathlib import Path

import modal
import train_thinker as T

from saplex.cloud import japanese, volume
from saplex.eval import paired, scoring, tasks
from saplex.text.cer import cer

SETS = "cer-common-voice-dev,cer-jchat-dev"
PROBE = "M3-03/20261206T150254Z"  # the records of the fact probe; its split `dev` has 28 of the 30 facts

image = T.image.add_local_python_source("train_thinker").add_local_file(
    T.ROOT / "configs" / "eval" / "facts.json", "/configs/eval/facts.json"
)
app = modal.App("saplex-measure-ear", image=image, tags={"task": T.TASK})


@app.function(gpu="H200", **T.HOST)
def measure_job(deadline: float, models: list, sets: list, persona: str) -> dict:
    from saplex.model.thinker import load_trainable
    from saplex.train import thinker_train

    model, tok, _ = T.loaded(False)
    tokens = japanese.vocabulary()
    head, tail = T.turn_parts(tok, persona)
    records = T.single_turns([PROBE], "dev")
    asked = [T.question(one, head, tail, answer=False) for one in records]
    clips = {name: T.ear([T.set_codes(name)], "test", tok) for name in sets}
    ids = {name: clip_ids(T.eval_sets.read(T.set_folder(name)), clips[name][0]) for name in sets}

    def write(prompts, size):
        written = []
        for at in range(0, len(prompts), size):
            volume.check_deadline(deadline)
            written += thinker_train.write(
                model, prompts[at : at + size], japanese.NEW_TOKENS, japanese.END, japanese.PAD
            )
        return [japanese.text(tokens, row) for row in written]

    found = {}
    for file in models:
        began = time.time()
        load_trainable(model, Path(volume.RUNS_MOUNT, file))
        rows = {
            name: list(
                zip(texts, write([example(at, written=False) for at in range(len(texts))], T.BATCH), strict=True)
            )
            for name, (texts, example) in clips.items()
        }
        answers = [{"id": one["meta"].id, "text": text} for one, text in zip(records, write(asked, 8), strict=True)]
        T.result_file(file, "measure.json").write_text(
            json.dumps({"model": file, "ids": ids, "rows": rows, "answers": answers}, ensure_ascii=False),
            encoding="utf-8",
        )
        T.runs.commit()
        found[file] = time.time() - began
    return found


def clip_ids(index, texts) -> list:
    """The ids of the clips of the set index `index`, in the order of the rows of `measure_job` (that of
    `set_codes_job`): with them the rows of two models pair clip by clip. `texts` are those kept with the codes of
    the set. ValueError unless they are the texts of these clips: codes kept of a set that was written again since
    are of other clips or references (`train_thinker.py::hear --sets` makes them again)."""
    clips = [clip for item in index["items"] for clip in item["clips"]]
    if texts != [clip["text"] for clip in clips]:
        raise ValueError(f"the codes kept of the set {index['name']} are not of its clips and texts as they are now")
    return [Path(clip["file"]).stem for clip in clips]


def compared(measured, pairs, probe) -> dict:
    """The table of `measured`, the contents of the files of `measure_job` by label: for each, the CER of every set
    and the facts of `probe` in its answers (`scoring.facts`); for each pair of labels of `pairs`, the second less
    the first: the CER of every set with its interval (`paired.cer_shift`) and the facts. ValueError for a pair
    whose rows are not of the same clips in the same order."""
    facts = {label: scoring.facts(one["answers"], probe, tasks.FACT) for label, one in measured.items()}
    alone = {
        label: {name: cer(rows)["cer"] for name, rows in one["rows"].items()}
        | {"facts": [facts[label]["right"], facts[label]["items"]]}
        for label, one in measured.items()
    }
    shifts = {}
    for first, second in pairs:
        if measured[first]["ids"] != measured[second]["ids"]:
            raise ValueError(f"{first} and {second} are not measured on the same clips")
        shifts[f"{first}:{second}"] = {
            name: paired.cer_shift(rows, measured[second]["rows"][name])
            for name, rows in measured[first]["rows"].items()
        } | {"facts": facts[second]["right"] - facts[first]["right"]}
    return {"models": alone, "pairs": shifts}


@app.function(**T.HOST | {"cpu": 2, "memory": 1024 * 4})
def table_job(models: dict, pairs: list) -> dict:
    measured = {
        label: json.loads(T.result_file(file, "measure.json").read_text(encoding="utf-8"))
        for label, file in models.items()
    }
    return compared(measured, pairs, json.loads(Path("/configs/eval/facts.json").read_text(encoding="utf-8")))


@app.local_entrypoint()
def measure(models: str, sets: str = SETS, minutes: int = 60):
    print(f"on H200: at most ${60 * minutes * T.usd('H200'):.2f} at list price")
    job = measure_job.with_options(timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    print(job.spawn(time.time() + 60 * minutes, models.split(","), sets.split(","), T.persona()).get())


@app.local_entrypoint()
def table(models: str, pairs: str):
    named = dict(one.split("=") for one in models.split(","))
    print(json.dumps(table_job.remote(named, [pair.split(":") for pair in pairs.split(",")]), ensure_ascii=False))
