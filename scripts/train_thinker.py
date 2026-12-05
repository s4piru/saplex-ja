"""Train a stage of the thinker (docs/spec/04-thinker-training.md, "Trainer").

    modal run --detach scripts/train_thinker.py::train --stage 2 --data <task>/<run id>/train --overfit 32 --steps 300
    modal run --detach scripts/train_thinker.py::train --stage 2 --data <...> --start <task>/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 2 --data <...> --run <run id>   go on from a checkpoint

`train` reads the records with one turn of the agent from the shards of a folder on the volume of the runs (as
`scripts/train_talker.py::prepare` writes them) and trains with the settings of `configs/stages/<stage>.toml`; this
script has the examples of stage 2. It writes below `M2-06/<run id>/` (SAPLEX_TASK names another task) the
`checkpoint.pt` and `log.jsonl` of the loop, `result.json` and, when the last step is reached, `model.pt`: the
trained parts in the authors' format. `--start` names the run whose `model.pt` the stage starts from. It ends at
its deadline, `--minutes` after the command started, with a checkpoint; the same command with `--run` goes on.

With `--overfit N` only the first N examples are used, and `result.json` has the pause accuracy on them: the first
run of a stage, before its pilot (`--steps`) and its production run.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import tomllib

from saplex.cloud import japanese, volume
from saplex.datagen.shards import read_shard
from saplex.stream import Spec

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M2-06")
SPEC = Spec.from_first_id()
CORES, GIB = 8, 96  # the 59 GiB of the thinker's weights pass through the memory of the host

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0")
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})  # no job asks the hub for anything
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-train-thinker", image=image, tags={"task": TASK})


def turn_parts(tok, persona) -> tuple[list[int], list[int]]:
    """The tokens before and behind the user's audio in the single stream of stage 2: the system turn with the
    persona and the start of the user's turn, then its end and the start of the assistant's."""
    head = f"<|im_start|>system\n{persona}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    return tok(head).input_ids, tok("<|audio_end|><|im_end|>\n<|im_start|>assistant\n").input_ids


def run(out, model, records, head, tail, settings, overfit, seed, deadline, commit) -> dict:
    """Train `model` in stage 2 on the single turns among `records`, the first `overfit` of them if that is not
    0, in the folder `out`; `commit` is called at every checkpoint. Returns the step that was reached, the number
    of examples and, with `overfit`, the pause accuracy on them."""
    from saplex.train import thinker_data, thinker_train

    turns = [one for one in records if list(one["fed"]).count(SPEC.se) == 1]
    turns = turns[:overfit] if overfit else turns

    def example(index):
        return thinker_data.single_turn(turns[index], head, tail, SPEC, japanese.END)

    manifest = hashlib.sha256("\n".join(f"{one['meta'].id} {one['meta'].frames}" for one in turns).encode()).hexdigest()
    reached = thinker_train.run(
        out,
        model,
        "2",
        settings,
        len(turns),
        example,
        japanese.PAD,
        seed,
        manifest,
        deadline,
        hook=lambda step: commit(),
    )
    result = {"reached": reached, "examples": len(turns)}
    if overfit:
        size = settings["batch"]
        batches = (
            thinker_data.batch([example(i) for i in range(k, min(k + size, len(turns)))], japanese.PAD)
            for k in range(0, len(turns), size)
        )
        result["pause_accuracy"] = thinker_train.pause_accuracy(model, batches, SPEC)
    return result


@app.function(
    gpu="H200",
    cpu=CORES,
    memory=1024 * GIB,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def train_job(
    run_id: str,
    deadline: float,
    stage: str,
    settings: dict,
    data: str,
    start: str,
    persona: str,
    overfit: int,
    seed: int,
) -> dict:
    import torch

    from saplex.model.thinker import Thinker, load_trainable, save_trainable

    if stage != "2":
        raise ValueError(f"this script has no examples for stage {stage}")
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    japanese.verify("/root/locks/models.json", weights=True)
    lm, tok, _ = japanese.load(False)
    model = Thinker(lm, range(SPEC.pad, SPEC.se + 1))
    if start:
        load_trainable(model, Path(volume.RUNS_MOUNT, start, "model.pt"))
    records = [
        one for shard in sorted(Path(volume.RUNS_MOUNT, data, "shards").glob("*.tar")) for one in read_shard(shard)
    ]
    loaded = time.time()
    result = run(out, model, records, *turn_parts(tok, persona), settings, overfit, seed, deadline, runs.commit)
    if result["reached"] == settings["steps"]:
        save_trainable(model, out / "model.pt")
    result |= {"run": run_id, "stage": stage, "steps": settings["steps"], "start": start}
    result |= {"seconds": {"load": loaded - began, "train": time.time() - loaded}}
    result |= {"gpu": torch.cuda.get_device_name(), "allocated": torch.cuda.max_memory_allocated()}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


@app.local_entrypoint()
def train(
    stage: str,
    data: str,
    start: str = "",
    overfit: int = 0,
    steps: int = 0,
    seed: int = 0,
    gpu: str = "H200",
    minutes: int = 60,
    run: str = "",
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    settings = tomllib.loads((ROOT / "configs" / "stages" / f"{stage}.toml").read_text(encoding="utf-8"))
    settings["steps"] = steps or settings["steps"]
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()
    usd = japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), CORES, GIB, gpu)
    print(f"run {run_id} on {gpu}: at most ${60 * minutes * usd:.2f} at list price")
    job = train_job.with_options(gpu=gpu, timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    result = job.spawn(run_id, time.time() + 60 * minutes, stage, settings, data, start, persona, overfit, seed).get()
    seconds = sum(result["seconds"].values())
    print(f"{result['reached']} of {settings['steps']} steps in {seconds:.0f} s, ${seconds * usd:.2f}")
    if overfit:
        print(f"pause accuracy on the {result['examples']} examples: {result['pause_accuracy']:.3f}")
