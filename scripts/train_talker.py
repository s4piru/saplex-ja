"""Train a talker candidate (docs/spec/05-talker.md, "Training loop"): the warm-up, then the main phase.

    modal run --detach scripts/train_talker.py::train --data <task>/<run id>             candidate D, 500 + 1000 steps
    modal run --detach scripts/train_talker.py::train --data <...> --run <run id>        go on from its checkpoint

`<data>` is a folder on the volume of the runs with `shards/*.tar` (`saplex.datagen.shards`) and `prefixes.json`,
the voice prompt of every agent voice with the silence after it (`saplex.train.talker_data`). The job writes below
`M1-14/<run id>/` (SAPLEX_TASK names another task): `warmup/` and `main/` with `checkpoint.pt` and `log.jsonl`, and
`samples/<phase>-<step>.wav`, what the talker says freely for the first record at every checkpoint. It ends at its
deadline, `--minutes` after the command started, with a checkpoint; the same command with `--run` goes on.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import modal

from saplex.cloud import japanese, volume
from saplex.datagen import encode
from saplex.datagen.shards import read_shard
from saplex.stream import Spec
from saplex.text.mask import split
from saplex.train import talker_data

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M1-14")
MOSHI = "llm-jp/llm-jp-moshi-v1"
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
SPEC = Spec.from_first_id()
RATES = {"warmup": 2e-4, "main": 1e-4, "lora": 2e-5}  # the starting values of spec 05
SAMPLE = 250  # frames of the first record that a sample says: 20 s
CORES, GIB = 8, 64

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "moshi==0.2.13")  # pyproject.toml declares them as the extra `moshi`
    # No job of this app asks the hub for anything. A container imports this file again and reads its task here.
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
    .add_local_python_source("saplex", "replay")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-train-talker", image=image, tags={"task": TASK})


def pairs(qwen, pieces) -> list[tuple[int, int]]:
    """`(Qwen id, LLM-jp-Moshi id)` of every token with the same surface form in both vocabularies (spec 05, "Text
    input"). `qwen` maps the ids of the thinker's ordinary tokens to their bytes; `pieces` lists the pieces of the
    SentencePiece model by id, a blank written as `▁`, and None for a piece that is no text."""
    by_text = {}
    for token, data in sorted(qwen.items()):
        text, rest = split(data)
        if text and not rest:
            by_text.setdefault(text, token)
    found = ((piece and piece.replace("▁", " "), number) for number, piece in enumerate(pieces))
    return [(by_text[text], number) for text, number in found if text in by_text]


def optimizer(lm, phase):
    """The parameters that the phase `phase` trains, by name, and AdamW over exactly these: the LoRA matrices of
    the main phase at RATES["lora"], everything else at the rate of the phase. No other parameter keeps a gradient."""
    import torch

    from saplex.model.talker import trainable_parameters

    names = set(trainable_parameters(lm, phase))
    for name, parameter in lm.named_parameters():
        parameter.requires_grad_(name in names)
    named = {name: parameter for name, parameter in lm.named_parameters() if name in names}
    groups = [
        {
            "params": [p for name, p in named.items() if (".lora_" in name) == lora],
            "lr": RATES["lora" if lora else phase],
        }
        for lora in (False, True)
    ]
    return named, torch.optim.AdamW([group for group in groups if group["params"]])


def run(out, lm, records, prefixes, steps, size, seed, deadline, sample) -> dict:
    """Train `lm` on `records` in the folder `out`: the phases of `steps` (`{"warmup": 500, "main": 1000}`) in
    their order, each in its own folder and from its checkpoint if it has one. `sample(phase, step)` is called at
    every checkpoint. Returns the step that every phase reached; a phase that the deadline cut is the last."""
    from saplex.train import loop
    from saplex.train.talker_loss import loss

    lines = sorted(f"{one['meta'].id} {one['meta'].frames} {one['meta'].agent_voice}" for one in records)
    manifest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    reached = {}
    for phase, count in steps.items():
        named, adam = optimizer(lm, phase)
        reached[phase] = loop.train(
            Path(out, phase),
            named,
            adam,
            count,
            lambda step: talker_data.batch(records, prefixes, size, seed, step, SPEC),
            lambda batch: loss(lm, batch),
            seed,
            manifest,
            deadline,
            hook=lambda step, phase=phase: sample(phase, step),
        )
        if reached[phase] < count:
            break
    return reached


# `timeout` counts the seconds of one attempt; the entry point replaces it and the GPU. A job that the provider
# starts again goes on from its checkpoint: nothing is claimed.
@app.function(
    gpu="H200",
    cpu=CORES,
    memory=1024 * GIB,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def train_job(run_id: str, deadline: float, data: str, candidate: str, steps: dict, size: int, seed: int) -> dict:
    import numpy as np
    import replay
    import sentencepiece
    import torch
    from moshi.models import loaders

    from saplex.model.talker import speak, talker

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    files = {"moshi": volume.snapshot(MOSHI) / "model.safetensors", "qwen": volume.snapshot(QWEN[0]) / QWEN[1]}
    files |= {
        "pieces": volume.snapshot(MOSHI) / "tokenizer_spm_32k_3.model",
        "mimi": volume.snapshot(encode.REPO) / encode.FILE,
    }
    pinned = {str(path.relative_to(volume.MOUNT)) for path in files.values()}
    volume.verify("/root/locks/models.json", {"of the talker": pinned.__contains__})
    spm = sentencepiece.SentencePieceProcessor(model_file=str(files["pieces"]))
    text = [None if spm.is_control(k) or spm.is_unknown(k) else spm.id_to_piece(k) for k in range(spm.get_piece_size())]
    cfg = {"moshi": files["moshi"], "qwen": files["qwen"], "lm": {}, "control": range(SPEC.pad, SPEC.se + 1)}
    lm = talker(candidate, cfg | {"device": "cuda"}, pairs(japanese.vocabulary(), text))
    records = [
        one for shard in sorted(Path(volume.RUNS_MOUNT, data, "shards").glob("*.tar")) for one in read_shard(shard)
    ]
    stored = json.loads(Path(volume.RUNS_MOUNT, data, "prefixes.json").read_text(encoding="utf-8"))
    prefixes = {voice: {"fed": one["fed"], "codes": np.array(one["codes"])} for voice, one in stored.items()}
    mimi = loaders.get_mimi(files["mimi"], "cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    def sample(phase, step):  # the first record from its start, behind the prefix of its voice
        first = talker_data.example(records[0], prefixes[records[0]["meta"].agent_voice], 0, SPEC)
        given = talker_data.PROMPT + talker_data.SPACER
        fed, forced = (torch.as_tensor(first[name][..., : given + SAMPLE], device="cuda") for name in ("fed", "codes"))
        lm.eval()
        said = speak(lm, fed, forced[:, :given])
        lm.train()
        with torch.no_grad():
            pcm = mimi.decode(said[None])[0, 0].float().cpu().numpy()
        replay.write_wav(out / "samples" / f"{phase}-{step:06d}.wav", pcm)
        runs.commit()

    reached = run(out, lm, records, prefixes, steps, size, seed, deadline, sample)
    result = {"run": run_id, "reached": reached, "records": len(records), "seconds": time.time() - began}
    (out / "result.json").write_text(json.dumps(result | {"gpu": torch.cuda.get_device_name()}), encoding="utf-8")
    runs.commit()
    return result


@app.local_entrypoint()
def train(
    data: str,
    candidate: str = "D",
    warm: int = 500,
    steps: int = 1000,
    batch: int = 4,
    seed: int = 0,
    gpu: str = "H200",
    minutes: int = 60,
    run: str = "",
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    usd = japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), CORES, GIB, gpu)
    print(f"run {run_id} on {gpu}: at most ${60 * minutes * usd:.2f} at list price")
    job = train_job.with_options(gpu=gpu, timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    phases = {"warmup": warm, "main": steps}
    result = job.spawn(run_id, time.time() + 60 * minutes, data, candidate, phases, batch, seed).get()
    print(f"{result['reached']} of {phases} steps in {result['seconds']:.0f} s, ${result['seconds'] * usd:.2f}")
