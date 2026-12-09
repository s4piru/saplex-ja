"""Train and measure a talker candidate (docs/spec/05-talker.md, "Training loop" and "Evaluation").

    modal run --detach scripts/train_talker.py::prepare --sets <task>/<run id>,<task>/<run id>,...
    modal run --detach scripts/train_talker.py::train --data <task>/<run id>/train       candidate D, 500 + 6000 steps
    modal run --detach scripts/train_talker.py::train --data <...> --run <run id>        go on from its checkpoint
    modal run --detach scripts/train_talker.py::evaluate --run <run id> --data <task>/<run id>/dev

`prepare` writes below `M1-14/<run id>/` (SAPLEX_TASK names another task) the folders `train` and `dev`: the
records of these splits in the runs of `--sets`, without their audio, one shard for each run, and `prefixes.json`,
the voice prompt of every agent voice of the registry with the silence after it (`saplex.train.talker_data`), and
beside them `talker_canon_ja.json`, the table of the canonicalizer from the tokens of the folder `train`
(`saplex.text.canon`).

`train` reads such a folder and writes below `M1-14/<run id>/`: `warmup/` and `main/` with `checkpoint.pt` and
`log.jsonl`, and `samples/<phase>-<step>.wav`, what the talker says freely for the first record at every checkpoint.
It ends at its deadline, `--minutes` after the command started, with a checkpoint; the same command with `--run`
goes on. The model is trained in float32 with the forward pass in bf16. `--start <task>/<run id>` starts from the
trained parts of another run, `--jitter 0.3` moves the groups of that share of the examples by one or two frames,
and `--lead 4` trains a talker whose sound is 4 frames behind its token (`talker_data.example`).

`evaluate` lets the trained candidate of a run say `--count` records of each set of a folder, and writes
`evaluation.json` beside the checkpoints: for every turn the kana CER of what Qwen3-ASR hears, the frames from the
first token to the first sound, the same two for the audio of the record (its codes, decoded), and the step time
and the memory of the candidate alone (`saplex.model.talker_bench.frame_times`, D with its LoRA merged). It reads
the fed stream through the table of the canonicalizer beside the folder, if there is one. Every job
keeps `result.json` or `evaluation.json` on the volume, so a command that lost its terminal lost nothing.
"""

import collections
import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, format_diag, japanese, onsets, tts_bakeoff, volume
from saplex.datagen import encode, readings, rights, voices
from saplex.datagen.schema import Utterance
from saplex.datagen.shards import read_shard, write_shard
from saplex.datagen.streams import LEAD, Rejection, build_stream
from saplex.model.talker_keys import PHASES
from saplex.stream import Spec
from saplex.text import canon
from saplex.text.mask import split
from saplex.train import talker_data, talker_eval

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M1-14")
MOSHI = "llm-jp/llm-jp-moshi-v1"
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
SPEC = Spec.from_first_id()
RATES = {"warmup": 2e-4, "main": 1e-4, "lora": 2e-5}  # the starting values of spec 05
SAMPLE = 250  # frames of the first record that a sample says: 20 s
CANON = "talker_canon_ja.json"  # the table of the canonicalizer beside the folders of `prepare`
CORES, GIB = 8, 64

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)


def packages(*names):
    """An image with the packages `names`. No job of this app asks the hub for anything; a container imports this
    file again and reads its task from the image."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(*names)
        .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
        .add_local_python_source("saplex", "replay")
        .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
    )


# The extras `moshi`, `align` (the recognizer and the aligner) and `text` (the dictionary) of pyproject.toml.
image = packages("torch==2.8.0", "moshi==0.2.13", "qwen-asr==0.0.6", "fugashi>=1.3", "unidic-lite>=1.0.8")
app = modal.App("saplex-train-talker", image=image, tags={"task": TASK})
# `timeout` counts the seconds of one attempt; the entry points replace it and the GPU. No job claims its run: one
# that the provider starts again goes on from its checkpoint or writes its files again.
HOST = {
    "gpu": "H200",
    "cpu": CORES,
    "memory": 1024 * GIB,
    "retries": 0,
    "timeout": 600,
    "volumes": {volume.MOUNT: models, volume.RUNS_MOUNT: runs},
}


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


def run(out, lm, records, prefixes, steps, size, seed, deadline, sample, shaken=0.0, extra=0) -> dict:
    """Train `lm` on `records` in the folder `out`: the phases of `steps` (`{"warmup": 500, "main": 1000}`) in
    their order, each in its own folder and from its checkpoint if it has one. `sample(phase, step)` is called at
    every checkpoint. On a GPU the forward pass is in bf16, whatever the type of the weights. `shaken` and `extra`
    are those of `talker_data.batch`: the share of examples with moved groups, and the frames of a longer lead.
    Returns the step that every phase reached; a phase that the deadline cut is the last."""
    import torch

    from saplex.train import loop
    from saplex.train.talker_loss import loss

    def cast(batch):
        with torch.autocast(lm.device.type, torch.bfloat16, enabled=lm.device.type == "cuda"):
            value = loss(lm, batch)
        value.backward()
        return value.item()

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
            lambda step: talker_data.batch(records, prefixes, size, seed, step, SPEC, shaken, extra),
            cast,
            seed,
            manifest,
            deadline,
            hook=lambda step, phase=phase: sample(phase, step),
        )
        if reached[phase] < count:
            break
    return reached


def built(candidate):
    """Talker candidate `candidate` on the GPU, from the files of the model volume, which are checked against the
    lock file, and the file of the codec."""
    import sentencepiece

    from saplex.model.talker import talker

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
    return talker(candidate, cfg | {"device": "cuda"}, pairs(japanese.vocabulary(), text)), files["mimi"]


def stored(data):
    """The records of the folder `data` on the volume of the runs, and the prefixes of its voices."""
    import numpy as np

    folder = Path(volume.RUNS_MOUNT, data)
    records = [one for shard in sorted((folder / "shards").glob("*.tar")) for one in read_shard(shard)]
    kept = json.loads((folder / "prefixes.json").read_text(encoding="utf-8"))
    return records, {voice: {"fed": one["fed"], "codes": np.array(one["codes"])} for voice, one in kept.items()}


def decoder(path):
    """Mimi from the file `path` on the GPU, as a function: the codes [8, T] of one channel to its samples."""
    import torch
    from moshi.models import loaders

    mimi = loaders.get_mimi(str(path), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)

    def decode(codes):
        with torch.no_grad():
            return mimi.decode(codes[None])[0, 0].float().cpu().numpy()

    return decode


def talker_records(sets, forbidden) -> list[list[dict]]:
    """The records, without their audio, of the shards of each run of `sets`; ValueError, before anything else is
    done, if one has a rights row of `forbidden` (the recording of a real person's voice: `saplex.datagen.rights`)
    or a set lies on the private data volume, where the records of recorded voices are (`saplex.cloud.user_side`)."""
    if private := [source for source in sets if Path(volume.RUNS_MOUNT, source).is_relative_to(commonvoice.MOUNT)]:
        raise ValueError(f"{', '.join(private)}: records of recorded voices must not train the talker")
    found = [
        [
            one | {"audio": None}
            for shard in sorted(Path(volume.RUNS_MOUNT, source, "shards").glob("*.tar"))
            for one in read_shard(shard)
        ]
        for source in sets
    ]
    rights.check_talker([one for records in found for one in records], forbidden)
    return found


@app.function(**HOST | {"gpu": None, "cpu": 4, "memory": 1024 * 16})
def prepare_job(run_id: str, deadline: float, sets: list, agents: list, forbidden: list) -> dict:
    import numpy as np
    import replay

    from saplex.align.mapping import token_onsets

    began = time.time()
    found = talker_records(sets, forbidden)
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    format_diag.verify("/root/locks/models.json")
    tts_bakeoff.verify("/root/locks/models.json", (encode.REPO,))
    aligner, tok, _ = format_diag.load()
    clips = [
        {"file": one["clip"], "display": one["text"], "reading": readings.reading(one["text"], {})} for one in agents
    ]
    for clip in clips:
        clip["ids"] = tok(clip["display"], add_special_tokens=False)["input_ids"]
    heard = onsets.second(volume.RUNS_MOUNT, deadline, aligner, tok, clips, 16, replay.read_wav)

    def stream():
        return encode.streaming(volume.snapshot(encode.REPO) / encode.FILE, "cpu")

    with stream() as step:
        tone = encode.encode(step, *encode.tone())
    prefixes = {}
    for who, clip, row in zip(agents, clips, heard, strict=True):
        when = token_onsets(clip["display"], clip["reading"], [tuple(span) for span in row["spans"]], row["kana"], True)
        said = Utterance("agent", clip["display"], clip["reading"], clip["ids"], "statement", who["id"])
        made = build_stream(said, when, SPEC, {})
        if isinstance(made, Rejection):
            raise RuntimeError(f"the reference clip of {who['id']} gives no stream: {made.reason}")
        fed, pcm = talker_data.prompt(made[1], made[3]["clip"], replay.read_wav(out.parents[1] / clip["file"]), SPEC)
        with stream() as step:
            prefixes[who["id"]] = {"fed": fed, "codes": encode.encode(step, np.zeros_like(pcm), pcm)[1].tolist()}
    counts, read = {}, collections.Counter()
    for part in ("train", "dev"):
        (out / part / "shards").mkdir(parents=True, exist_ok=True)
        (out / part / "prefixes.json").write_text(json.dumps(prefixes), encoding="utf-8")
    for number, (source, records) in enumerate(zip(sets, found, strict=True)):
        volume.check_deadline(deadline)
        for part in ("train", "dev"):
            kept = [one for one in records if one["meta"].split == part]
            counts[f"{source} {part}"] = [len(kept), sum(one["meta"].frames for one in kept)]
            if kept:
                write_shard(kept, out / part / "shards" / f"{number:06d}.tar", tone)
            for one in kept if part == "train" else ():
                read.update(one["fed"].tolist())
    table = canon.build(japanese.vocabulary(), read, SPEC.pad)
    (out / CANON).write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {"run": run_id, "prefixes": prefixes, "records": counts, "seconds": time.time() - began}
    result |= {"read": len(read), "mapped": len(table["c1"])}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


def checkpoints(folder) -> list[Path]:
    """The checkpoints of the run in `folder`, in the order of its phases: the main phase trained what the warm-up
    did, so its values are loaded last. Raises if the run has none."""
    found = [file for phase in PHASES if (file := Path(folder, phase, "checkpoint.pt")).exists()]
    if not found:
        raise RuntimeError(f"{folder} has no checkpoint of a phase")
    return found


@app.function(**HOST)
def train_job(
    run_id: str,
    deadline: float,
    data: str,
    candidate: str,
    steps: dict,
    size: int,
    seed: int,
    start: str,
    shaken: float,
    lead: int,
) -> dict:
    import replay
    import torch

    from saplex.model.talker import speak

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    lm, codec = built(candidate)
    lm.float()  # the checkpoint is in bf16, in which a weight does not take an update of a ten-thousandth of it
    for phase in checkpoints(Path(volume.RUNS_MOUNT, start)) if start else ():
        saved = torch.load(phase, weights_only=True, map_location="cpu")["named"]
        if lm.load_state_dict(saved, strict=False).unexpected_keys:
            raise RuntimeError(f"{phase} has parameters that candidate {candidate} lacks")
    records, prefixes = stored(data)
    decode = decoder(codec)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    def sample(phase, step):  # the first record from its start, behind the prefix of its voice
        first = talker_data.example(records[0], prefixes[records[0]["meta"].agent_voice], 0, SPEC)
        given = talker_data.PROMPT + talker_data.SPACER
        fed, forced = (torch.as_tensor(first[name][..., : given + SAMPLE], device="cuda") for name in ("fed", "codes"))
        lm.eval()
        said = speak(lm, fed, forced[:, :given])
        lm.train()
        replay.write_wav(out / "samples" / f"{phase}-{step:06d}.wav", decode(said))
        runs.commit()

    loaded = time.time()
    reached = run(out, lm, records, prefixes, steps, size, seed, deadline, sample, shaken, lead - LEAD)
    seconds = {"load": loaded - began, "train": time.time() - loaded}
    result = {"run": run_id, "candidate": candidate, "reached": reached, "records": len(records), "seconds": seconds}
    result |= {"start": start, "jitter": shaken, "lead": lead}
    result |= {"gpu": torch.cuda.get_device_name(), "allocated": torch.cuda.max_memory_allocated()}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


@app.function(**HOST)
def evaluate_job(run_id: str, deadline: float, data: str, count: int, frames: int) -> dict:
    import numpy as np
    import replay
    import torch
    from moshi.modules.lora import replace_lora_with_linear
    from qwen_asr import Qwen3ASRModel

    from saplex.model import talker_bench
    from saplex.model.talker import speak

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    trained = json.loads((out / "result.json").read_text(encoding="utf-8"))
    lm, codec = built(trained["candidate"])
    for phase in (phase for phase, steps in trained["reached"].items() if steps):  # a phase of no step has none
        # Read on the CPU: a checkpoint left on the GPU would count as memory of the candidate.
        saved = torch.load(out / phase / "checkpoint.pt", weights_only=True, map_location="cpu")["named"]
        if lm.load_state_dict(saved, strict=False).unexpected_keys:
            raise RuntimeError(f"the checkpoint of {phase} has parameters that candidate {trained['candidate']} lacks")
    lm.eval()
    if trained["candidate"] == "D":  # as it is served
        with torch.no_grad():
            replace_lora_with_linear(lm.transformer)
    torch.cuda.reset_peak_memory_stats()
    steps = sorted(talker_bench.frame_times(lm, frames, SPEC.pad)[0])
    speed = {"p50": steps[len(steps) // 2], "p99": steps[int(0.99 * len(steps))]}
    speed |= {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}

    records, prefixes = stored(data)
    decode, tokens, given = decoder(codec), japanese.vocabulary(), talker_data.PROMPT + talker_data.SPACER
    table, mapped = Path(volume.RUNS_MOUNT, data).parent / CANON, 0
    hook = None  # talker v0 has no table: it reads the fed stream as it is
    if table.exists():
        hook = torch.tensor(canon.rows(json.loads(table.read_text(encoding="utf-8")), japanese.ROWS), device="cuda")
    tts_bakeoff.verify("/root/locks/models.json", (tts_bakeoff.ASR,))
    where = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
    asr = Qwen3ASRModel.from_pretrained(str(volume.snapshot(tts_bakeoff.ASR)), max_new_tokens=128, **where)
    (out / "listen").mkdir(exist_ok=True)
    rows, clips = [], []
    for key in talker_eval.SETS:
        group = [one for one in records if one["meta"].id.startswith(key + "-")]
        for number, record in enumerate(japanese.spread(group, count)):
            volume.check_deadline(deadline)
            first = talker_data.example(record, prefixes[record["meta"].agent_voice], 0, SPEC)
            fed, codes = (torch.as_tensor(first[name], device="cuda") for name in ("fed", "codes"))
            audio = {
                "said": decode(speak(lm, fed, codes[:, :given], hook)[:, given:]),
                "real": decode(codes[:, given:]),
            }
            mapped += 0 if hook is None else int((hook[fed] != fed).sum())
            if number < 4:
                replay.write_wav(out / "listen" / f"{record['meta'].id}.wav", audio["said"])
            turns = talker_eval.turns(first["fed"][given:].tolist(), SPEC, tokens)
            for turn in turns[: -1 if record["meta"].frames > talker_data.CROP else None]:  # not a turn that is cut
                rows.append({"record": record["meta"].id, **turn})
                for name, pcm in audio.items():
                    part = pcm[turn["start"] * talker_data.SAMPLES : turn["end"] * talker_data.SAMPLES]
                    part = np.pad(part, (0, max(0, encode.RATE - len(part))))  # the recognizer takes no short clip
                    clips.append((len(rows) - 1, name, pcm, part))
    for start in range(0, len(clips), 16):
        volume.check_deadline(deadline)
        batch = clips[start : start + 16]
        heard = asr.transcribe(audio=[(part, encode.RATE) for *_, part in batch], language="Japanese")
        for (row, name, pcm, _), one in zip(batch, heard, strict=True):
            rows[row][name] = {"heard": one.text} | talker_eval.numbers(rows[row], pcm, one.text)
    result = {
        "run": run_id,
        "trained": trained,
        "speed": speed,
        "mapped": mapped,
        "rows": rows,
        **{
            name: talker_eval.summary([{"record": row["record"]} | row[name] for row in rows])
            for name in ("said", "real")
        },
        "seconds": time.time() - began,
        "gpu": torch.cuda.get_device_name(),
    }
    (out / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result | {"rows": len(rows)}


def usd(gpu) -> float:
    """The list price of a second of a job of this app on the GPU `gpu`."""
    return japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), CORES, GIB, gpu)


@app.local_entrypoint()
def prepare(sets: str, minutes: int = 30):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    agents = [dataclasses.asdict(one) for one in voices.load(ROOT / "configs" / "voices.jsonl").values()]
    agents = [one for one in agents if one["id"].startswith("a")]
    job = prepare_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, sets.split(","), agents, rights.no_talker()).get()
    print(f"run {run_id}: {result['records']} in {result['seconds']:.0f} s")


@app.local_entrypoint()
def train(
    data: str,
    candidate: str = "D",
    warm: int = 500,
    steps: int = 6000,
    batch: int = 4,
    seed: int = 0,
    gpu: str = "H200",
    minutes: int = 60,
    run: str = "",
    start: str = "",
    jitter: float = 0.0,
    lead: int = LEAD,
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on {gpu}: at most ${60 * minutes * usd(gpu):.2f} at list price")
    job = train_job.with_options(gpu=gpu, timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    phases = {"warmup": warm, "main": steps}
    late = time.time() + 60 * minutes
    result = job.spawn(run_id, late, data, candidate, phases, batch, seed, start, jitter, lead).get()
    seconds = sum(result["seconds"].values())
    print(f"{result['reached']} of {phases} steps in {seconds:.0f} s, ${seconds * usd(gpu):.2f}")


@app.local_entrypoint()
def evaluate(run: str, data: str, count: int = 24, frames: int = 500, gpu: str = "H200", minutes: int = 30):
    print(f"run {run} on {gpu}: at most ${60 * minutes * usd(gpu):.2f} at list price")
    job = evaluate_job.with_options(gpu=gpu, timeout=60 * minutes + 300)
    result = job.spawn(run, time.time() + 60 * minutes, data, count, frames).get()
    print(json.dumps({key: result[key] for key in ("speed", "said", "real", "seconds")}, ensure_ascii=False))
