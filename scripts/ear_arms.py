"""The comparison of four ears of amendment 1 of plan v2 (task M7-B2; docs/reports/M7-B2-ear-comparison.md): runs
of stage 1a of `train_thinker.py` that differ in one thing, back to back on one H200 from one start.

    modal run --detach scripts/ear_arms.py::probe --data <as train> --start M4-03/<run id> --shares ... --longest 375
    modal run --detach scripts/ear_arms.py::train --arms A,B,C,D --steps 600 --every 150 --data ... --start ...
    modal run --detach scripts/ear_arms.py::train --arms C=<run id>,D=<run id> --steps 1200 ...      make them longer
    modal run --detach scripts/ear_arms.py::measure --models M7-B2/<run id>/model-000300.pt,...
    modal run scripts/ear_arms.py::table --models A300=M7-B2/<run id>/model-000300.pt,... --pairs A300:B300,...

Arm A is the trainer as it is (the transcript loss), B adds the frame distillation at the weight DISTILL, C the
LAYERS new layers of the ear, D both. `probe` measures how the vectors of the thinker's own ear lie in time (a
window moved by 80 ms and by 2 s, 10 ms muted at the start of a frame) and what both losses and their gradients
are at step 0. `train` writes each arm as a run of `train_thinker.py::train` and returns a hash of the examples of its
first three updates. `measure` loads the thinker once and writes, beside each model file, what its ear writes for
the clips of the stored sets and its answers to the fact probe (`measure-<step>.json`); `table` reads these files
on a CPU: the CER of each set, the facts, the loss of the run, and for each pair the difference of the second less
the first with the 95% interval of a paired bootstrap over the clips (`saplex.eval.paired.cer_shift`).
"""

import hashlib
import json
import time
from pathlib import Path

import modal
import train_thinker as T

from saplex.cloud import japanese, volume
from saplex.eval import paired, scoring, tasks
from saplex.text.cer import cer

DISTILL, LAYERS = 1.0, 4
ARMS = {"A": {}, "B": {"distill": DISTILL}, "C": {"layers": LAYERS}, "D": {"distill": DISTILL, "layers": LAYERS}}
SETS = "cer-common-voice-dev,cer-jchat-dev"
PROBE = "M3-03/20261206T150254Z"  # the records of the fact probe; its split `dev` has 28 of the 30 facts
FIRST = 3  # updates whose examples are hashed
MUTED = 6  # frames whose first 10 ms are muted, one at a time

image = T.image.add_local_python_source("train_thinker").add_local_file(
    T.ROOT / "configs" / "eval" / "facts.json", "/configs/eval/facts.json"
)
app = modal.App("saplex-ear-arms", image=image, tags={"task": T.TASK})


def noted(first):
    """`thinker_train.run` that appends to `first` a hash of the examples of the first FIRST updates of the run."""
    from saplex.train import thinker_train

    whole = thinker_train.run

    def run(out, model, stage, settings, count, example, pad, seed, *more):
        digest, size = hashlib.sha256(), settings["batch"] * settings["accumulate"]
        for step in range(FIRST):
            for index in thinker_train.picks(count, size, seed, step, settings.get("pools")):
                made = example(index)
                digest.update(b"".join(made[name].tobytes() for name in ("ids", "codes", "audio", "targets")))
        first.append(digest.hexdigest())
        return whole(out, model, stage, settings, count, example, pad, seed, *more)

    return run


@app.function(gpu="H200", **T.HOST)
def arms_job(asked: list, deadline: float, where: str, start: str, persona: str, seed: int) -> list:
    from saplex.model.thinker import load_trainable
    from saplex.train import thinker_train

    T.window_groups(where)  # a part that is missing or held out stops the job before the thinker is loaded
    model, tok, extractor = T.loaded(False, start)
    first, found = [], []
    thinker_train.run = noted(first)
    for run_id, settings in asked:
        began = time.time()
        load_trainable(model, Path(volume.RUNS_MOUNT, start, "model.pt"))  # every arm from the same start
        result = T.trained(
            model, tok, extractor, began, run_id, deadline, "1a", settings, where, start, persona, 0, seed, ""
        )
        found.append(result | {"first": first[-1], "rates": settings["rates"]})
        print(json.dumps(found[-1]))
    return found


def cosines(base, moved, places, shifts) -> dict:
    """The mean cosine of the vector `base[k]` and the vector `moved[k + d]`, over the places k of `places`, for
    each d of `shifts`."""
    import torch

    at = torch.as_tensor(places, device=base.device)
    return {d: torch.cosine_similarity(base[at], moved[at + d], dim=-1).mean().item() for d in shifts}


@app.function(gpu="H200", **T.HOST)
def probe_job(where: str, start: str, persona: str, settings: dict, seed: int) -> dict:
    import numpy as np
    import torch

    from saplex.cloud import jchat
    from saplex.model import thinker
    from saplex.train import thinker_data, thinker_loss, thinker_train

    T.window_groups(where)
    model, tok, extractor = T.loaded(False, start)
    tower, found = model.lm.audio_tower.config, {}
    found["encoder"] = {
        name: getattr(tower, name) for name in ("n_window", "n_window_infer", "encoder_layers", "d_model", "output_dim")
    }
    found["extractor"] = {name: getattr(extractor, name) for name in ("sampling_rate", "hop_length", "n_fft")}
    lines, example, _ = T.staged("1a", [], T.window_groups(where), tok, persona, settings, extractor=extractor)
    chosen = [example(i) for i in thinker_train.picks(len(lines), 16, seed, 0, settings["pools"])]
    found["windows"] = {"all": len(lines), "pools": settings["pools"]}
    found["with audio in the first update"] = sum(one["wave"] is not None for one in chosen)

    def own(wave):
        with T.cast(model), torch.no_grad():
            return japanese.own_ear(model.lm, extractor, [wave])[2][0].float()

    wave = max((one["wave"] for one in chosen if one["wave"] is not None), key=len)
    base, seconds = own(wave), len(wave) // 16000
    found["frames"] = len(wave) // jchat.FRAME
    found["vectors"] = {n: [len(own(wave[: n * jchat.FRAME])), japanese.audio_tokens(8 * n)] for n in (1, 12, 13, 25)}
    found["vectors"][found["frames"]] = [len(base), int(thinker_loss.own_places(found["frames"])[-1])]
    # A window moved by one frame: away from the edges, the vectors that do not leave their second move one place.
    late = own(np.concatenate([np.zeros(jchat.FRAME, np.float32), wave])[: len(wave)])
    inside = [13 * second + place for second in range(2, seconds - 2) for place in range(12)]
    found["moved 80 ms"] = cosines(base, late, inside, (0, 1, 2))
    # A window moved by 2 s, 25 frames: the vectors move 26 places.
    late = own(np.concatenate([np.zeros(25 * jchat.FRAME, np.float32), wave])[: len(wave)])
    found["moved 2 s"] = cosines(base, late, range(26, 13 * (seconds - 4)), (25, 26, 27))
    # The first 10 ms of a frame muted (frames of a level above three quarters of the others, never the loudest,
    # which sets the floor of the whole mel spectrum): the frame, the vector it is paired with, the vector that
    # moves most, and the centre of what moves in the five vectors about that one.
    paired_with = thinker_loss.own_places(found["frames"])
    level = np.square(wave[: found["frames"] * jchat.FRAME].reshape(-1, jchat.FRAME)).mean(-1)
    order = [int(frame) for frame in np.argsort(level) if 26 <= frame < found["frames"] - 26]
    found["muted"] = []
    for frame in order[3 * len(order) // 4 :][:MUTED]:
        heard = wave.copy()
        heard[frame * jchat.FRAME : frame * jchat.FRAME + 160] = 0
        moved = (own(heard) - base).pow(2).sum(-1)
        top = int(moved.argmax())
        near = torch.arange(top - 2, top + 3, device=moved.device)
        centre = ((near * moved[near]).sum() / moved[near].sum()).item()
        found["muted"].append([frame, int(paired_with[frame]), top, round(centre, 2)])
    # Step 0: both losses of each micro-batch of the first update, their gradients, and the vectors compared.
    seen, whole = [], thinker_loss.frames
    thinker_loss.frames = lambda student, teacher: seen.append((student, teacher)) or whole(student, teacher)
    named = thinker.set_stage(model, "1a")
    dense = [parameter for name, parameter in named.items() if not thinker.is_lora(name)]
    torch.manual_seed(seed * 1_000_003)
    found["step 0"] = []
    for at in range(0, 16, 4):
        loss, targets, frame = T.heard_frames(model, thinker_data.batch(chosen[at : at + 4], japanese.PAD), extractor)
        row = {"nll": loss.item() / targets, "frame": frame.item()}
        for name, value in (("nll", loss / targets), ("frame", frame)):
            if value.requires_grad:
                grads = torch.autograd.grad(value, dense, retain_graph=True, allow_unused=True)
                row[f"gradient of {name}"] = (
                    torch.cat([one.flatten() for one in grads if one is not None]).norm().item()
                )
        found["step 0"].append(row)
    student, teacher = (torch.cat(part).detach().float() for part in zip(*seen, strict=True))
    with torch.no_grad():
        codes = torch.as_tensor(chosen[0]["codes"][chosen[0]["audio"]], device=student.device)
        summed = model.user_codebook_emb(codes + model.offsets).sum(-2)
    mean = teacher.mean(0)
    found["vectors at step 0"] = {
        "frames": len(teacher),
        "teacher norm": teacher.norm(dim=-1).mean().item(),
        "student norm": student.norm(dim=-1).mean().item(),
        "norm of the teacher's mean": mean.norm().item(),
        "cosine": torch.cosine_similarity(student, teacher, dim=-1).mean().item(),
        "cosine about the mean": torch.cosine_similarity(student - mean, teacher - mean, dim=-1).mean().item(),
        "summed rms": summed.pow(2).mean().sqrt().item(),
        "distance over the teacher's norm": ((student - teacher).pow(2).sum() / teacher.pow(2).sum()).item(),
        "distance over the teacher's variance": (
            (student - teacher).pow(2).sum() / (teacher - mean).pow(2).sum()
        ).item(),
    }
    return found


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
    ids = {name: clip_ids(T.eval_sets.read(T.set_folder(name))) for name in sets}

    def write(prompts, size):
        ids = []
        for at in range(0, len(prompts), size):
            volume.check_deadline(deadline)
            ids += thinker_train.write(model, prompts[at : at + size], japanese.NEW_TOKENS, japanese.END, japanese.PAD)
        return [japanese.text(tokens, row) for row in ids]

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


def clip_ids(index) -> list:
    """The ids of the clips of the set index `index`, in the order of the rows of `measure_job` (that of
    `set_codes_job`): with them the rows of two models pair clip by clip."""
    return [Path(clip["file"]).stem for item in index["items"] for clip in item["clips"]]


def compared(measured, pairs, probe) -> dict:
    """The table of the comparison. `measured` are the contents of `measure-<step>.json` by label: for each, the
    CER of every set and the facts of `probe` in its answers (`scoring.facts`); for each pair of labels of
    `pairs`, the second less the first: the CER of every set with its interval (`paired.cer_shift`) and the facts."""
    facts = {label: scoring.facts(one["answers"], probe, tasks.FACT) for label, one in measured.items()}
    alone = {
        label: {name: cer(rows)["cer"] for name, rows in one["rows"].items()}
        | {"facts": [facts[label]["right"], facts[label]["items"]]}
        for label, one in measured.items()
    }
    shifts = {
        f"{first}:{second}": {
            name: paired.cer_shift(measured[first]["rows"][name], measured[second]["rows"][name])
            for name in measured[first]["rows"]
        }
        | {"facts": facts[second]["right"] - facts[first]["right"]}
        for first, second in pairs
    }
    return {"models": alone, "pairs": shifts}


@app.function(**T.HOST | {"cpu": 2, "memory": 1024 * 4})
def table_job(models: dict, pairs: list) -> dict:
    measured, logs = {}, {}
    for label, file in models.items():
        measured[label] = json.loads(T.result_file(file, "measure.json").read_text(encoding="utf-8"))
        folder = Path(volume.RUNS_MOUNT, file).parent
        logs[label] = {
            name: [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]
            for name in ("log.jsonl", "frames.jsonl", "layers.jsonl")
            if (folder / name).exists()
        }
    probe = json.loads(Path("/configs/eval/facts.json").read_text(encoding="utf-8"))
    return compared(measured, pairs, probe) | {"logs": logs}


def settings(arm, steps, longest, shares, every) -> dict:
    """The settings of the arm `arm` (see ARMS): those of `train_thinker.py::train` for stage 1a."""
    return T.chosen("1a", steps, longest=longest, shares=shares, every=every, **ARMS[arm])


@app.local_entrypoint()
def probe(data: str, start: str, shares: str, longest: int = 375, seed: int = 0):
    asked = settings("B", 0, longest, shares, 0)
    print(json.dumps(probe_job.with_options(timeout=1800).spawn(data, start, T.persona(), asked, seed).get(), indent=1))


@app.local_entrypoint()
def train(
    arms: str,
    data: str,
    start: str,
    shares: str,
    steps: int,
    every: int,
    longest: int = 375,
    seed: int = 0,
    minutes: int = 60,
):
    stamp = time.time()
    asked = []
    for number, (arm, _, run_id) in enumerate(one.partition("=") for one in arms.split(",")):
        run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(stamp + number))
        asked.append((run_id, settings(arm, steps, longest, shares, every)))
        print(f"arm {arm}: run {run_id}")
    print(f"on H200: at most ${60 * minutes * T.usd('H200'):.2f} at list price")
    job = arms_job.with_options(timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    for result in job.spawn(asked, time.time() + 60 * minutes, data, start, T.persona(), seed).get():
        seconds = sum(result["seconds"].values())
        print(f"{result['run']}: {result['reached']} of {result['steps']} steps in {seconds:.0f} s, ", end="")
        print(f"log {result['log']}, {result['allocated'] / 2**30:.1f} GiB, first examples {result['first'][:12]}")


@app.local_entrypoint()
def measure(models: str, sets: str = SETS, minutes: int = 60):
    print(f"on H200: at most ${60 * minutes * T.usd('H200'):.2f} at list price")
    job = measure_job.with_options(timeout=60 * minutes + 300)
    print(job.spawn(time.time() + 60 * minutes, models.split(","), sets.split(","), T.persona()).get())


@app.local_entrypoint()
def table(models: str, pairs: str):
    named = dict(one.split("=") for one in models.split(","))
    print(json.dumps(table_job.remote(named, [pair.split(":") for pair in pairs.split(",")]), ensure_ascii=False))
