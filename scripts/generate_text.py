"""Text generation (task M1-02): scripts of dialogues between Gemma 4 31B as the user and the frozen thinker.

    modal run scripts/generate_text.py::check                                   no GPU: the job with stand-ins
    modal run scripts/fetch_models.py::verify --minutes 30                      no GPU: the model volume, hashed
    modal run --detach scripts/generate_text.py::generate                       smoke run: 8 dialogues
    modal run --detach scripts/generate_text.py::generate --full --minutes 30   the dry run: 50 dialogues
    SAPLEX_TASK=M1-10 modal run --detach scripts/generate_text.py::generate --single 4400 --minutes 120
    SAPLEX_TASK=M1-11 modal run --detach scripts/generate_text.py::generate --count 870 --minutes 75
    SAPLEX_TASK=M4-01 modal run --detach scripts/generate_text.py::generate --source M2-04/<run id> --count 400
    SAPLEX_TASK=M4-02 modal run --detach scripts/generate_text.py::generate --monologues 1500 --minutes 60
    SAPLEX_TASK=M3-04 modal run --detach scripts/generate_text.py::judge --own M2-05/<run id> --traced M3-04/<run id>
    SAPLEX_TASK=M7-C8 modal run --detach scripts/generate_text.py::topics --minutes 15
    SAPLEX_TASK=M7-C8 modal run --detach scripts/generate_text.py::fits --folder <task>/<run id> --minutes 30

`check` runs the whole job with small random models in place of both and prints its tables. `generate` loads both
models on one H200. It hashes their small files only, so `verify` comes before it
(docs/decisions/0009-gpu-jobs-do-not-hash.md). It writes the section "Smoke run" or "Results" of
`docs/reports/M1-02-textgen.md`; the scripts stay on the volume of the runs, below `M1-02/<run id>/`. `--seed`
gives another draw. A job ends at its deadline, `--minutes` after the command started, and is attempted once per
run. Another task names itself in SAPLEX_TASK: its run is billed to it, lies below its own folder and leaves the
report alone; `--single` gives it that many scripts of one question and its answer, `--count` that many dialogues.
With `--source`, a text generation run, the first `--count` dialogues of that run become dialogues of stage 4a, in
which the user speaks over answers (`saplex.datagen.textgen.dialogues`); the outcomes are printed. `--monologues`
gives that many scripts of one monologue of the user and the reply to it (stage 4b).

`judge` is the judge of E7 (docs/spec/06-evaluation.md): Gemma says, blind to the path, whether an answer says what
the answer of the record says, for the texts in `traces.json` of the runs `--traced` (`saplex.eval.run`, path B)
and for the answers through the thinker's own ear in `answer.json` of the run `--own` (path A). Every run of
`--traced` gets `e7.json`.

`fits` has Gemma judge, for every reply of the finished scripts of the run `--folder` with a turn behind it, whether
what the script says behind it fits the dialogue as heard where a barge-in drawn in the audio of stage 4a cuts it
(`saplex.datagen.textgen.fitting`), and writes `fits.json` into that folder; `records` draws barge-ins only on the
replies that fit (`saplex.cloud.voice_bank.lines`).

`topics` has Gemma alone write candidates for `configs/data/topics.txt` (`saplex.datagen.textgen.topics`) into
`candidates.json` of its run, below the folder of its task; a review picks the topics from them.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

from saplex.cloud import japanese, volume
from saplex.datagen import prompts, textgen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
PRICES = ROOT / "locks" / "prices.json"
REPORT = ROOT / "docs" / "reports" / "M1-02-textgen.md"
PERSONA = ROOT / "configs" / "persona_ja.txt"
# One GPU holds both models: 59.1 GiB of the thinker and 58.3 GiB of Gemma, of 139.8 GiB. The weights of each pass
# through the memory of the host on their way there; the thinker alone peaked at 119.9 GiB (M0-12).
GPU, CORES, GIB = "H200", 8, 128
TASK = os.environ.get("SAPLEX_TASK", "M1-02")
SMOKE, FULL = 8, 50  # dialogues; 8 fill the first batch of a step, whose memory sizes the later batches
BATCH = 32  # questions that the judge of E7 reads at once

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # pyproject.toml declares these pins as the extras `thinker` and `textgen`.
    .uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "soundfile==0.14.0", "soxr==1.2.0")
    .uv_pip_install("fugashi==1.5.2", "unidic-lite==1.0.8")
    # No job of this app asks the hub for anything. A container imports this file again and reads its task here.
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
    # Both models leave 23 GiB for the batches: memory that is reserved in pieces must stay usable.
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("saplex")
    .add_local_file(LOCK, "/root/locks/models.json")
    .add_local_file(prompts.TOPICS_FILE, "/configs/data/topics.txt")  # read when the scripts are drawn
)
app = modal.App("saplex-generate-text", image=image, tags={"task": TASK})


# `timeout` counts the seconds of one attempt; `generate` replaces it with the minutes it is given.
@app.function(
    gpu=GPU,
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,  # the container ends with the job and bills no idle minute
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def generate_job(
    run_id: str,
    deadline: float,
    persona: str,
    code: str,
    count: int,
    seed: int,
    single: bool = False,
    source: str = "",
    monologue: bool = False,
) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    lock, source = "/root/locks/models.json", source and Path(volume.RUNS_MOUNT, source)
    return textgen.run(out, runs.commit, deadline, lock, persona, code, count, seed, False, single, source, monologue)


@app.function(
    gpu=GPU,
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def judge_job(deadline: float, own: str, traced: list) -> dict:
    from saplex.eval import run

    volume.check_deadline(deadline)
    model, tok = textgen.load_simulator(False)
    settings = textgen.STOP | {"max_new_tokens": 4, "do_sample": False}

    def ask(questions):
        replies = []
        for at in range(0, len(questions), BATCH):
            asked = [{"role": "user", "content": question} for question in questions[at : at + BATCH]]
            prompts = [textgen.simulator_ids(tok, [one]) for one in asked]
            rows = japanese.generate(model, tok, prompts, **settings)
            replies += [tok.decode(row, skip_special_tokens=True) for row in rows]
        return replies

    answers = json.loads(Path(volume.RUNS_MOUNT, own, "answer.json").read_text(encoding="utf-8"))["rows"]
    answers, scores = {row["id"]: row["own"] for row in answers}, {}
    for folder in traced:
        out = Path(volume.RUNS_MOUNT, folder)
        found = run.judged(json.loads((out / "traces.json").read_text(encoding="utf-8")), answers, ask)
        (out / "e7.json").write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
        scores[folder] = found["E7"]
    runs.commit()
    return scores


@app.function(
    gpu=GPU,
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def topics_job(run_id: str, deadline: float, seed: int) -> int:
    import torch

    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    model, tok = textgen.load_simulator(False)
    settings = textgen.SIMULATOR | {"max_new_tokens": 256}  # eight topics of up to 24 characters

    def write(rows):
        torch.manual_seed(seed)
        made, _ = japanese.batched(
            rows, lambda part: japanese.generate(model, tok, part, **settings), deadline, textgen.TURN_END, textgen.PAD
        )
        return made

    found = textgen.topics(write, tok)
    (out / "candidates.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    runs.commit()
    return len(found)


@app.function(
    gpu=GPU,
    cpu=(CORES, CORES),
    memory=(1024 * GIB, 1024 * GIB),
    retries=0,
    timeout=600,
    single_use_containers=True,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
)
def fits_job(deadline: float, folder: str) -> list[int]:
    volume.check_deadline(deadline)
    out = Path(volume.RUNS_MOUNT, folder)
    tokens = japanese.vocabulary()
    model, tok = textgen.load_simulator(False)

    def write(rows):
        made, _ = japanese.batched(
            rows,
            lambda part: japanese.generate(model, tok, part, **textgen.JUDGE),
            deadline,
            textgen.TURN_END,
            textgen.PAD,
        )
        return made

    found = textgen.fitting(textgen.variants(out)[0], tokens, tok, write)
    (out / "fits.json").write_text(json.dumps(found), encoding="utf-8")
    runs.commit()
    verdicts = [fit for one in found.values() for fit in one.values()]
    return [sum(verdicts), len(verdicts)]


# Writes to its own disk only and uses no GPU, so a second attempt costs its own seconds and no marker is needed.
@app.function(cpu=(4, 4), memory=(8192, 8192), retries=0, timeout=600, volumes={volume.MOUNT: models})
def check_job(deadline: float, persona: str, code: str) -> dict:
    volume.check_deadline(deadline)
    out = Path(tempfile.mkdtemp(), "check")
    out.mkdir()
    return textgen.run(out, lambda: None, deadline, "/root/locks/models.json", persona, code, SMOKE, 0, True)


def inputs() -> tuple[str, str]:
    """The persona of the thinker and the commit of this checkout."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True)
    return PERSONA.read_text(encoding="utf-8"), head.stdout.strip()


@app.local_entrypoint()
def check():
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), 4, 8)
    print(textgen.render(check_job.remote(time.time() + 600, *inputs()), usd))


@app.local_entrypoint()
def generate(
    minutes: int = 15,
    full: bool = False,
    seed: int = 0,
    single: int = 0,
    count: int = 0,
    source: str = "",
    monologues: int = 0,
):
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, GPU)
    report = REPORT.read_text(encoding="utf-8")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    job = generate_job.with_options(timeout=60 * minutes)
    count = single or monologues or count or (FULL if full else SMOKE)
    job_inputs = (*inputs(), count, seed, bool(single), source, bool(monologues))
    call = job.spawn(run_id, time.time() + 60 * minutes, *job_inputs)
    print(f"run {run_id}, function call {call.object_id}, at most ${60 * minutes * usd:.2f}")
    section = textgen.render(call.get(), usd, None if full or count > SMOKE else FULL)
    print(section)
    if TASK == "M1-02":
        REPORT.write_text(japanese.fill(report, "## Results" if full else "## Smoke run", section), encoding="utf-8")


@app.local_entrypoint()
def topics(minutes: int = 15, seed: int = 0):
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, GPU)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = topics_job.with_options(timeout=60 * minutes).spawn(run_id, time.time() + 60 * minutes, seed)
    print(f"run {run_id}, function call {call.object_id}, at most ${60 * minutes * usd:.2f}")
    print(f"{call.get()} candidates in {TASK}/{run_id}/candidates.json")


@app.local_entrypoint()
def fits(folder: str, minutes: int = 30):
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, GPU)
    call = fits_job.with_options(timeout=60 * minutes).spawn(time.time() + 60 * minutes, folder)
    print(f"function call {call.object_id}, at most ${60 * minutes * usd:.2f}")
    fit, judged = call.get()
    print(f"{fit} of {judged} replies fit the dialogue as heard: {folder}/fits.json")


@app.local_entrypoint()
def judge(own: str, traced: str, minutes: int = 20):
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), CORES, GIB, GPU)
    print(f"at most ${60 * minutes * usd:.2f}")
    job = judge_job.with_options(timeout=60 * minutes)
    print(json.dumps(job.spawn(time.time() + 60 * minutes, own, traced.split(",")).get(), indent=1))
