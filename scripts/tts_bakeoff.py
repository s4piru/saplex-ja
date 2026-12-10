"""TTS bake-off (task M1-03): Qwen3-TTS on the 200 sentences of `tests/fixtures/tts_sentences.tsv`, and the run
that makes the voices and the backchannel bank (task M1-04).

    modal run scripts/tts_bakeoff.py::bakeoff --gpu "" --sentences 1 --minutes 10    no GPU: 10 clips, to check images
    modal run --detach scripts/tts_bakeoff.py::bakeoff                               smoke run on an L4: 62 clips
    modal run --detach scripts/tts_bakeoff.py::bakeoff --sentences 100 --agents 4 --users 6 --minutes 150
                                                                                     the whole matrix: 3,110 clips
    modal run scripts/tts_bakeoff.py::measure --run <run id>                         the second job again
    modal run scripts/tts_bakeoff.py::tables --run <run id>                          no job: the tables again

    SAPLEX_TASK=M1-04 modal run --detach scripts/tts_bakeoff.py::bank --scripts <folder>
                                                                                     the voices, smoke run: 259 clips
    SAPLEX_TASK=M1-04 modal run --detach scripts/tts_bakeoff.py::bank --scripts <folder> --seeds <seed> --lines 50 \
        --users 230 --speakers 50 --variants 10 --minutes 120                       the voices: 1,281 clips

    SAPLEX_TASK=M1-05 modal run --detach scripts/tts_bakeoff.py::onsets --scripts <folder>
                                                                                     the onsets, smoke run: 17 clips
    SAPLEX_TASK=M1-05 modal run --detach scripts/tts_bakeoff.py::onsets --scripts <folder> --lines 200 --minutes 40
                                                                                     the onsets of 200 replies

    SAPLEX_TASK=M1-08 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder>
                                                                                     records of 2 dialogues, smoke run
    SAPLEX_TASK=M1-08 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 10 --minutes 40
                                                                                     records of 10 dialogues
    SAPLEX_TASK=M1-09 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 100 --minutes 180
                                                                                     100 dialogues, with the gates
    SAPLEX_TASK=M1-10 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --first 1150
        --count 1150 --each 23 --stage 1b,2,3a --minutes 240                         single turns, the second quarter
    SAPLEX_TASK=M1-10 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 470
        --stage talker --minutes 240                                                 coverage sentences
    SAPLEX_TASK=M4-02 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 150
        --stage 4b --variants 3 --minutes 240                                        monologues with backchannels
    SAPLEX_TASK=M1-10 modal run --detach scripts/tts_bakeoff.py::records <the same options> --resume <run id>
                                                                                     go on after a command that ended
    SAPLEX_TASK=M7-A4 SAPLEX_SOURCE=M4-01 modal run --detach scripts/tts_bakeoff.py::records <the same options>
        --resume <run id>,<run id>,<run id> --overlap 0.3,0.8                        the records again, shorter overlap

`<folder>` holds `scripts/` and `readings.jsonl` of a text generation run (`modal volume get saplex-runs
M1-02/<run id>`). `bank` writes `configs/voices.jsonl` and `configs/backchannels.json`: the smoke run tries five
seeds for the agent's voice, the full run takes the seed it is given. `onsets` makes the replies in the agent's
voice, has the aligner hear each for its text and for its reading, and prints the table of
`docs/reports/M1-05-alignment.md`; what the third job returned stays on the volume as `alignment.json`.
`records` has the voices of the registry say whole dialogues (`--count` of them from the dialogue `--first` on,
`--each` after one another for a user voice; docs/spec/03-data-pipeline.md, "Sets of M1"; with 4a or 4b in
`--stage` the dialogues have the backchannels of the bank, each is composed `--variants` times, and `<folder>`
holds `result.json` too), makes a clip that fails its gates (`saplex.datagen.quality`) again in a run of its own,
up to three times, and a last job composes the dialogues, encodes the two channels with Mimi and writes
`shards/000000.tar` and `records.json` (with `text`, the id of the text run), which `scripts/quality_report.py`
reads (`saplex.cloud.records`). `--resume` names the first run of a command with the same options that ended
early: the clips that it left are not made again (a clip that a run did not reach is made in a later run and
keeps its tries), and neither is what its recognition and its third job left. The runs
of its later tries may follow it, in their order and with commas between them: with all of them nothing is made
again, and the last job alone runs. `--overlap <lowest>,<highest>` composes the barge-ins of stage 4a with that
overlap in seconds, in the place of `barge_in.overlap_s` of `configs/data/timeline.toml`; `gen` of the records
says so. With `SAPLEX_SOURCE=<task>` the runs that `--resume` names are those of a finished command of that task:
its clips are composed again, and the shard and `records.json` go to the folder of this task, under the id of
the first run, or under `--into <name>` (two compositions of the same clips side by side, as M7-C1's two arms);
a folder of this task that holds a `records.json` already is refused, also as the first run of `--resume` (only a
run of this task that ended early, before its `records.json`, writes its own folder again).
`--draw <k>` composes them with fresh draws, the seed of a record k x 10,000,000 more (`records.OFFSET`): 0 for
the first composition of 3b, 1 for that of 4a and 4b, 2 for a second one of 3b; records.json has `draw`.

`bakeoff` runs two jobs one after the other, `saplex.cloud.tts_bakeoff.synthesize` and `recognize`, and prints the
tables of `docs/reports/M1-03-tts.md`. The clips stay on the volume `saplex-runs` below `<task>/<run id>/`, with
what the jobs returned (`synthesis.json`, `recognition.json`). Both jobs end at one deadline, `--minutes` after the
command started, and the synthesis stops after four fifths of that time, between two batches, with what it has. A
synthesis is attempted once per run. When the provider takes its container away, the command goes on with the
clips that the synthesis kept, and it starts each of the other jobs again as another attempt, STARTS times in all.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

import modal
import replay
import tomllib

from saplex.cloud import format_diag, japanese, tts_bakeoff, voice_bank, volume
from saplex.cloud import onsets as timing
from saplex.cloud import records as real
from saplex.datagen import encode, quality, shards, tts, voices
from saplex.stream import Spec

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "locks" / "models.json"
PRICES = ROOT / "locks" / "prices.json"
TAKEN = "was attempted before"  # in the error of `volume.claim`: the provider started the job a second time
STARTS = 4  # of a job whose container the provider takes away
SENTENCES = ROOT / "tests" / "fixtures" / "tts_sentences.tsv"
CONFIGS = ROOT / "configs"
# The folder of the runs on the volume and the tag of the bill. The images carry it to the jobs.
TASK = os.environ.get("SAPLEX_TASK", "M1-03")
SOURCE = os.environ.get("SAPLEX_SOURCE", "")  # the task of the runs that `records --resume` names, if another
CORES, GIB = 4, 16  # the host of the GPU: the request and the limit. The two checkpoints are 9 GB in bf16
CPU = 8, 32  # the host of a run without a GPU, which holds them in float32

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)


def image(*packages):
    """An image with `packages` and with what `saplex.text` imports (the extra `text`)."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(*packages, "fugashi>=1.3", "unidic-lite>=1.0.8")
        .env(
            {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK, "SAPLEX_SOURCE": SOURCE}
            | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # less memory held unused between batches
        )  # no job asks the hub for anything
        # This file too: scripts/user_side.py includes the app, and its jobs then import it by name.
        .add_local_python_source("saplex", "replay", "tts_bakeoff")
        .add_local_file(LOCK, "/root/locks/models.json")
        .add_local_file(CONFIGS / "data" / "timeline.toml", "/root/timeline.toml")
        .add_local_file(CONFIGS / "eval" / "heldout.json", "/configs/eval/heldout.json")  # the leak check
    )


# The two packages pin different versions of transformers (4.57.3 and 4.57.6), so each job has its image.
tts_image = image("qwen-tts==0.1.1", "torch==2.8.0", "torchaudio==2.8.0")  # the extra `tts` of pyproject.toml
asr_image = image("qwen-asr==0.0.6", "torch==2.8.0")  # the extra `align`
mimi_image = image("moshi==0.2.13", "torch==2.8.0", "soundfile==0.14.0")  # the extra `moshi`, and FLAC
app = modal.App("saplex-tts-bakeoff", tags={"task": TASK})
# The entry points add the GPU. Cores and memory are (request, limit): a job is billed for the larger of its
# request and its use, and the limit bounds that. `timeout` counts the seconds of one attempt.
HOST = {
    "cpu": (CORES, CORES),
    "memory": (1024 * GIB, 1024 * GIB),
    "retries": 0,
    "timeout": 600,
    "single_use_containers": True,  # the container ends with the job and bills no idle minute
    "volumes": {volume.MOUNT: models, volume.RUNS_MOUNT: runs},
}


def resumed(marker, saved):
    """None for a first start of a job (it takes the attempt `marker`); for a later one, what the earlier start
    left in `saved` ({} if nothing), so that the job goes on from there and pays for nothing twice."""
    if not marker.exists():
        volume.claim(marker, runs.commit)
        return None
    return json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}


@app.function(image=tts_image, **HOST)
def synthesize_job(run_id: str, deadline: float, voices: list, cells: list, batch: int) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    earlier = resumed(out / "attempt-synthesize", out / "synthesis.json")
    volume.check_deadline(deadline)
    tts_bakeoff.verify("/root/locks/models.json", (tts_bakeoff.DESIGN, tts_bakeoff.BASE))
    verified = time.time()
    design, base = (tts.load(volume.snapshot(repo)) for repo in (tts_bakeoff.DESIGN, tts_bakeoff.BASE))
    loaded = time.time()

    def save(result):  # after every batch and at the end: the volume keeps what was written if the job is taken away
        seconds = {"verify": verified - began, "load": loaded - verified, "job": time.time() - began}
        result = result | {"run": run_id, "seconds": seconds} | tts.environment()
        (out / "synthesis.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    result = tts_bakeoff.synthesize(out, deadline, design, base, voices, cells, batch, replay.write_wav, save, earlier)
    result = save(result)
    runs.commit()
    return result


@app.function(image=asr_image, **HOST)
def recognize_job(run_id: str, attempt: str, deadline: float, clips: list, batch: int) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    if done := resumed(out / f"attempt-recognize-{attempt}", out / "recognition.json"):
        return done  # an earlier start heard every clip
    volume.check_deadline(deadline)
    tts_bakeoff.verify("/root/locks/models.json", (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    verified = time.time()
    asr, aligner, where = tts_bakeoff.load_ears()
    loaded = time.time()
    rows = tts_bakeoff.recognize(out, deadline, asr, aligner, clips, batch, replay.read_wav)
    ended = time.time()
    seconds = {"verify": verified - began, "load": loaded - verified, "rows": ended - loaded, "job": ended - began}
    result = {"run": run_id, "seconds": seconds, "rows": rows} | where
    (out / "recognition.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result


@app.function(image=asr_image, **HOST)
def second_job(run_id: str, attempt: str, deadline: float, clips: list, batch: int) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / f"attempt-second-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    format_diag.verify("/root/locks/models.json")
    aligner, tok, where = format_diag.load()
    rows = timing.second(out, deadline, aligner, tok, clips, batch, replay.read_wav)
    result = {"run": run_id, "seconds": {"job": time.time() - began}, "rows": rows} | where
    (out / "alignment.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result


@app.function(image=mimi_image, **HOST)
def records_job(
    run_id: str,
    attempt: str,
    deadline: float,
    dialogues: dict,
    agent: str,
    found: dict,
    heard: dict,
    seen: dict,
    items: list,
    spent: list,
    stage: list,
    bank: dict | None = None,
    variants: int = 1,
    overlap: list | None = None,
    into: str = "",
    text: str = "",
    draw: int = 0,
) -> dict:
    import numpy as np
    import soundfile
    import torch

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, into or run_id)
    volume.claim(out / f"attempt-records-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify("/root/locks/models.json", (encode.REPO,))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def pack(user, agent):
        data = io.BytesIO()
        soundfile.write(data, np.stack([user, agent], axis=1), encode.RATE, format="FLAC")
        return data.getvalue()

    def stream():
        return encode.streaming(volume.snapshot(encode.REPO) / encode.FILE, device)

    def read(file):  # the clips of a later try are in the folder of its run
        return replay.read_wav(Path(volume.RUNS_MOUNT, SOURCE or TASK, file))

    def said(found):  # the clips of the bank, which lie below the folders of their own runs
        return [(*row[:-1], replay.read_wav(Path(volume.RUNS_MOUNT, row[-1]))) for row in found]

    users = {user for user, _ in dialogues.values()}
    clips = bank and {"a": said(bank["a"])} | {
        key: {who: said(bank.get(key, {}).get(who, [])) for who in users} for key in ("u", "stop")
    }
    cfg = tomllib.loads(Path("/root/timeline.toml").read_text(encoding="utf-8"))
    cfg, gen = real.overlapping(cfg, {"audio": f"{SOURCE or TASK}/{run_id}", "moshi": "0.2.13"}, overlap, stage)
    made, test, rows, dropped, kept = real.build(
        dialogues,
        agent,
        found,
        heard,
        seen,
        read,
        cfg,
        Spec.from_first_id(),
        stream,
        pack,
        gen,
        japanese.vocabulary(),
        stage,
        clips,
        variants,
        draw,
    )
    shard = out / "shards" / "000000.tar"
    shard.parent.mkdir(exist_ok=True)
    shards.write_shard(made, shard, test)
    back = list(shards.read_shard(shard))
    same = [
        one["meta"] == two["meta"] and all(np.array_equal(one[name], two[name]) for name in shards.ARRAYS)
        for one, two in zip(made, back, strict=True)
    ]
    result = {
        "run": run_id,
        "text": text,
        "draw": draw,
        "rows": rows,
        "dropped": dropped,
        "kept": kept,
        "manifest": [[one["meta"].id, one["meta"].split, one["meta"].user_voice] for one in made],
        "items": items,
        **real.judged(made, items),
        "frames": [one["meta"].frames for one in made],
        "bytes": shard.stat().st_size,
        "audio": sum(len(one["audio"]) for one in made),
        "same": sum(same),
        "seconds": {"job": time.time() - began},
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    result["spent"] = [spent[0] + result["seconds"]["job"], spent[1]]  # s of all jobs of the run, USD a second
    (out / "records.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


def host(gpu, seconds) -> tuple[dict, float]:
    """The options of a job on the GPU `gpu` (none: on the CPU) with `seconds` as its timeout, and the list price
    of a second of its container."""
    cores, gib = (CORES, GIB) if gpu else CPU
    usd = japanese.price(json.loads(PRICES.read_text(encoding="utf-8")), cores, gib, gpu or None)
    return {"gpu": gpu or None, "cpu": (cores, cores), "memory": (1024 * gib, 1024 * gib), "timeout": seconds}, usd


def unsettled(tries) -> bool:
    """Whether a clip with the problems `tries` of its tries so far is made again: its last try failed, and fewer
    than TRIES of them reached it."""
    return bool(tries[-1]) and sum(one != ["not made"] for one in tries) < quality.TRIES


def stored(run, name) -> dict:
    """What a job of the run `run` left on the volume of the runs: `synthesis` or `recognition`."""
    return json.loads(b"".join(runs.read_file(f"{SOURCE or TASK}/{run}/{name}.json")))


def left(run, name):
    """What `stored` returns, or nothing if the run has no such file."""
    try:
        return stored(run, name)
    except FileNotFoundError:
        return None


def written(folder) -> bool:
    """Whether the folder `folder` of the volume of the runs holds a `records.json`: a composition, of any draw."""
    try:
        next(iter(runs.read_file(f"{folder}/records.json")), None)
    except FileNotFoundError:
        return False
    return True


def show(rows, made, heard, usd):
    """Print the tables of a run, with the time and the cost of the whole matrix if the run was a smaller one."""
    found = tts_bakeoff.tabulate(rows, made["clips"], heard["rows"])
    whole = tts_bakeoff.morae_of(*tts_bakeoff.plan(rows, *tts_bakeoff.FULL))
    print(tts_bakeoff.render(made, heard, found, usd, whole if whole > sum(row["morae"] for row in found) else None))


def patient(start):
    """What the job returns that `start(attempt)` spawns. The provider starts a job whose container it took away
    again, and that start ends at the marker of the attempt (`volume.claim`): the job is then spawned as another
    attempt, STARTS times in all. Its deadline stays the same."""
    for left in reversed(range(STARTS)):
        attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        try:
            return start(attempt).get()
        except RuntimeError as error:
            if TAKEN not in str(error) or not left:
                raise
            print(f"attempt {attempt} was taken away: the job starts again")
            time.sleep(1)  # an attempt has the name of its second


def hear(rows, made, gpu, batch, deadline) -> tuple[dict, float]:
    """The second job for the clips of `made`: what it returned, and the list price of a second of its container."""
    options, usd = host(gpu, max(60, int(deadline - time.time())))
    clips = tts_bakeoff.asked(rows, made["clips"])

    def start(attempt):
        call = recognize_job.with_options(**options).spawn(made["run"], attempt, deadline, clips, batch)
        print(f"recognition of run {made['run']}, attempt {attempt}: function call {call.object_id}")
        return call

    return patient(start), usd


def both(rows, made, cells, gpu, batch, minutes) -> tuple[dict, dict, float]:
    """The two jobs for the voices `made` and `cells`, before one deadline: what each returned, and the list price
    of a second."""
    options, usd = host(gpu, 60 * minutes)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    clips = len(made) + sum(len(cell["rows"]) for cell in cells)
    print(
        f"run {run_id}: {clips} clips, {3600 * usd:.2f} USD an hour at list price, "
        f"at most {(60 * minutes + 60) * usd:.2f} USD for the two jobs"
    )
    started = time.time()
    # The synthesis is told to stop after four fifths of the time: a batch that has begun then ends before the
    # timeout of the job, and the clips of a run that was cut short are still heard.
    call = synthesize_job.with_options(**options).spawn(run_id, started + 48 * minutes, made, cells, batch)
    print(f"synthesis: function call {call.object_id}")
    try:
        clips = call.get()
    except RuntimeError as error:  # taken away: its second start ended at the marker, and the clips are kept
        clips = left(run_id, "synthesis") if TAKEN in str(error) else None
        if not clips:
            raise
        print(f"the synthesis was taken away: {clips['batches'][0]} of {clips['batches'][1]} batches are kept")
    return clips, *hear(rows, clips, gpu, batch, started + 60 * minutes)


@app.local_entrypoint()
def bakeoff(sentences: int = 8, agents: int = 1, users: int = 1, gpu: str = "L4", batch: int = 16, minutes: int = 15):
    rows = tts_bakeoff.sentences(SENTENCES)
    show(rows, *both(rows, *tts_bakeoff.plan(rows, sentences, agents, users), gpu, batch, minutes))


@app.local_entrypoint()
def bank(
    scripts: str,
    seeds: str = "0,1,2,3,4",
    lines: int = 20,
    users: int = 4,
    speakers: int = 2,
    variants: int = 1,
    gpu: str = "L4",
    batch: int = 16,
    minutes: int = 20,
):
    if TASK == "M1-03":
        sys.exit("the voice bank is task M1-04: run it with SAPLEX_TASK=M1-04")
    spoken = voice_bank.lines(scripts, lines)
    made, cells, rows = voice_bank.plan(spoken, [int(seed) for seed in seeds.split(",")], users, speakers, variants)
    clips, heard, usd = both(rows, made, cells, gpu, batch, minutes)
    found = tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"])
    registry, backchannels, text = voice_bank.select(found, made, f"{TASK}/{clips['run']}")
    voices.save(CONFIGS / "voices.jsonl", registry)
    (CONFIGS / "backchannels.json").write_text(json.dumps(backchannels, ensure_ascii=False, indent=1) + "\n", "utf-8")
    seconds = clips["seconds"]["job"], heard["seconds"]["job"]
    print(
        f"Run `{clips['run']}` on `{clips['gpu']}`: {len(found)} clips in {clips['batches'][0]} of "
        f"{clips['batches'][1]} batches; {seconds[0]:.0f} s of synthesis and {seconds[1]:.0f} s of recognition, "
        f"${sum(seconds) * usd:.2f} at list price.\n\n{text}"
    )


@app.local_entrypoint()
def backs(gpu: str = "L4", batch: int = 16, minutes: int = 150):
    if TASK == "M1-03":
        sys.exit("the backchannels of every voice are task M7-C8: run it with SAPLEX_TASK=M7-C8")
    registry, path = voices.load(CONFIGS / "voices.jsonl"), CONFIGS / "backchannels.json"
    bank = json.loads(path.read_text(encoding="utf-8"))
    lacking, stopless = (set(voice_bank.lacking(registry, bank, key)) for key in ("u", "stop"))
    asked = [row for row in voice_bank.items("u") if row["display"] != "ほんと。"]  # 0 of 39 voices passed it
    stops = voice_bank.items("s")
    train = [who for name, who in registry.items() if name[0] == "u" and voices.split(name) == "train"]
    made = [voice_bank.voice("u", who.seed, who.description) for who in train]
    assert [who["id"] for who in made] == [who.id for who in train], "a voice's number is its seed"
    cells = [voice_bank.cell("bc", who, 1, asked) for who in made if who["id"] in lacking]
    cells += [voice_bank.cell("stop", who, 1, stops) for who in made if who["id"] in stopless]
    made = [who for who in made if who["id"] in lacking | stopless]  # a voice that has both is not made again
    if not made:
        sys.exit("every train voice has backchannels and stop phrases: nothing to make")
    rows = [row | {"target": "", "yomi": ""} for row in (*asked, *stops)]
    clips, heard, usd = both(rows, made, cells, gpu, batch, minutes)
    found = tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"])
    bank = voice_bank.add(bank, found, f"{TASK}/{clips['run']}")
    path.write_text(json.dumps(bank, ensure_ascii=False, indent=1) + "\n", "utf-8")
    names = {who.id for who in train}
    covered = [
        len(names & {file.split("/")[-2] for files in bank.get(key, {}).values() for file in files})
        for key in ("u", "stop")
    ]
    tried = [row for row in found if row["cell"] in ("bc", "stop")]
    seconds = clips["seconds"]["job"] + heard["seconds"]["job"]
    print(
        f"Run `{clips['run']}` on `{clips['gpu']}`: {sum(row['passes'] for row in tried)} of {len(tried)} clips "
        f"pass, ${seconds * usd:.2f} at list price; of {len(train)} train voices {covered[0]} have backchannels and "
        f"{covered[1]} stop phrases."
    )


def again(replies, found, run, gpu, batch, deadline) -> dict:
    """The third job for the clips `found` of the replies `replies`: what it returned."""
    by_id = {row["id"]: row for row in replies}
    asked = [
        {"file": clip["file"]} | {key: by_id[clip["row"]][key] for key in ("display", "reading", "ids")}
        for clip in found
        if clip["row"] in by_id
    ]
    options, _ = host(gpu, max(60, int(deadline - time.time())))
    return patient(lambda attempt: second_job.with_options(**options).spawn(run, attempt, deadline, asked, batch))


@app.local_entrypoint()
def records(
    scripts: str,
    count: int = 2,
    gpu: str = "L4",
    batch: int = 16,
    minutes: int = 20,
    first: int = 0,
    each: int = 1,
    stage: str = "3b",
    resume: str = "",
    variants: int = 1,
    overlap: str = "",
    into: str = "",
    draw: int = 0,
):
    if TASK == "M1-03":
        sys.exit("the records are task M1-08: run it with SAPLEX_TASK=M1-08")
    into = into and os.path.normpath(into)  # `wide/` is `wide`; a folder outside the task's is refused
    if into and (into == "." or into.startswith("/") or into.split("/")[0] == ".."):
        sys.exit(f"--into {into}: name a folder below {TASK}")
    folder = into or resume.split(",")[0]  # a run of this task that ended early has no records.json yet
    if folder and written(f"{TASK}/{folder}"):
        sys.exit(f"{TASK}/{folder} holds a composition already: name a new folder with --into")
    registry = voices.load(CONFIGS / "voices.jsonl")
    made, cells, dialogues = real.plan(voice_bank.lines(scripts, 10**9), registry, count, first, each)
    backs, stages = None, stage.split(",")
    if {"4a", "4b"} & set(stages):  # with the backchannels of the bank
        backs = voice_bank.bank(scripts, json.loads((CONFIGS / "backchannels.json").read_text(encoding="utf-8")))
    rows = [row | {"target": "", "yomi": ""} for _, script in dialogues.values() for row in script]
    replies = [row for row in rows if row["role"] == "agent"]
    agent, speaker = made[0]["id"], {row["id"]: cell["voice"] for cell in cells for row in cell["rows"]}
    by_row, words, spans, tried, jobs = {}, {}, {}, {}, []
    # A clip that fails its gates is made again in a run with the next seed, TRIES times in all; a run that was cut
    # short is no try of the clips it did not reach, and there are at most STARTS runs more for them.
    for seed in range(1, quality.TRIES + STARTS + 1):
        started, old = time.time(), dict(enumerate(resume.split(","), 1)).get(seed, "")
        if old:
            clips, usd = stored(old, "synthesis"), host(gpu, 60)[1]
            heard = left(old, "recognition") or hear(rows, clips, gpu, batch, started + 60 * minutes)[0]
        elif SOURCE:
            sys.exit(f"clips are left to make: name the runs of all tries of the command of {SOURCE} with --resume")
        else:
            clips, heard, usd = both(rows, made, cells, gpu, batch, minutes)
        found = [clip for clip in tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"]) if clip["cell"] == "line"]
        passed = [clip for clip in found if clip["passes"]]
        jobs += [clips, heard]
        if any(clip["voice"] == agent for clip in passed):
            aligned = old and left(old, "alignment")
            jobs.append(aligned or again(replies, passed, clips["run"], gpu, batch, started + 60 * minutes))
            spans |= {f"{clips['run']}/{row['file']}": row["spans"] for row in jobs[-1]["rows"]}
        words |= {f"{clips['run']}/{row['file']}": row["words"] for row in heard["rows"]}
        problems = {clip["row"]: clip for clip in found}
        for row in (row["id"] for cell in cells for row in cell["rows"]):
            tried.setdefault(row, []).append(problems[row]["problems"] if row in problems else ["not made"])
        by_row |= {clip["row"]: clip | {"file": f"{clips['run']}/{clip['file']}"} for clip in passed}
        made, cells = real.again(made, cells, {row for row, tries in tried.items() if unsettled(tries)}, seed + 1)
        if not cells:
            break
    run = jobs[0]["run"]
    items = [[row["id"], row["kind"], speaker[row["id"]], tried[row["id"]]] for row in rows]
    job = records_job.with_options(**host(gpu, 60 * minutes)[0])
    spent = [sum(one["seconds"]["job"] for one in jobs), usd]
    last, text = time.time() + 60 * minutes, min(Path(scripts, "scripts").glob("*.jsonl")).stem[:-5]
    over = [float(second) for second in overlap.split(",")] if overlap else None
    packed = patient(
        lambda attempt: job.spawn(
            run,
            attempt,
            last,
            dialogues,
            agent,
            by_row,
            words,
            spans,
            items,
            spent,
            stages,
            backs,
            variants,
            over,
            into,
            text,
            draw,
        )
    )
    seconds = packed["spent"][0]
    print(
        f"Run `{run}` on `{jobs[0]['gpu']}`: {seconds:.0f} s for the {len(jobs) + 1} jobs, ${seconds * usd:.2f} at "
        f"list price.\n\n{real.render(packed)}"
    )


@app.local_entrypoint()
def onsets(scripts: str, lines: int = 16, seed: int = 0, gpu: str = "L4", batch: int = 16, minutes: int = 20):
    if TASK == "M1-03":
        sys.exit("the onsets are task M1-05: run it with SAPLEX_TASK=M1-05")
    replies = [row for row in voice_bank.lines(scripts, lines) if row["role"] == "agent"]
    made, cells, rows = voice_bank.plan(replies, [seed], 0, 0, 0)
    started = time.time()
    clips, heard, usd = both(rows, made, cells, gpu, batch, minutes)
    found = [clip for clip in tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"]) if clip["cell"] == "line"]
    seen = again(replies, found, clips["run"], gpu, batch, started + 60 * minutes)
    seconds = sum(job["seconds"]["job"] for job in (clips, heard, seen))
    print(
        f"Run `{clips['run']}` on `{clips['gpu']}`: {seconds:.0f} s for the three jobs, ${seconds * usd:.2f} at "
        f"list price.\n\n{timing.render(found, timing.timings(replies, found, heard['rows'], seen['rows']))}"
    )


@app.local_entrypoint()
def measure(run: str, gpu: str = "L4", batch: int = 16, minutes: int = 15):
    rows, made = tts_bakeoff.sentences(SENTENCES), stored(run, "synthesis")
    show(rows, made, *hear(rows, made, gpu, batch, time.time() + 60 * minutes))


@app.local_entrypoint()
def tables(run: str, gpu: str = "L4"):
    show(tts_bakeoff.sentences(SENTENCES), stored(run, "synthesis"), stored(run, "recognition"), host(gpu, 0)[1])
