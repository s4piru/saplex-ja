"""The stored evaluation sets of plan v2 (task M7-A1): the texts of `configs/eval`, spoken by the held-out
designed voices (Qwen3-TTS) and by Open JTalk, as sets on the volume of the runs.

    SAPLEX_TASK=M7-A1 modal run --detach scripts/build_sets.py --count 3 --out pilot    a pilot: 3 items a set
    SAPLEX_TASK=M7-A1 modal run --detach scripts/build_sets.py                           the sixteen sets
    SAPLEX_TASK=M7-A1 modal run --detach scripts/build_sets.py --run <run id> --tries 8    go on with a run, more tries

The sets are those of `saplex.eval.factsets.plan`: E11, fact test v2, E4 and E2, each in the dev voices, in the sealed
voices and, for both splits, in Open JTalk (docs/spec/06-evaluation.md, "Stored sets"). The designed voices are
made as the records of the training data make them (`saplex.cloud.tts_bakeoff.synthesize`, up to three parts on an
L4 each), Open JTalk speaks through pyopenjtalk on CPUs with its default voice, and Qwen3-ASR hears every clip
(`saplex.eval.factsets.problems`: the gates of a user's clip, and a clip that states a fact must be heard to state
it). A designed clip that fails is made again with the next seed (`--tries` of them in all, three by default); from the
fourth try on, and for Open JTalk then too, the aligner is given the text in another reading
(`saplex.eval.factsets.retry`), because it times the first word late for some texts, whatever they say; Open JTalk
always speaks the text itself. The last job writes the sets
below `<task>/<out>/<name>/` (`saplex.eval.factsets.store`); an item with a clip that never passed is left out and
printed. The clips of the run and `state.json`, the clips that passed, stay below `<task>/<run id>/`: `--run` goes
on from them and makes only what is missing or what has another text.
"""

import io
import json
import os
import shutil
import time
from pathlib import Path

import modal
import replay

from saplex.cloud import japanese, tts_bakeoff, voice_bank, volume
from saplex.datagen import heldout, quality, tts, voices
from saplex.eval import factsets as sets

ROOT = Path(__file__).resolve().parents[1]
LOCK = "/root/locks/models.json"
TASK = os.environ.get("SAPLEX_TASK", "M7-A1")  # the folder of the runs on the volume and the tag of the bill
PARTS = 3  # GPU jobs at a time
BATCH = 16  # clips of a batch, as in the records of the training data
CORES, GIB = 4, 16  # the host of a job

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12")
env = {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK}  # no job asks the hub for anything
text = ("fugashi>=1.3", "unidic-lite>=1.0.8")  # what `saplex.text` imports


def image(built):
    locks = ROOT / "locks" / "models.json"
    return built.env(env).add_local_python_source("saplex", "replay").add_local_file(locks, LOCK)


# The packages of Qwen3-TTS and Qwen3-ASR pin different versions of transformers: the extras `tts` and `align`.
tts_image = image(base.uv_pip_install("qwen-tts==0.1.1", "torch==2.8.0", "torchaudio==2.8.0", *text))
asr_image = image(base.uv_pip_install("qwen-asr==0.0.6", "torch==2.8.0", *text))
# The extra `openjtalk`. pyopenjtalk is built from its source and fetches its dictionary at the first call.
plain_image = image(
    base.apt_install("build-essential", "cmake")
    .uv_pip_install("pyopenjtalk==0.4.1", "soxr==1.2.0", "numpy>=1.26", *text)
    .run_commands("python -c \"import pyopenjtalk; pyopenjtalk.tts('こんにちは')\"")
)
app = modal.App("saplex-build-sets", tags={"task": TASK})
HOST = {
    "cpu": (CORES, CORES),
    "memory": (1024 * GIB, 1024 * GIB),
    "single_use_containers": True,  # a job sees what the jobs before it wrote, and bills no idle minute
    "volumes": {volume.MOUNT: models, volume.RUNS_MOUNT: runs},
}


@app.function(image=tts_image, gpu="L4", timeout=3600, **HOST)
def speak(run: str, people: list, cells: list) -> dict:
    began = time.time()
    tts_bakeoff.verify(LOCK, (tts_bakeoff.DESIGN, tts_bakeoff.BASE))
    design, cloner = (tts.load(volume.snapshot(repo)) for repo in (tts_bakeoff.DESIGN, tts_bakeoff.BASE))
    out, write = Path(volume.RUNS_MOUNT, TASK, run), replay.write_wav
    made = tts_bakeoff.synthesize(out, began + 3300, design, cloner, people, cells, BATCH, write, lambda _: None)
    runs.commit()
    return {"clips": made["clips"], "seconds": time.time() - began}


@app.function(image=plain_image, timeout=1800, **HOST)
def jtalk(run: str, rows: list) -> dict:
    import numpy as np
    import pyopenjtalk
    import soxr

    began, clips = time.time(), []
    Path(volume.RUNS_MOUNT, TASK, run, "ojt").mkdir(parents=True, exist_ok=True)
    for row in rows:
        wave, rate = pyopenjtalk.tts(row["text"])  # float64 on the scale of 16 bits, 48 kHz
        pcm = soxr.resample((wave / 32768).astype(np.float32), rate, tts.RATE)
        replay.write_wav(Path(volume.RUNS_MOUNT, TASK, run, "ojt", f"{row['id']}.wav"), pcm)
        # The gates judge it as a user's clip (`voice`); nothing caps it and it has no reference to be near to.
        clip = {"file": f"ojt/{row['id']}.wav", "cell": "line", "voice": "user", "row": row["id"]}
        clips.append(clip | {"seed": 0, "samples": len(pcm), "capped": False, "similarity": 1.0})
    runs.commit()
    return {"clips": clips, "seconds": time.time() - began}


@app.function(image=asr_image, gpu="L4", timeout=1800, **HOST)
def hear(run: str, clips: list) -> dict:
    began = time.time()
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, aligner, _ = tts_bakeoff.load_ears()
    out = Path(volume.RUNS_MOUNT, TASK, run)
    rows = tts_bakeoff.recognize(out, began + 1700, asr, aligner, clips, BATCH, replay.read_wav)
    return {"rows": rows, "seconds": time.time() - began}


@app.function(image=plain_image, timeout=1800, **HOST)
def pack(run: str, out: str, planned: list, state: dict, references: dict) -> dict:
    import numpy as np

    began, root = time.time(), Path(volume.RUNS_MOUNT, TASK)

    def read(space):
        return lambda name: replay.read_wav(root / run / state[space][name]["file"]) if name in state[space] else None

    rows = []
    for one in planned:
        shutil.rmtree(root / out / one["name"], ignore_errors=True)
        space = "ojt" if one["group"] == "open-jtalk" else "line"
        index, seconds = sets.store(root / out / one["name"], one, read(space), replay.write_wav)
        kept = index["items"]
        people, clips = len({item["voice"] for item in kept}), sum(len(item["clips"]) for item in kept)
        rows.append([one["name"], f"{len(kept)} of {len(one['items'])}", clips, people, f"{seconds / 60:.1f}"])
    # The voices of this run against the reference clips of the registry: a held-out voice is the registered one.
    made = {name: root / run / "reference" / name / "reference.wav" for name in references}
    same = [
        np.array_equal(replay.read_wav(new), replay.read_wav(Path(volume.RUNS_MOUNT, references[name])))
        for name, new in made.items()
    ]
    runs.commit()
    return {"rows": rows, "same": [sum(same), len(same)], "seconds": time.time() - began}


def left(run):
    """`state.json` of the run `run` on the volume, or a new state: by `line` (the designed voices) and `ojt` the
    clips that passed, `{id of the row: {file, text}}`, and `seed`, the tries that the run has made."""
    try:
        return json.loads(b"".join(runs.read_file(f"{TASK}/{run}/state.json")))
    except FileNotFoundError:
        return {"line": {}, "ojt": {}, "seed": 0}


def save(run, state):
    with runs.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(json.dumps(state, ensure_ascii=False).encode()), f"{TASK}/{run}/state.json")


def missing(state, space, rows) -> list:
    """The rows of `rows` without a clip that passed, with their text, in `state[space]`."""
    return [row for row in rows if state[space].get(row["id"], {}).get("text") != row["text"]]


@app.local_entrypoint()
def main(count: int = 0, out: str = "sets", run: str = "", tries: int = quality.TRIES):
    registry = voices.load(ROOT / "configs" / "voices.jsonl")
    planned = sets.plan(sets.load(ROOT / "configs" / "eval"), heldout.load()["qwen3_tts"], count or None)
    wanted = {"line": {}, "ojt": {}}
    for one in planned:
        wanted["ojt" if one["group"] == "open-jtalk" else "line"] |= {row["id"]: row for row in sets.rows(one)}
    run = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    state, tried, seconds = left(run), {}, {"L4": 0.0, "": 0.0}
    print(f"run {run}: " + ", ".join(f"{len(rows)} clips ({space})" for space, rows in wanted.items()))
    for seed in range(state["seed"] + 1, state["seed"] + 1 + tries):
        # From the try after TRIES on, a clip that failed is tried with another reading of its text (`retry`).
        trying = {
            space: {
                row["id"]: sets.retry(row, seed - quality.TRIES - 1) if seed > quality.TRIES else row
                for row in missing(state, space, wanted[space].values())
            }
            for space in wanted
        }
        if seed in range(2, quality.TRIES + 1):  # Open JTalk says a text one way: once as it is
            trying["ojt"] = {}
        made = {"line": [], "ojt": []}
        said = jtalk.spawn(run, list(trying["ojt"].values())) if trying["ojt"] else None
        todo = list(trying["line"].values())
        if todo:
            names = list(dict.fromkeys(row["voice"] for row in todo))
            people = {name: voice_bank.voice("u", registry[name].seed, registry[name].description) for name in names}
            cells = [
                voice_bank.cell("line", people[name], seed, [row for row in todo if row["voice"] == name])
                for name in names
            ]
            parts = [(run, [people[cell["voice"]] for cell in part], part) for part in sets.shares(cells, PARTS)]
            jobs = list(speak.starmap(parts))
            made["line"] = [clip for job in jobs for clip in job["clips"]]
            seconds["L4"] += sum(job["seconds"] for job in jobs)
        if said:
            job = said.get()
            made["ojt"], seconds[""] = job["clips"], seconds[""] + job["seconds"]
        if not made["line"] and not made["ojt"]:
            break
        asked = [
            clip for space, clips in made.items() for clip in tts_bakeoff.asked(list(trying[space].values()), clips)
        ]
        parts = min(PARTS, len(asked))
        jobs = list(hear.map([run] * parts, [asked[k::parts] for k in range(parts)]))
        heard = [row for job in jobs for row in job["rows"]]
        seconds["L4"] += sum(job["seconds"] for job in jobs)
        texts = {row["file"]: row["heard"] for row in heard}
        for space, clips in made.items():
            files = {clip["row"]: clip["file"] for clip in clips}
            for row, found in sets.problems(list(trying[space].values()), clips, heard).items():
                tried.setdefault((space, row), []).append([*found, texts.get(files[row], "")])
                if not found:
                    state[space][row] = {"file": files[row], "text": wanted[space][row]["text"]}
        state["seed"] = seed
        save(run, state)
        short = {space: len(missing(state, space, rows.values())) for space, rows in wanted.items()}
        print(f"try {seed}: " + ", ".join(f"{count} clips to make ({space})" for space, count in short.items()))
    for space, rows in wanted.items():  # with what the gates found at every try, and what was heard at it
        for row in missing(state, space, rows.values()):
            print(f"not passed ({space}): {row['id']} {row['text']} {tried.get((space, row['id']), 'not made')}")
    references = {name: registry[name].clip for name in dict.fromkeys(row["voice"] for row in wanted["line"].values())}
    packed = pack.remote(run, out, planned, state, references)
    seconds[""] += packed["seconds"]
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    usd = sum(spent * japanese.price(prices, CORES, GIB, gpu or None) for gpu, spent in seconds.items())
    print(
        f"Run `{run}`, sets below `{TASK}/{out}/`: {seconds['L4']:.0f} s of L4 jobs and {seconds['']:.0f} s of CPU "
        f"jobs, ${usd:.2f} at list price. Reference clips the same as the registry's: {packed['same'][0]} of "
        f"{packed['same'][1]}.\n\n" + japanese.table(["Set", "Items", "Clips", "Voices", "Minutes"], packed["rows"])
    )
