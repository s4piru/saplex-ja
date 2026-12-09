"""Build the evaluation sets of held-out real speech (plan v2, task A1) on the private data volume: for Common
Voice, as `dev` and `sealed`, conversations of E11 of one speaker each, clips for the character error rate and fact
items, below `/data/sets/<name>/` in the stored format of the task (`saplex.cloud.real_sets`).

    modal run scripts/build_real_sets.py::archives                         what training read of ReazonSpeech
    modal run --detach scripts/build_real_sets.py::common_voice --talks 2 --facts 6 --clips 5 --root sets-pilot
    modal run --detach scripts/build_real_sets.py::common_voice --root sets-<new>   the sets, about 5 minutes
    modal run scripts/build_real_sets.py::check                            the sets on the volume, read back
    modal run scripts/build_real_sets.py::prune                            the fact sets without items in doubt

`common_voice` downloads the archive of Common Voice once (one of the seven downloads of a day) and does all its
work in that job; it refuses a `--root` that already holds sets, which are never built again in place. `prune`
drops the fact items in doubt from the stored sets (`real_sets.pruned`). `archives` says which archives of
ReazonSpeech no training run has read; there is none in the part that the owner allowed, so no set of ReazonSpeech
is built (docs/decisions/0075). The jobs use no GPU. They print and return numbers only: no sentence, no speaker.
"""

import json
import os
import tempfile
import time
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, real_sets, reazon, volume

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M7-A1")
CORES, GIB = 4, 16
READ = 0.5  # the share of the clips of an archive whose sentences the runs kept, from which on a run has read it

runs = modal.Volume.from_name(volume.RUNS).with_mount_options(read_only=True)
data = modal.Volume.from_name(commonvoice.NAME)
# Open JTalk (the extra `openjtalk` of pyproject.toml) is built from its source and brings its dictionary and its
# voice with the first sentence it speaks.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake")
    .uv_pip_install("numpy>=1.26,<3", "soundfile==0.14.0", "soxr==1.2.0", "fugashi==1.5.2", "unidic-lite==1.0.8")
    .uv_pip_install("pyopenjtalk==0.4.1")
    .run_commands("python -c 'import pyopenjtalk; pyopenjtalk.tts(\"はい\")'")
    .add_local_python_source("saplex")
)
app = modal.App("saplex-build-real-sets", image=image, tags={"task": TASK})
HOST = {"cpu": CORES, "memory": 1024 * GIB, "retries": 0, "timeout": 600}


@app.function(
    **HOST,
    volumes={volume.RUNS_MOUNT: runs},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def archives_job(tasks: list) -> dict:
    """What the runs of `tasks` kept and read of ReazonSpeech: the folders with sentences of windows and how many
    each has, the data that each training run named, and for every archive of the corpus its clips and how many of
    them have a sentence that a folder kept."""
    said, folders, trained = set(), {}, {}
    for folder in sorted(folder for task in tasks for folder in Path(volume.RUNS_MOUNT, task).iterdir()):
        if (folder / "train.json").exists():
            texts = json.loads((folder / "train.json").read_text(encoding="utf-8"))
            folders[f"{folder.parent.name}/{folder.name}"] = len(texts)
            said.update(texts)
        if (folder / "result.json").exists():
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            trained[f"{folder.parent.name}/{folder.name}"] = [result.get("stage"), result.get("data")]
    table = Path(tempfile.mkdtemp(), "table.tsv")
    reazon.fetch(reazon.TABLE, table, os.environ["HF_TOKEN"])
    with table.open(encoding="utf-8") as lines:
        found = reazon.read(lines, said)
    return {"folders": folders, "trained": trained, "archives": found}


@app.function(
    **HOST,
    volumes={commonvoice.MOUNT: data},
    secrets=[modal.Secret.from_name("mdc", required_keys=["MDC_API_KEY"])],
)
def common_voice_job(run_id: str, deadline: float, sizes: dict, root: str, questions: dict) -> dict:
    began = time.time()
    out = Path(commonvoice.MOUNT, root)
    if any(out.glob("*/index.json")):  # runs, cached codes and variants read the stored sets by their item ids
        raise FileExistsError(f"{out} holds stored sets: build into a new --root")
    volume.claim(out / "runs" / run_id, data.commit)  # before the request that spends a download
    probe = set(json.loads(Path(commonvoice.ROOT, "references.json").read_text(encoding="utf-8")))
    archive = Path(tempfile.mkdtemp(), "archive.tar.gz")
    commonvoice.fetch_archive(os.environ["MDC_API_KEY"], archive)
    volume.check_deadline(deadline)
    names = {"validated.tsv", "test.tsv", "dev.tsv", "clip_durations.tsv"}
    tables = {name: commonvoice.rows(blob) for name, blob in commonvoice.read_members(archive, names).items()}
    durations = {row["clip"]: int(row["duration[ms]"]) for row in tables["clip_durations.tsv"]}
    free = real_sets.common_voice(tables["validated.tsv"], tables["dev.tsv"], tables["test.tsv"], probe, durations)
    picked = {"dev": real_sets.chosen(free["dev"], **sizes)}
    free["sealed"] = real_sets.apart(free["sealed"], sum(real_sets.taken(picked["dev"]).values(), []))
    picked["sealed"] = real_sets.chosen(free["sealed"], **sizes)
    rows = {split: real_sets.taken(one) for split, one in picked.items()}
    print(f"chosen after {time.time() - began:.0f} s")
    wanted = {row["clip"] for one in rows.values() for part in one.values() for row in part}
    waves = {name: real_sets.heard(blob) for name, blob in commonvoice.read_members(archive, wanted).items()}
    if len(waves) != len(wanted):
        raise RuntimeError(f"{len(wanted)} clips chosen, {len(waves)} of them are in the archive")
    asked = {text: real_sets.spoken(text) for texts in questions.values() for text in texts}
    result = {"run": run_id, "sets": {}, "free": {}, "seen": {}}
    for split, groups in free.items():
        result["sets"] |= real_sets.write(
            out, real_sets.sets(picked[split], waves, asked, questions, "common-voice", split)
        )
        whole = sum(len(group) >= real_sets.TURNS for group in groups)
        result["free"][split] = {"speakers": len(groups), "clips": sum(map(len, groups)), "of_five": whole}
        # Of the clips that each set takes, those whose sentence a speaker of training says too.
        result["seen"][split] = {kind: sum(row["seen"] for row in part) for kind, part in rows[split].items()}
    result["seconds"] = time.time() - began
    (out / "runs" / run_id).write_text(json.dumps(result), encoding="utf-8")
    data.commit()
    return result


@app.function(**HOST, volumes={commonvoice.MOUNT: data.with_mount_options(read_only=True)})
def stored_job(root: str) -> dict:
    folders = sorted(file.parent for file in Path(commonvoice.MOUNT, root).glob("*/index.json"))
    return {folder.name: real_sets.stored(folder) for folder in folders}


@app.function(**HOST, volumes={commonvoice.MOUNT: data})
def prune_job(run_id: str, root: str, questions: dict) -> dict:
    """Prune every stored fact set of Common Voice below `root` in place (`real_sets.pruned`): the old index stays
    beside the new one as `index-<run_id>.json`, no clip is deleted. Returns the dropped ids of each set."""
    out = Path(commonvoice.MOUNT, root)
    volume.claim(out / "runs" / run_id, data.commit)
    dropped = {}
    for file in sorted(out.glob("facts-common-voice-*/index.json")):
        index = json.loads(file.read_text(encoding="utf-8"))
        pruned = real_sets.pruned(index, questions)
        dropped[file.parent.name] = [item["id"] for item in index["items"] if item not in pruned["items"]]
        if dropped[file.parent.name]:
            file.rename(file.with_name(f"index-{run_id}.json"))
            file.write_text(json.dumps(pruned, ensure_ascii=False), encoding="utf-8")
    (out / "runs" / run_id).write_text(json.dumps(dropped), encoding="utf-8")
    data.commit()
    return dropped


def usd(seconds) -> float:
    """The list price of `seconds` of a job of this app."""
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    return seconds * japanese.price(prices, CORES, GIB)


@app.local_entrypoint()
def archives(tasks: str = "M2-05,M4-03", minutes: int = 30):
    began = time.time()
    result = archives_job.with_options(timeout=60 * minutes).spawn(tasks.split(",")).get()
    shares = {int(number): kept / clips for number, (clips, kept) in result["archives"].items()}
    read = sorted(number for number, share in shares.items() if share > READ)
    least, most = min(shares[number] for number in read), max(shares[n] for n in shares if n not in read)
    print(f"sentences of windows that the runs kept: {result['folders']}")
    for run, (stage, named) in result["trained"].items():
        if stage == "1a" and set(named.split(",")) & set(result["folders"]):
            print(f"{run} trained on {named}")
    print(f"{len(shares)} archives, read: {read}")
    print(f"share of the clips whose sentence was kept: at least {least:.3f} in these, at most {most:.3f} in another")
    # `medium` is the part that the owner allowed (docs/spec/08-costs-licenses-risks.md).
    print(f"archives of `medium` that no run has read: {sorted(set(range(reazon.SHARDS)) - set(read))}")
    print(f"at most ${usd(time.time() - began):.2f}")


@app.local_entrypoint()
def common_voice(talks: int = 40, facts: int = 60, clips: int = 200, root: str = real_sets.SETS, minutes: int = 60):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}: at most ${usd(60 * minutes):.2f} at list price")
    job = common_voice_job.with_options(timeout=60 * minutes)
    sizes = {"talks": talks, "facts": facts, "clips": clips}
    facts = json.loads((ROOT / "configs" / "eval" / "facts_v2.json").read_text(encoding="utf-8"))
    result = job.spawn(run_id, time.time() + 60 * minutes, sizes, root, facts["real_questions"]).get()
    print(json.dumps(result, indent=1))
    print(f"${usd(result['seconds']):.2f}")


@app.local_entrypoint()
def check(root: str = real_sets.SETS):
    print(json.dumps(stored_job.spawn(root).get(), indent=1))


@app.local_entrypoint()
def prune(root: str = real_sets.SETS):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    facts = json.loads((ROOT / "configs" / "eval" / "facts_v2.json").read_text(encoding="utf-8"))
    print(json.dumps(prune_job.spawn(run_id, root, facts["real_questions"]).get(), indent=1))
