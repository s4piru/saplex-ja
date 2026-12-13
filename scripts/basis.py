"""Real conversations (task M7-A9; docs/spec/03-data-pipeline.md, "Real conversations").

    SAPLEX_TASK=M7-A9 modal run scripts/basis.py::fetch       the Japanese part of the dataset, to the private volume
    SAPLEX_TASK=M7-A9 modal run scripts/basis.py::explore     the file layout and the label format, no content
    SAPLEX_TASK=M7-A9 modal run scripts/basis.py::turns       the turns of every piece, from the transcript rows
    SAPLEX_TASK=M7-A9 modal run --detach scripts/basis.py::convert --numbers 1,2     records of conversations

`fetch` downloads only `ja/` (and the two documents of the labels) of the gated dataset, inside a Modal function, to
`/data/basis/raw/` of the private data volume, and writes `/data/basis/index.json` (`saplex.datagen.basis.index`): a
conversation is one piece of a folder (the files that share a stem), with its opaque number, whether it is held out,
and the file of each speaker by the speaker's number in the dataset. It returns the labels of the held-out speakers,
which go to `configs/eval/heldout.json` under `basis`; until they are there `build` raises. Nothing of the data is
printed, committed or left outside the private volume. `convert` runs the four steps of `saplex.cloud.basis` as four
jobs, each in its own image, and writes the shard below `/data/basis/records/<run id>/`. Turns are read from
`/data/basis/turns/<number>.json`, which `turns` writes for every piece (`saplex.datagen.basis.read`):
`{"segments": [[speaker, start_s, end_s], ...], "echo": [[speaker, other, share], ...], "cuts": [[start_s, end_s],
...], "tracks": {...}}`, the speakers as the speaker numbers of the piece's tracks in index.json, the times those of the
transcript rows of `ja/segments.jsonl` (seconds from the start of the piece's files, one clock for every track), `cuts`
the echo rows, `tracks` those of the piece in index.json when the file was written (a builder refuses a file whose
tracks are not those of index.json now). No text is stored. `hear` writes what it has heard after every batch; the
clips left at the deadline are not heard, and their turns are lost.
"""

import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import modal

from saplex.cloud import basis as work
from saplex.cloud import commonvoice, format_diag, japanese, tts_bakeoff, volume
from saplex.datagen import basis, encode, heldout
from saplex.datagen.shards import write_shard
from saplex.stream import Spec

TASK = os.environ.get("SAPLEX_TASK", "M7-A9")
ROOT = Path(__file__).resolve().parents[1]
REPO = "basis-ai/basis-conversations-1500"
LOCK = "/root/locks/models.json"
BASE = os.environ.get("BASIS_ROOT", f"{commonvoice.MOUNT}/basis")  # on the private data volume
SPEC = Spec.from_first_id()
LONG = 40.0  # s: a turn of the agent longer than this is not heard (its text would be cut)
NEW_TOKENS = 512
secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name(commonvoice.NAME)  # private
HOST = {
    "retries": 0,
    "timeout": 600,
    "single_use_containers": True,
    "volumes": {volume.MOUNT: models, commonvoice.MOUNT: data},
}


def image(*packages, **env):
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(*packages, "fugashi==1.5.2", "unidic-lite==1.0.8", "soundfile==0.14.0", "soxr==1.2.0")
        .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK, "BASIS_ROOT": BASE} | env)
        .add_local_python_source("saplex")
        .add_local_file(ROOT / "locks" / "models.json", LOCK)
        .add_local_file(ROOT / "configs" / "eval" / "heldout.json", "/configs/eval/heldout.json")
    )


plain = image("huggingface_hub==1.14.0", HF_HUB_OFFLINE="0", HF_HOME="/tmp/hf")  # the models volume is read-only
thinker = image(
    "torch==2.8.0",
    "transformers==5.12.1",
    "huggingface_hub==1.14.0",
    "tokenizers==0.22.2",
    "safetensors==0.7.0",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)
ears = image("qwen-asr==0.0.6", "torch==2.8.0")
codec = image("moshi==0.2.13", "torch==2.8.0")
app = modal.App("saplex-basis", tags={"task": TASK})


def index() -> dict:
    return json.loads(Path(BASE, "index.json").read_text(encoding="utf-8"))


def read_track(path):
    """A track as mono float32 at 24 kHz."""
    import soundfile
    import soxr

    wave, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return soxr.resample(wave.mean(axis=1), rate, encode.RATE)


def conversation(number):
    """`(tracks, by_speaker, apart, cuts)` of a conversation of the training: refused if it is held out."""
    entry = index()["conversations"][str(number)]
    basis.refuse(entry)
    files = entry["tracks"]
    found = json.loads(Path(BASE, "turns", f"{number}.json").read_text(encoding="utf-8"))
    if found.get("tracks") != files:
        raise ValueError("a turns file is not that of the tracks of its piece in index.json: run `turns` again")
    tracks = {int(who): read_track(Path(BASE, "raw", name)) for who, name in files.items()}
    rows = found["segments"]
    by = {who: basis.turns([(s, e) for k, s, e in rows if k == who]) for who in tracks}
    return tracks, by, basis.echoed(found["echo"]), found["cuts"]


@app.function(image=plain, **(HOST | {"cpu": 2, "memory": 8192, "timeout": 900}))
def turns_job() -> dict:
    """The turns file of every piece (`saplex.datagen.basis.read`); returns the echo shares of the training pieces,
    numbers only."""
    lines = Path(BASE, "raw", "ja", "segments.jsonl").read_text(encoding="utf-8").splitlines()
    entries = index()
    found = basis.read([json.loads(line) for line in lines], entries)
    Path(BASE, "turns").mkdir(exist_ok=True)
    for number, one in found.items():
        mine = one | {"tracks": entries["conversations"][str(number)]["tracks"]}  # compared by `conversation`
        Path(BASE, "turns", f"{number}.json").write_text(json.dumps(mine), encoding="utf-8")
    data.commit()
    return {number: one["echo"] for number, one in found.items() if not entries["conversations"][str(number)]["held"]}


@app.function(image=plain, secrets=[secret], **(HOST | {"cpu": 4, "memory": 8192, "timeout": 3600}))
def fetch_job() -> dict:
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ["HF_TOKEN"]
    snapshot_download(
        REPO,
        repo_type="dataset",
        allow_patterns=["ja/*", "ANNOTATIONS.md", "FIELDS.md"],
        local_dir=f"{BASE}/raw",
        token=token,
    )
    files = [
        name for name in HfApi(token=token).list_repo_files(REPO, repo_type="dataset") if name.startswith("ja/audio/")
    ]
    found = basis.index(files)
    Path(BASE, "index.json").write_text(json.dumps(found), encoding="utf-8")
    data.commit()
    return {
        "conversations": len(found["conversations"]),
        "tracks": len(files),
        "held out": [int(number) for number, one in found["conversations"].items() if one["held"]],
        "held speakers": [work.label(who) for who in basis.held_speakers(found)],
    }


@app.function(image=plain, **(HOST | {"cpu": 2, "memory": 8192, "timeout": 900}))
def explore_job() -> dict:
    """The documents of the labels, and for each field of the two `.jsonl` files its type and a few numbers; strings
    only when they take at most 12 values of at most 24 characters and are no id, speaker or text."""
    out = {name: Path(BASE, "raw", name).read_text(encoding="utf-8") for name in ("ANNOTATIONS.md", "FIELDS.md")}
    for name in ("metadata.jsonl", "segments.jsonl"):
        fields = {}
        rows = 0
        for line in Path(BASE, "raw", "ja", name).read_text(encoding="utf-8").splitlines():
            rows += 1
            for key, value in json.loads(line).items():
                fields.setdefault(key, []).append(value)
        out[name] = {"rows": rows, "fields": {key: describe(key, values) for key, values in fields.items()}}
    return out


def describe(key, values) -> str:
    kinds = Counter(type(value).__name__ for value in values)
    numbers = [value for value in values if isinstance(value, int | float) and not isinstance(value, bool)]
    text = f"{dict(kinds)}"
    if numbers:
        text += f" min {min(numbers):.3g} max {max(numbers):.3g}"
    strings = {value for value in values if isinstance(value, str)}
    hidden = any(word in key.lower() for word in ("id", "speaker", "text", "name", "transcript"))
    if strings and not hidden and len(strings) <= 12 and all(len(value) <= 24 for value in strings):
        text += f" values {sorted(strings)}"
    return text


@app.function(image=plain, **(HOST | {"cpu": 8, "memory": 32768, "timeout": 1800}))
def clips_job(run_id: str, numbers: list) -> dict:
    """Step 1: the agent turns of the stretches of each conversation, as clips at 24 kHz, in `work/<run>/clips.npz`."""
    import numpy as np

    out = Path(BASE, "work", run_id)
    out.mkdir(parents=True)
    clips, count, banned = {}, Counter(), set(basis.held_speakers(index()))
    for number in numbers:
        tracks, by, apart, cuts = conversation(number)
        for who, turn in work.asked(by, work.seconds(tracks), banned, apart, cuts):
            first, last = basis.clip_range(turn)
            if turn[1] - turn[0] > LONG:
                count["too long"] += 1
            else:
                clips[f"{number}:{who}:{turn[0]}:{turn[1]}"] = tracks[who][first:last]
    np.savez(out / "clips.npz", **clips)
    data.commit()
    return {"clips": len(clips)} | dict(count)


@app.function(image=thinker, **(HOST | {"gpu": "H200", "cpu": 8, "memory": 1024 * 128}))
def hear_job(run_id: str, deadline: float) -> dict:
    """Step 2: the thinker's transcript of every clip: the ids up to the end of its answer, none if it did not end.
    `ids.json` holds what was heard after every batch (`japanese.batched`, halved when the memory does not hold it);
    the clips left at the deadline are not heard."""
    import numpy as np
    import soxr

    began, out = time.time(), Path(BASE, "work", run_id)
    japanese.verify(LOCK, weights=False)
    thinker_, tok, extractor = japanese.load(False)
    loaded = time.time()
    clips = np.load(out / "clips.npz")
    names = sorted(clips.files, key=lambda name: -len(clips[name]))  # the longest first: memory fails early
    found = {}

    def save():
        (out / "ids.json").write_text(json.dumps(found), encoding="utf-8")
        data.commit()

    def write(part):
        waves = [soxr.resample(clips[name], encode.RATE, 16000) for name in part]
        counts, audio = japanese.features(thinker_, extractor, waves)
        prompts = [japanese.asr_prompt(count) for count in counts]
        made = japanese.generate(thinker_, tok, prompts, audio, max_new_tokens=NEW_TOKENS)
        for name, ids in zip(part, made, strict=True):
            found[name] = ids[: ids.index(japanese.END)] if japanese.END in ids else None
        save()
        return made

    try:
        if names:
            japanese.batched(names, write, deadline)
    except TimeoutError:  # the turns of the clips left are lost (`saplex.cloud.basis.convert`)
        pass
    save()
    return {
        "clips": len(found),
        "left": len(names) - len(found),
        "unended": sum(ids is None for ids in found.values()),
        "seconds": {"load": loaded - began, "job": time.time() - began},
    }


@app.function(image=ears, **(HOST | {"gpu": "L4", "cpu": 4, "memory": 1024 * 32, "timeout": 1800}))
def place_job(run_id: str) -> dict:
    """Step 3: `saplex.cloud.basis.place` for every clip, written to `placed.json`: a turn, or why it is not one."""
    import numpy as np

    from saplex.align.aligner import align

    out = Path(BASE, "work", run_id)
    format_diag.verify(LOCK)
    aligner, tok, _ = format_diag.load()
    ids = json.loads((out / "ids.json").read_text(encoding="utf-8"))
    clips = np.load(out / "clips.npz")
    names = sorted(ids, key=lambda name: -len(clips[name]))  # the longest first: memory fails early

    def words(waves, texts):  # in batches that the memory holds, halved when it does not (`japanese.batched`)
        def write(part):
            return align(aligner, [(waves[k], encode.RATE) for k in part], [texts[k] for k in part])

        return japanese.batched(list(range(len(waves))), write, math.inf)[0] if waves else []

    placed = work.place(
        lambda token_ids: tok.decode(token_ids),
        words,
        [ids[name] for name in names],
        [clips[name] for name in names],
        [tuple(float(t) for t in name.split(":")[2:]) for name in names],  # the turn of each clip
        SPEC,
        japanese.vocabulary(),
    )
    (out / "placed.json").write_text(json.dumps(dict(zip(names, placed, strict=True))), encoding="utf-8")
    data.commit()
    return dict(Counter(one if isinstance(one, str) else "placed" for one in placed))


@app.function(image=codec, **(HOST | {"gpu": "L4", "cpu": 4, "memory": 1024 * 32, "timeout": 1800}))
def build_job(run_id: str, numbers: list) -> dict:
    """Step 4: the records of the conversations as a shard, below `records/<run id>/`."""
    import io

    import numpy as np
    import soundfile
    from moshi.models import loaders

    out = Path(BASE, "work", run_id)
    tts_bakeoff.verify(LOCK, (encode.REPO,))
    mimi = loaders.get_mimi(str(volume.snapshot(encode.REPO) / encode.FILE), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    placed = json.loads((out / "placed.json").read_text(encoding="utf-8"))
    tokens, gen, records, stats = japanese.vocabulary(), {"source": "basis-ja", "run": run_id}, [], {}
    held = basis.held_speakers(index())
    if [work.label(who) for who in held] != heldout.load()["basis"]:
        raise ValueError("the held-out speakers of configs/eval/heldout.json are not those of index.json")

    def codes(user, agent):
        waves = encode.encode_many(mimi, [user, agent], "cuda")
        return waves[0], waves[1]

    def pack(user, agent):
        data = io.BytesIO()
        soundfile.write(data, np.stack([user, agent], axis=1), encode.RATE, format="FLAC")
        return data.getvalue()

    for number in numbers:
        tracks, by, apart, cuts = conversation(number)
        heard = {}
        for name, one in placed.items():
            n, who, start, end = name.split(":")
            if int(n) == number:
                heard[int(who), (float(start), float(end))] = one
        made, stats[number] = work.convert(
            number, tracks, by, heard, codes, pack, SPEC, tokens, gen, set(held), apart, cuts
        )
        records += made
    heldout.check(voice for one in records for voice in (one["meta"].agent_voice, one["meta"].user_voice))
    folder = Path(BASE, "records", run_id)
    (folder / "shards").mkdir(parents=True)
    write_shard(records, folder / "shards" / "000000.tar", codes(*encode.tone()))
    (folder / "records.json").write_text(json.dumps(stats), encoding="utf-8")
    data.commit()
    return {"records": len(records), "stats": stats}


@app.local_entrypoint()
def fetch():
    print(fetch_job.remote())


@app.local_entrypoint()
def explore():
    for name, text in explore_job.remote().items():
        print("=====", name)
        print(text if isinstance(text, str) else json.dumps(text, indent=1))


@app.local_entrypoint()
def turns():
    for number, pairs in turns_job.remote().items():
        print(number, pairs)


@app.local_entrypoint()
def convert(numbers: str, minutes: int = 30):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    chosen = sorted({int(n) for n in numbers.split(",")})  # a piece named twice is built once
    print(run_id, clips_job.remote(run_id, chosen))
    deadline = time.time() + 60 * minutes  # of hearing, which starts now
    print(hear_job.with_options(timeout=60 * minutes).remote(run_id, deadline))
    print(place_job.with_options(timeout=60 * minutes).remote(run_id))
    print(build_job.with_options(timeout=60 * minutes).remote(run_id, chosen))
