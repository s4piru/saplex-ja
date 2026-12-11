"""A voice-diverse user side (task M7-A3; docs/spec/03-data-pipeline.md, "User side").

    SAPLEX_TASK=M7-A3 modal run --detach scripts/user_side.py::process --data M2-04/<run id>,M4-01/<run id> --count 50
                                             synthetic records again, the user's channel through a drawn chain
    SAPLEX_TASK=M7-A3 modal run --detach scripts/user_side.py::fetch --speakers 15 --each 5 --utterances 30
                                             recorded clips of Common Voice and ReazonSpeech, to the data volume
    SAPLEX_TASK=M7-A3 modal run --detach scripts/user_side.py::reply --clips <run id of fetch>
                                             the frozen thinker answers the sentence of every clip
    SAPLEX_TASK=M7-A3 modal run --detach scripts/user_side.py::real --scripts <folder> --times 2
                                             records with the clips as the user: single turns and dialogues
    modal run scripts/user_side.py::mix --real <folders> --processed <folders> --plain <folders>
                                             no job: what a training run names in --data

`process` reads the training records of the runs `--data` on the volume of the runs (`--count` of each; 0: all),
puts the user's channel of `audio.flac` through a chain of `saplex.datagen.augment`, encodes it with Mimi again
and writes a new run: `shards/<number of the source>.tar` with the same labels, agent codes and splits, and
`records.json`. Name the runs of one set in a command: a training run reads a folder whole. A second job has
Qwen3-ASR hear the first user utterance of `--sample` records before and after
(`heard.json`): the speech must still be understood.

`fetch` spends one download of Common Voice. It keeps, below `user-side/<run id>/` on the private data volume,
the clips that the recognizer hears as their sentence, cut to their speech, and `clips.json`. `reply` writes a
text run for them (`saplex.datagen.textgen.given`), and `real`, given that run as a folder (`modal volume get
saplex-runs M7-A3/<run id>`), has the agent's voice say the replies, times them as `scripts/tts_bakeoff.py::records`
does (its jobs, included here; a reply whose clip fails its gates is not made again) and composes the records:
`<run id>` holds the single turns (stages 1b, 2, 3a), `<run id>-3b` dialogues of one speaker each, out of the
same exchanges (`--times` cuts of every speaker's exchanges); `--stage 4a,4b` names them `<run id>-4a` and gives a
voice the backchannels of its own recordings that `backchannels.json` of the run of the clips lists, `--draw <k>`
composes them with fresh draws (as `scripts/tts_bakeoff.py::records`). No audio of a recorded clip leaves the data
volume but inside the records, on the volume of the runs. `--again <run>`, with `SAPLEX_SOURCE=<its task>` and the
options of that run, composes the dialogues of that run again with the table as it is now (the response delay of
M7-C1's second arm): no reply is made, heard or timed again, the speakers that the finished sets of `<run>` keep out
of training stay out (`left_out.json`, the copy of `clean`), and the records go to the folder of a new run. `--only
singles` or `--only dialogues` composes that set alone, of a run of its own or composed again.

`mix` prints the folders for `--data` of `scripts/train_thinker.py::train` at the shares of
`configs/data/user_side.toml` (`saplex.datagen.user_side.mix`).
"""

import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import modal
import replay
import tomllib
import tts_bakeoff as bake

from saplex.cloud import commonvoice, japanese, reazon, tts_bakeoff, voice_bank, volume
from saplex.cloud import user_side as builds
from saplex.datagen import augment, encode, shards, textgen, tts, voices
from saplex.datagen import user_side as rules
from saplex.stream import Spec
from saplex.text.cer import cer, normalize
from saplex.text.kana import numerals, to_kana

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
TASK = bake.TASK  # SAPLEX_TASK: the folder of the runs on the volume and the tag of the bill
LOCK = "/root/locks/models.json"
SINGLE = ["1b", "2", "3a"]  # the stages of the single turns of `real`
LATE = {"4a", "4b"}  # the stages whose dialogues of `real` have the backchannels of the voice's own recordings
HEARD = 200  # replies that `hear_job` writes at once

data = modal.Volume.from_name(commonvoice.NAME)
runs = bake.runs


def image(*packages, **env):
    """An image with `packages`, the dictionary of `saplex.text`, and ffmpeg: Opus (libopus), mp3 and FLAC."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .uv_pip_install(*packages, "fugashi==1.5.2", "unidic-lite==1.0.8")
        .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK} | env)
        .add_local_python_source("saplex", "replay", "tts_bakeoff")
        .add_local_file(bake.LOCK, LOCK)
        .add_local_file(CONFIGS / "data" / "timeline.toml", "/root/timeline.toml")
        .add_local_file(CONFIGS / "data" / "user_side.toml", "/root/user_side.toml")
        .add_local_file(CONFIGS / "eval" / "heldout.json", "/configs/eval/heldout.json")  # the leak check
        .add_local_file(CONFIGS / "data" / "left_out.json", "/configs/data/left_out.json")  # `builds.kept_out`
    )


ears = image("qwen-asr==0.0.6", "torch==2.8.0")  # the extra `align`
codec = image("moshi==0.2.13", "torch==2.8.0", "soundfile==0.14.0")  # the extra `moshi`, and FLAC
# The extras `thinker` and `textgen`, as the image of scripts/generate_text.py.
thinker = image(
    "torch==2.8.0",
    "transformers==5.12.1",
    "huggingface_hub==1.14.0",
    "tokenizers==0.22.2",
    "safetensors==0.7.0",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)
app = modal.App("saplex-user-side", tags={"task": TASK})
app.include(bake.app)  # the synthesis, the recognition and the second hearing of the agent's replies
PRIVATE = bake.HOST | {"volumes": bake.HOST["volumes"] | {commonvoice.MOUNT: data}}  # with the recorded clips
SETS = f"{commonvoice.MOUNT}/sets"  # the evaluation sets of recordings, on the private data volume
RECORDED = ("common-voice", "reazonspeech", "jchat", "owner")  # the groups of `saplex.eval.sets` of recordings
# Speakers of dev.tsv and test.tsv of the pinned release, whom no fetch (`builds.speakers`) and no read-out window
# takes: a match with such a set is another speaker's reading of its sentence, counted by `clean`, never left out.
APART = ("common-voice",)
TRAINED = {"2", "3a"}  # the stages that C2 has trained: `clean` counts a match there and changes nothing


def flac(user, agent) -> bytes:
    import numpy as np
    import soundfile

    out = io.BytesIO()
    soundfile.write(out, np.stack([user, agent], axis=1), encode.RATE, format="FLAC")
    return out.getvalue()


def device() -> str:
    """Where the codec runs, once its files on the volume are the pinned ones."""
    import torch

    tts_bakeoff.verify(LOCK, (encode.REPO,))
    return "cuda" if torch.cuda.is_available() else "cpu"


def table(name) -> dict:
    return tomllib.loads(Path(f"/root/{name}.toml").read_text(encoding="utf-8"))


@app.function(image=codec, **bake.HOST)
def process_job(run_id: str, deadline: float, sources: list, count: int, longest: int, seed: int, sample: int) -> dict:
    import soundfile
    import torch
    from moshi.models import loaders

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.check_deadline(deadline)
    where = device()
    mimi = loaders.get_mimi(str(volume.snapshot(encode.REPO) / encode.FILE), device=where)
    mimi.set_num_codebooks(encode.CODEBOOKS)
    cfg = table("user_side")["processed"]

    def unpack(audio):
        samples, _ = soundfile.read(io.BytesIO(audio), dtype="float32")
        return samples[:, 0], samples[:, 1]

    def codes(waves):  # a batch that the GPU does not hold is encoded in halves
        return tts_bakeoff.halving(
            lambda at, size: encode.encode_many(mimi, waves[at : at + size], where), 0, len(waves)
        )

    test, parts = codes(list(encode.tone())), {}
    for number, source in sources:  # a part for each source, which a restart of the run skips once it is done
        volume.check_deadline(deadline)

        def make(numbers, number=number, source=source):
            found = (
                one
                for shard in sorted(Path(volume.RUNS_MOUNT, source, "shards").glob("*.tar"))
                for one in shards.read_shard(shard)
                if one["meta"].split == "train"
            )
            found = (
                sorted(found, key=lambda one: one["meta"].frames)[-longest:]
                if longest
                else islice(found, count or None)
            )
            rows, sampled = [], []
            for one, clips in builds.processed(found, source, seed, cfg, unpack, flac, codes):
                meta = one["meta"]
                rows.append([meta.id, meta.split, meta.user_voice, meta.frames, meta.gen["user_side"]])
                if len(sampled) < sample and len(clips[0]) >= encode.RATE // 2:  # the recognizer takes no shorter one
                    name = f"{number:03d}-{len(sampled):02d}"
                    for kind, clip in zip(("plain", "processed"), clips, strict=True):
                        replay.write_wav(out / "heard" / f"{name}-{kind}.wav", clip)
                    sampled.append([source, meta.id, meta.gen["user_side"], name])
                yield one
            numbers |= {"source": source, "manifest": [row[:3] for row in rows], "frames": [row[3] for row in rows]}
            numbers |= {"chains": [row[4] for row in rows], "sampled": sampled}

        (out / "heard").mkdir(parents=True, exist_ok=True)
        folder = out / f"{number:03d}"
        parts[source] = builds.part(folder / "shards" / "000000.tar", folder / "records.json", make, test)
        runs.commit()
        print(f"{source}: {len(parts[source]['frames'])} records after {time.time() - began:.0f} s", flush=True)
    peak = torch.cuda.max_memory_allocated() if where == "cuda" else 0
    return {"run": run_id, "parts": parts, "seconds": {"job": time.time() - began}, "device": where, "peak": peak}


@app.function(image=ears, **bake.HOST)
def heard_job(run_id: str, deadline: float) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / f"attempt-heard-{begin()}", runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, _, where = tts_bakeoff.load_ears()
    parts = sorted(out.glob("*/records.json"))
    sampled = [row for one in parts for row in json.loads(one.read_text(encoding="utf-8"))["sampled"]]
    texts = {"plain": [], "processed": []}
    for kind, heard in texts.items():
        for at in range(0, len(sampled), 16):
            clips = [out / "heard" / f"{row[3]}-{kind}.wav" for row in sampled[at : at + 16]]
            found = asr.transcribe(audio=[(replay.read_wav(clip), tts.RATE) for clip in clips], language=tts.LANGUAGE)
            heard += [normalize(to_kana(numerals(one.text))) for one in found]
    pairs = list(zip(texts["plain"], texts["processed"], strict=True))
    rows = [[*one[:3], cer([pair])["distance"], len(pair[0])] for one, pair in zip(sampled, pairs, strict=True)]
    result = {"run": run_id, "rows": rows, "seconds": {"job": time.time() - began}} | where
    (out / "heard.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result


@app.function(
    image=ears,
    secrets=[
        modal.Secret.from_name("mdc", required_keys=["MDC_API_KEY"]),
        modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"]),
    ],
    **(bake.HOST | {"volumes": {volume.MOUNT: bake.models, commonvoice.MOUNT: data}}),
)
def fetch_job(
    run_id: str,
    deadline: float,
    speakers: int,
    each: int,
    utterances: int,
    seed: int,
    detail: bool = False,
    archives: int = 1,
) -> dict:
    import numpy as np

    began = time.time()
    out = Path(builds.ROOT, run_id)
    volume.claim(out / "attempt", data.commit)  # before the request that spends a download
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, aligner, where = tts_bakeoff.load_ears()  # before the download: a job that cannot hear spends none
    folder, candidates, counts = Path(tempfile.mkdtemp()), [], {}
    keep = builds.detailed if detail else builds.fits  # stage 1b wants a detail in the sentence

    def wave(blob):
        """The clip `blob` at 24 kHz; nothing of one that does not decode (ReazonSpeech has some)."""
        try:
            raw = augment.ffmpeg(["-i", "-", "-f", "f32le", "-ar", str(encode.RATE), "-ac", "1"], blob)
        except subprocess.CalledProcessError:
            return np.zeros(0, np.float32)
        return np.frombuffer(raw, "<f4")

    if speakers:
        archive = folder / "archive.tar.gz"
        commonvoice.fetch_archive(os.environ["MDC_API_KEY"], archive)
        names = {"validated.tsv", "test.tsv", "dev.tsv", "clip_durations.tsv"}
        tables = {name: commonvoice.rows(blob) for name, blob in commonvoice.read_members(archive, names).items()}
        durations = {row["clip"]: int(row["duration[ms]"]) for row in tables["clip_durations.tsv"]}
        held = tables["test.tsv"] + tables["dev.tsv"]
        rows, counts = builds.speakers(tables["validated.tsv"], held, durations, speakers, each, seed, keep)
        clips = commonvoice.read_members(archive, {row["path"] for row in rows})
        archive.unlink()
        rows = [row for row in rows if row["path"] in clips]
        candidates += [("common-voice", row["voice"], row["sentence"], wave(clips[row["path"]])) for row in rows]
        print(f"Common Voice: {counts}, {len(rows)} clips after {time.time() - began:.0f} s", flush=True)
    if utterances:
        reazon.fetch(reazon.TABLE, folder / "table.tsv", os.environ["HF_TOKEN"])
        with (folder / "table.tsv").open(encoding="utf-8") as lines:
            listed = list(lines)
        if detail:  # the sentences of the whole table, 0 to 115
            every = reazon.sentences(listed, 0, reazon.SHARDS)
            counts["reazonspeech detail sentences"] = sum(map(builds.detailed, every.values()))
            counts["reazonspeech sentences"] = len(every)
        for archive in range(builds.ARCHIVE, builds.ARCHIVE + archives):  # the clips of each archive, in turn
            texts = reazon.sentences(listed, archive, 1)
            labels = builds.utterances(texts, -(-utterances // archives), seed, archive, keep)
            try:
                reazon.fetch(reazon.shard(archive), folder / "shard.tar", os.environ["HF_TOKEN"])
            except (OSError, http.client.HTTPException) as error:  # an archive that does not come is left out
                print(f"ReazonSpeech {archive}: not downloaded ({error!r})", flush=True)
                continue
            found = reazon.clips(folder / "shard.tar", labels)
            candidates += [("reazonspeech", labels[name], texts[name], wave(blob)) for name, blob in found]
            (folder / "shard.tar").unlink()
            print(f"ReazonSpeech {archive}: {len(labels)} clips after {time.time() - began:.0f} s", flush=True)
    low, high = (round(seconds * encode.RATE) for seconds in builds.SECONDS)
    candidates = [one for one in candidates if low <= len(one[3]) <= 2 * high]  # the recognizer takes no short one
    asked = [{"file": str(number), "text": one[2]} for number, one in enumerate(candidates)]
    heard = tts_bakeoff.recognize(folder, deadline, asr, aligner, asked, 16, lambda path: candidates[int(path.name)][3])
    (out / "clips").mkdir()
    rows, kept = builds.gather(candidates, heard, lambda file, clip: replay.write_wav(out / file, clip))
    (out / "clips.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    data.commit()
    seconds = sum(row["speech"][1] - row["speech"][0] for row in rows)
    numbers = {"clips": len(rows), "speech_s": round(seconds, 1), "kept": kept, "common_voice": counts}
    return {"run": run_id, **numbers, "seconds": {"job": time.time() - began}} | where


# The host of scripts/generate_text.py: both models pass through its memory on their way to the GPU.
@app.function(image=thinker, **(PRIVATE | {"gpu": "H200", "cpu": (8, 8), "memory": (1024 * 128, 1024 * 128)}))
def reply_job(run_id: str, deadline: float, persona: str, code: str, clips: str, first: int, count: int) -> dict:
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt", runs.commit)
    volume.check_deadline(deadline)
    rows = json.loads(Path(builds.ROOT, clips, "clips.json").read_text(encoding="utf-8"))[first : first + count]
    (out / "said.json").write_text(json.dumps({"clips": clips, "first": first}), encoding="utf-8")
    said = [row["text"] for row in rows]
    return textgen.run(out, runs.commit, deadline, LOCK, persona, code, 0, 0, False, said=said)


@app.function(image=ears, **bake.HOST)
def hear_job(run_id: str, attempt: str, deadline: float, clips: list, batch: int) -> dict:
    """`saplex.cloud.tts_bakeoff.recognize` in parts of HEARD clips: a part is written when done, and a later
    attempt of the run skips it."""
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / f"attempt-hear-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, aligner, where = tts_bakeoff.load_ears()
    rows = []
    for at in range(0, len(clips), HEARD):
        done = out / "recognition" / f"{at // HEARD:04d}.json"
        if not done.exists():
            part = tts_bakeoff.recognize(out, deadline, asr, aligner, clips[at : at + HEARD], batch, replay.read_wav)
            done.parent.mkdir(exist_ok=True)
            done.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
            runs.commit()
        rows += json.loads(done.read_text(encoding="utf-8"))
    result = {"run": run_id, "seconds": {"job": time.time() - began}, "rows": rows} | where
    (out / "recognition.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return result


@app.function(image=codec, **PRIVATE)
def real_job(
    run_id: str,
    attempt: str,
    deadline: float,
    said: dict,
    rows: list,
    agent: str,
    found: dict,
    heard: dict,
    seen: dict,
    times: int,
    seed: int,
    source: str = "",
    again: str = "",
    stage: tuple = ("3b",),
    draw: int = 0,
    fewest: int = builds.SIZES[0],
    only: str = "",
) -> dict:
    """The records of `real` (see the top of the file); with `source` and `again`, the task and the run whose
    replies are composed again (`real --again`), the dialogues alone, from the replies in that task's folder,
    without the speakers that the finished sets of `again` keep out of training (`builds.kept_apart`); with `only`
    ("singles" or "dialogues") that set alone, of a run of its own or composed again. The dialogues are
    the set `<run>-<first of stage>` of the stages `stage`; for stage 4a or 4b with the backchannels that
    `backchannels.json` of the run of the clips gives the voices, if it has one (`builds.own`); a set's
    `records.json` has `asides`, its records with a backchannel of the user, and `owners`, its voices with clips of
    their own and all its voices. `draw` numbers the composition (`saplex.cloud.records.record`). A dialogue has
    `fewest` to SIZES[1] exchanges (2 for a run of `floor`, FLOOR_SIZES); of a run of `floor` (its clips have
    `end`), a voice's usable exchanges are one dialogue in the order of its clips, its turns in time order (`times`
    does not apply)."""
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / f"attempt-real-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    where = device()
    root = Path(builds.ROOT, said["clips"])
    stored = json.loads((root / "clips.json").read_text(encoding="utf-8"))
    scripts = {}
    for row in sorted(rows, key=lambda row: row["id"]):
        scripts.setdefault(row["id"][:4], []).append(row)
    clips = {number: stored[said["first"] + int(number)] for number in scripts}
    usable, by_voice = [number for number in sorted(scripts) if f"{number}-01" in found], {}
    apart = builds.kept_apart(again) if again else set()
    for number in usable:
        if clips[number]["voice"] not in apart:
            by_voice.setdefault(clips[number]["voice"], []).append(number)

    def stream():
        return encode.streaming(volume.snapshot(encode.REPO) / encode.FILE, where)

    def read(file):  # a recorded clip on the data volume, or a reply below the folder of its run
        return replay.read_wav(
            root / file if file.startswith("clips/") else Path(volume.RUNS_MOUNT, source or TASK, file)
        )

    with stream() as step:
        test = encode.encode(step, *encode.tone())
    gen, results = {"audio": f"{source or TASK}/{again or run_id}", "moshi": "0.2.13", "clips": said["clips"]}, {}
    backs = root / "backchannels.json"
    bank = json.loads(backs.read_text(encoding="utf-8")) if LATE & set(stage) and backs.exists() else None
    kinds, sets = only or ("dialogues" if source else "singles,dialogues"), {}
    if "singles" in kinds:
        sets[""] = ([[number] for number in usable if clips[number]["voice"] not in apart], SINGLE, None)
    if "dialogues" in kinds:
        if all("end" in clips[number] for number in usable):  # `floor`'s clips: a voice is one dialogue, in order
            groups = [numbers for numbers in by_voice.values() if len(numbers) >= fewest]
        else:
            groups = rules.dialogues(by_voice, seed, (fewest, builds.SIZES[1]), times)
        sets[f"-{stage[0]}"] = (groups, stage, bank)
    for suffix, (groups, stage, bank) in sets.items():
        folder, done = Path(f"{builds.RECORDS}/{run_id}{suffix}"), []
        for at in range(0, len(groups), builds.PART):  # parts of PART records: a restart skips the finished ones
            volume.check_deadline(deadline)

            def make(numbers, chunk=groups[at : at + builds.PART], at=at, stage=stage, bank=bank):
                made, dropped, kept, kinds = builds.real(
                    chunk,
                    scripts,
                    clips,
                    agent,
                    found,
                    heard,
                    seen,
                    read,
                    table("timeline"),
                    table("user_side")["real"],
                    Spec.from_first_id(),
                    stream,
                    flac,
                    gen,
                    japanese.vocabulary(),
                    stage,
                    at,
                    bank,
                    draw,
                )
                metas = [one["meta"] for one in made]
                numbers |= {"groups": len(chunk), "dropped": dropped, "kept": kept, "frames": [m.frames for m in metas]}
                numbers |= {
                    "manifest": [[m.id, m.split, m.user_voice] for m in metas],
                    "rights": [m.rights_id for m in metas],
                }
                numbers |= {"chains": {meta.id: meta.gen["user_side"] for meta in metas}, "kinds": kinds}
                numbers["asides"] = sum(any(e["type"] == "user_aizuchi" for e in meta.events) for meta in metas)
                yield from made

            shard = folder / "shards" / f"{at // builds.PART:06d}.tar"
            done.append(builds.part(shard, shard.with_suffix(".json"), make, test))
            data.commit()
        merged = {key: [item for one in done for item in one[key]] for key in ("kept", "frames", "manifest")}
        merged |= {key: sum(one[key] for one in done) for key in ("groups", "back")}
        merged["asides"] = sum(one.get("asides", 0) for one in done)  # a part saved before M7-C8 has no count
        merged |= {key: {k: v for one in done for k, v in one[key].items()} for key in ("dropped", "chains", "kinds")}
        merged |= {"rights": sorted({r for one in done for r in one["rights"]}), "said": said, "draw": draw}
        merged["bytes"] = sum(shard.stat().st_size for shard in (folder / "shards").glob("*.tar"))
        mine = {voice for _, _, voice in merged["manifest"]}  # the voices with backchannels of their own
        merged["owners"] = [sum(bool((bank or {}).get(voice)) for voice in mine), len(mine)]
        folder.mkdir(parents=True, exist_ok=True)  # a set of no group too: `--again` reads what it kept out
        (folder / "records.json").write_text(json.dumps(merged), encoding="utf-8")
        data.commit()
        results[f"{run_id}{suffix}"] = merged
    return {"sets": results, "exchanges": len(usable), "seconds": {"job": time.time() - began}, "device": where}


@app.function(image=codec, **(PRIVATE | {"cpu": bake.CPU, "memory": 1024 * bake.CPU[1], "timeout": 3600}))
def audio_job(folders: list, every: int) -> dict:
    """For each of `folders` (on the volume of the runs, or below /data): its training records, and of every
    `every`-th of them what `saplex.cloud.user_side.kept_audio` finds, as counts."""
    import soundfile

    def unpack(audio):
        samples, rate = soundfile.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        return rate, samples

    found = {}
    for folder in folders:
        counts = {"records": 0, "audio": 0, "read": 0, "rate": 0, "length": 0, "user": 0}
        for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar")):
            for one in shards.read_shard(shard):
                counts["records"] += 1
                counts["audio"] += bool(one["audio"])
                if counts["records"] % every == 1 or every == 1:
                    kept = builds.kept_audio(one, unpack)
                    counts["read"] += 1
                    counts |= {key: counts[key] + kept[key] for key in ("rate", "length", "user")}
        found[folder] = counts
    return found


def recorded_b4() -> dict[str, list[dict]]:
    """The rows of the recorded clips of every build of M7-B4 (its `uses.json` on the volume of the runs), by build."""
    return {
        uses.parent.name: [row for row in json.loads(uses.read_text(encoding="utf-8")) if row["kind"] == "real"]
        for uses in sorted(Path(volume.RUNS_MOUNT, "M7-B4").glob("*/uses.json"))
    }


@app.function(image=codec, **(PRIVATE | {"cpu": 2, "memory": 8 * 1024, "timeout": 1800}))
def clean_job(run_id: str, replies: dict, named: list) -> dict:
    """The leak sweep of `clean`: the records of the training data that may speak a recording that an evaluation
    keeps (`rules.matched`: label, text and seconds of speech), by folder and held set. Held: the recorded clips
    of every build of M7-B4 outside `train` (`recorded_b4`), those of every set of a RECORDED group below SETS but
    its variants (`sets.lengths`, which puts the read of a sealed set on record; `builds.held_of`) and not of APART,
    and the voices of `heldout.voices`. Swept: every set below RECORDS (`builds.leaks`), whose clips the reply run
    that `replies` gives for the run of its first record or for its own run names, else its `records.json` in
    `said`; each `said` must fit the set (`builds.replied_from`), and a given one is then written there
    (ValueError, before anything is written, for a set of neither or of one that does not fit); every folder of
    `named` on the volume of the runs, by the voices of its records of `train`; every head set (`head_data.ROOT`), a
    record of which is out where its source is (`builds.sources`, by the `plan.json` of its run). Counted: the
    recorded clips of `train` of M7-B4 (`1b`) and the read-out windows (`read_windows.ROOT`) that hold a held text,
    by text alone (a window may join several clips: an upper bound); for a set of APART, as "same sentence, other
    speaker", the clips that the sets below RECORDS read, of `1b` and the windows. A folder without `records.json`
    is unfinished. `clean.json` below the run has the counts."""
    from saplex.cloud import head_data, read_windows, real_sets
    from saplex.datagen import heldout
    from saplex.eval import sets
    from saplex.eval.variants import VARIANTS

    held, alike, asked, opened, indexes = {}, {}, [], 0, {}
    for build, rows in recorded_b4().items():
        held[f"M7-B4/{build}"] = builds.clips_of(row for row in rows if row["split"] != "train")
        asked += [row for row in rows if row["split"] == "train"]
    for folder in sorted(Path(SETS).iterdir()):
        if not (folder / "index.json").exists() or folder.name.rsplit("-", 1)[-1] in VARIANTS:
            continue
        index, headers = sets.lengths(folder, f"{TASK}/{run_id}", real_sets.EDGE)
        opened += headers
        if index["group"] in RECORDED:
            indexes[folder.name] = index
    questions = builds.questions(indexes.values())
    for name, index in indexes.items():
        (alike if index["group"] in APART else held)[name] = builds.held_of(index, real_sets.GAP, questions)
    held["heldout.json"] = [(voice, None, None) for voice in sorted(heldout.voices())]

    found, unfinished, said, stored, missing, wrong = {}, [], {}, {}, [], []
    for folder in sorted(Path(builds.RECORDS).iterdir()):
        if not (folder / "records.json").exists():
            unfinished.append(str(folder))
            continue
        made = json.loads((folder / "records.json").read_text(encoding="utf-8"))
        if not made["manifest"]:  # a set of no record: nothing to sweep
            continue
        gen = next(shards.read_shard(min((folder / "shards").glob("*.tar"))))["meta"].gen
        reply = replies.get(gen["audio"].split("/")[-1]) or replies.get(folder.name.split("-")[0])
        told = [*Path(volume.RUNS_MOUNT).glob(f"*/{reply}/said.json")] if reply else []
        one = json.loads(told[0].read_text(encoding="utf-8")) if told else made.get("said")
        if one is None:
            missing.append(folder.name)
            continue
        if one["clips"] not in stored:
            stored[one["clips"]] = json.loads(Path(builds.ROOT, one["clips"], "clips.json").read_text(encoding="utf-8"))
        if not builds.replied_from(made["manifest"], one, gen, stored[one["clips"]]):
            wrong.append(folder.name)
        found[str(folder)], said[str(folder)] = made, one
    if missing:
        raise ValueError(f"no reply run for the sets {', '.join(missing)}: name the one of their run in --replies")
    if wrong:
        raise ValueError(f"the clips named for the sets {', '.join(wrong)} are not theirs: name their reply run")
    places = {}  # the clips of each run of `fetch` that the sets read
    for folder, made in found.items():
        if made.get("said") != said[folder]:
            made["said"] = said[folder]
            Path(folder, "records.json").write_text(json.dumps(made), encoding="utf-8")
            data.commit()
        clips, first = said[folder]["clips"], said[folder]["first"]
        places.setdefault(clips, set()).update(range(first, len(stored[clips])))
        found[folder] = builds.leaks(made["manifest"], held, stored[clips], first)
    voices = set(heldout.voices())
    for folder in (one for one in named if not one.startswith("/")):
        path = Path(volume.RUNS_MOUNT, folder, "records.json")
        if not path.exists():
            unfinished.append(folder)
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))["manifest"]
        found[folder] = {
            "heldout.json": {name for name, split, voice in manifest if split == "train" and voice in voices}
        }
    out = {folder: set().union(*by_set.values()) for folder, by_set in found.items()}
    for folder in sorted(Path(head_data.ROOT).iterdir()):
        plan = [*Path(volume.RUNS_MOUNT).glob(f"*/{folder.name.split('-')[0]}/plan.json")]
        if not (folder / "records.json").exists() or not plan:
            unfinished.append(str(folder))
            continue
        manifest = json.loads((folder / "records.json").read_text(encoding="utf-8"))["manifest"]
        came = builds.sources(manifest, json.loads(plan[0].read_text(encoding="utf-8")))
        found[str(folder)] = {
            "their sources": {name for name, (source, one) in came.items() if one in out.get(source, ())}
        }
    windows = [
        normalize(text)
        for path in Path(read_windows.ROOT).glob("*/*/train.json")
        for text in json.loads(path.read_text(encoding="utf-8"))
    ]

    def read_out(clips):  # the windows that hold a text of `clips`
        texts = {normalize(text) for _, text, _ in clips if text} - {""}
        return sum(any(text in window for text in texts) for window in windows)

    def fetched(clips):  # the clips that the sets read that `matched` finds
        return sum(len(places[run].intersection(rules.matched(builds.clips_of(stored[run]), clips))) for run in places)

    counts = {
        "held": {name: len(clips) for name, clips in held.items()},
        "headers opened": opened,
        "folders": {
            folder: {name: len(ids) for name, ids in by_set.items() if ids} for folder, by_set in found.items()
        },
        "1b": {name: len(rules.matched(builds.clips_of(asked), clips)) for name, clips in held.items()},
        "read windows": {name: read_out(clips) for name, clips in held.items()},
        "same sentence, other speaker": {
            name: {
                "held": len(clips),
                "fetched": fetched(clips),
                "1b": len(rules.matched(builds.clips_of(asked), clips)),
                "read windows": read_out(clips),
            }
            for name, clips in alike.items()
        },
        "unfinished": unfinished,
    }
    Path(volume.RUNS_MOUNT, TASK, run_id).mkdir(parents=True, exist_ok=True)
    Path(volume.RUNS_MOUNT, TASK, run_id, "clean.json").write_text(json.dumps(counts), encoding="utf-8")
    runs.commit()
    found = {folder: {name: sorted(ids) for name, ids in by_set.items() if ids} for folder, by_set in found.items()}
    return {"counts": counts, "found": found}


def scanned(asked) -> dict:
    """What the training records of the dialogues in a folder have of pauses of the user (`asked`: the folder,
    `every`, `decoded`): `turns` of the user and `pauses`, the frames of each pause they have and whether the
    agent's target holds through it (`rules.held`); `quiet`, for every turn of a record with audio, the frames of
    its longest silence (`rules.silences`, on the user's channel of `audio.flac`); and `onsets`, for every `every`-th
    record with audio, how many frames the user's sounds start behind the frame the record names for them
    (`rules.onsets`), by kind of sound, in the audio at 24 kHz and in the 16 kHz audio the streaming ear is given
    (`duplex_data.user_wave`), and for the first `decoded` of those records in the audio that the codec makes of
    the record's codes of the user. `over` has `rules.spoken_over` of the records summed by kind of user voice
    (`designed`, `cv`, `rs`, `jc`), with `records` and `echo`, those with the agent's echo (`gen.echo`)."""
    import numpy as np
    import soundfile
    import torch

    from saplex.train import duplex_data, thinker_data

    folder, every, decoded = asked
    torch.set_num_threads(1)
    pad, mimi = Spec.from_first_id().pad, None
    found = {"records": 0, "turns": 0, "pauses": [], "quiet": [], "over": {}}
    found["onsets"] = {"audio": [], "wave": [], "codes": []}
    for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar")):
        for one in shards.read_shard(shard):
            meta = one["meta"]
            if meta.split != "train":
                continue
            events, label = meta.events, one["label"].tolist()
            found["records"] += 1
            found["turns"] += sum(event["type"] == "user_turn" for event in events)
            found["pauses"] += rules.held(events, label, pad)
            voice = "designed" if meta.user_voice.startswith("u") else meta.user_voice[:2]
            mine = found["over"].setdefault(voice, {})
            for name, value in rules.spoken_over(events, label, Spec.from_first_id().pause).items():
                mine[name] = mine.get(name, [] if isinstance(value, list) else 0) + value
            mine["records"], mine["echo"] = mine.get("records", 0) + 1, mine.get("echo", 0) + ("echo" in meta.gen)
            if not one["audio"]:
                continue
            user = soundfile.read(io.BytesIO(one["audio"]), dtype="float32", always_2d=True)[0][:, 0]
            levels = rules.levels(user)
            turns = [event for event in events if event["type"] == "user_turn"]
            found["quiet"] += [max((b - a for a, b in rules.silences(levels, turn)), default=0) for turn in turns]
            if found["records"] % every == 1 or every == 1:
                found["onsets"]["audio"] += rules.onsets(levels, events)
                heard = rules.levels(duplex_data.user_wave(one), thinker_data.STEP)
                found["onsets"]["wave"] += rules.onsets(heard, events)
                if decoded:
                    from moshi.models import loaders

                    decoded -= 1
                    mimi = mimi or loaders.get_mimi(str(volume.snapshot(encode.REPO) / encode.FILE), device="cpu")
                    mimi.set_num_codebooks(encode.CODEBOOKS)
                    with torch.no_grad():
                        codes = torch.from_numpy(np.ascontiguousarray(one["user_codes"].T)).long()[None]
                        made = mimi.decode(codes)[0, 0].numpy()
                    found["onsets"]["codes"] += rules.onsets(rules.levels(made), events)
    return found


E1_PAUSE_S = (0.64, 2.0)  # s of the pause of an item of the set E1_SET (the owner, 2026-12-10)
EPISODE_MOST = 4  # turns of J-CHAT kept from one dialogue of the corpus, its nearest to an episode (plan v2, C2)
E1_SET = "e1-jchat-dev"  # below /data/sets, where a job of scripts/run_paper.py finds it as /voices/sets
WORDS = "/data/jchat/words"  # on the private data volume: `<split>/<part>.json`, the aligner's words (`words_job`)
SHORT_S = 0.4  # s of a measured silence under which the proof "manifest" must fail (decision 0130)
MANIFEST_MOST = 0.05  # of the sentence ends with such a silence that it may pass, or it proves no end (0130)
HF = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


def jchat_parts(split, parts=0, part_range="") -> list[Path]:
    """The stored J-CHAT parts of `split` that a job reads: for "train" those `<first>:<end>` of `part_range` in
    order, `parts` of them spread over all, or all; for "dev" all held-out dev parts."""
    from saplex.cloud import jchat

    if split != "train":
        return sorted(one.parent for one in Path(jchat.ROOT, "heldout", "dev").glob("*/meta.json"))
    found = jchat.parts(jchat.ROOT)
    if part_range:
        first, end = map(int, part_range.split(":"))
        return found[first:end]
    return japanese.spread(found, parts) if parts else found


def aligned(aligner, waves, texts, deadline) -> list:
    """The aligner's words of `waves` (at encode.RATE) with their `texts`, in batches of 8; a batch the GPU does
    not hold in halves."""
    from saplex.align.aligner import align

    def step(first, size):
        pairs = [(one, encode.RATE) for one in waves[first : first + size]]
        return align(aligner, pairs, texts[first : first + size])

    made = []
    for at in range(0, len(waves), 8):
        volume.check_deadline(deadline)
        made += tts_bakeoff.halving(step, at, min(8, len(waves) - at))
    return made


def part_audio(part):
    """The audio of the stored J-CHAT part `part` at encode.RATE (its windows are at jchat.RATE)."""
    import numpy as np

    arguments = ["-i", str(part / "audio.flac"), "-f", "f32le", "-ar", str(encode.RATE), "-ac", "1"]
    return np.frombuffer(augment.ffmpeg(arguments, None), "<f4")


@app.function(image=ears, **PRIVATE)
def words_job(run_id: str, deadline: float, split: str, part_range: str) -> dict:
    """The aligner's words of every window of the J-CHAT parts of `split` (`jchat_parts`, all of them without
    `part_range`), once, for every cut after it (`cut_job`): WORDS/<split>/<part>.json, {"aligner", "windows"},
    for each window of the part in its order (`meta.json`, `jchat.stored`) its words of `train.json` as
    [word, start, end] in s from the window's first sample, [] for a window without a text. A part stored already
    is passed over; each part is committed when it is written."""
    from saplex.cloud import jchat

    began = time.time()
    volume.claim(Path(volume.RUNS_MOUNT, TASK, run_id, "attempt-words"), runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    _, aligner, where = tts_bakeoff.load_ears()
    done, windows = [], 0
    for part in jchat_parts(split, part_range=part_range):
        out = Path(WORDS, split, f"{part.name}.json")
        if out.exists():
            continue
        texts, spans = jchat.talks(part)[0], jchat.stored(part)
        audio = part_audio(part)
        listed = [k for k, text in enumerate(texts) if normalize(text)]
        waves = [audio[spans[k][0] * 3 // 2 : spans[k][1] * 3 // 2] for k in listed]  # 16 to 24 kHz
        found = aligned(aligner, waves, [texts[k] for k in listed], deadline)
        stored = [[] for _ in texts]
        for k, said in zip(listed, found, strict=True):
            stored[k] = [[word, round(start, 3), round(end, 3)] for word, start, end in said]
        out.parent.mkdir(parents=True, exist_ok=True)
        written = out.with_suffix(".tmp")
        written.write_text(json.dumps({"aligner": tts_bakeoff.ALIGNER, "windows": stored}), encoding="utf-8")
        written.rename(out)
        data.commit()
        done, windows = [*done, part.name], windows + len(listed)
        print(f"{part.name}: {len(listed)} windows after {time.time() - began:.0f} s", flush=True)
    return {
        "run": run_id,
        "split": split,
        "parts": done,
        "windows": windows,
        "seconds": {"job": time.time() - began},
    } | where


CUTTERS = 16  # CPU containers of `cut_job` at once


@app.function(
    image=ears,
    secrets=[HF],
    max_containers=CUTTERS,
    **(PRIVATE | {"cpu": (4, 4), "memory": 1024 * 16, "timeout": 3600}),
)
def cut_job(split: str, name: str, ended: bool) -> dict:
    """The turns with a pause of their own of the J-CHAT part `name` of `split`, on the CPU, from its stored words
    (`words_job`: FileNotFoundError without them, nothing is aligned twice) and the manifest of its archive, read
    again in memory: `rules.cut_turns` (pauses of PAUSE_S, E1_PAUSE_S for dev, behind a filler or a particle; an
    end proved by `rules.end_proof` unless `ended` is False), one diarized speaker over the turn (`jchat.alone`),
    SECONDS of speech. Returns every turn as its voice (that speaker of its dialogue, `rules.talker`), opaque
    labels of its dialogue and show, its wave at encode.RATE (EDGE around its words), its words with the end marks
    of the corpus behind them (`rules.joined`) and its proof;
    and the counts, with the check of the proof "manifest" where the silence is measured: of the sentence ends
    inside a window with a silence under SHORT_S behind them, those that its manifest's test (`rules.unheard`, with
    the diarizer turns) would pass (decision 0130)."""
    from saplex.cloud import jchat

    part = Path(jchat.ROOT, "windows" if split == "train" else "heldout/dev", name)
    stored = json.loads(Path(WORDS, split, f"{name}.json").read_text(encoding="utf-8"))["windows"]
    meta = json.loads((part / "meta.json").read_text(encoding="utf-8"))
    texts, spans, cuts, starts = jchat.talks(part)[0], jchat.stored(part), meta["cuts"], meta["starts"]
    low, high = rules.PAUSE_S if split == "train" else E1_PAUSE_S
    talkers = jchat.manifest(part, os.environ["HF_TOKEN"], tempfile.mkdtemp(), {})
    audio, rate, counts, turns = part_audio(part), encode.RATE, Counter(), []
    labels = {one: hashlib.sha256(one.encode()).hexdigest()[:10] for one in {*cuts, *meta["shows"]}}
    for k, (text, said) in enumerate(zip(texts, stored, strict=True)):
        if not said:
            continue
        said, (first, last), second = [tuple(one) for one in said], spans[k], starts[k]
        wave, (diarized, spoken) = audio[first * 3 // 2 : last * 3 // 2], talkers[cuts[k]]
        following = starts[k + 1] if k + 1 < len(cuts) and cuts[k + 1] == cuts[k] else None
        place = (second, second + (last - first) / jchat.RATE, following)
        loud, places, stops = rules.loudness(wave, rate), rules.placed(said, text), rules.marks(said, text)
        for at, _, _ in rules.pauses(said, loud, low, high):
            counts[f"jchat, pauses, {places[at]}"] += 1
        for at in range(len(said) - 1):  # the check of "manifest" where the window measures the silence
            passes = rules.unheard(spoken, diarized, second + said[at][2])
            if stops[at][0] and said[at + 1][1] - said[at][2] < SHORT_S:
                counts["manifest check, short silences"] += 1
                counts["manifest check, short silences passed"] += passes
            elif stops[at][0] and rules.end_proof(said, at, text, loud) == "quiet":
                counts["manifest check, quiet ends"] += 1
                counts["manifest check, quiet ends passed"] += passes
        for begin, _, end, proof in rules.cut_turns(said, loud, low, high, text, spoken, place, ended, diarized):
            start, stop = said[begin][1], said[end][2]
            who = jchat.alone(diarized, second + start, second + stop)
            if who is None:  # another speaker in it, or none
                counts["jchat, not one speaker"] += 1
            elif builds.SECONDS[0] <= stop - start <= builds.SECONDS[1]:
                piece = wave[max(0, round((start - builds.EDGE) * rate)) : round((stop + builds.EDGE) * rate)]
                words = rules.joined(said, text, begin, end)  # a question's ？ stays (`trailing`, `kind`)
                voice, episode, show = rules.talker(cuts[k], who), labels[cuts[k]], labels[meta["shows"][k]]
                turns.append((voice, episode, show, piece.copy(), words, proof))
                counts[f"jchat, cut, {proof}"] += 1
    return {"turns": turns, "counts": dict(counts)}


@app.function(image=ears, secrets=[HF], **PRIVATE)
def natural_job(
    run_id: str,
    deadline: float,
    split: str,
    clips: list,
    parts: int,
    most: int,
    part_range: str = "",
    stored_as: str = E1_SET,
) -> dict:
    """Turns with a pause of their own in recorded speech (the owner, 2026-12-10; decision 0130): with `split` "train",
    from every window of `parts` training parts of J-CHAT spread over all, or of those of `part_range` (`cut_job`, on
    the CPU, from the stored words of `words_job`: an end with its proof, one diarized speaker; the voice of a turn is
    that speaker of its dialogue, so that its turns make dialogues of one speaker; at most EPISODE_MOST turns of one
    dialogue of the corpus) and from the clips of the runs `clips` of `fetch` (one speaker each: every pause of PAUSE_S,
    none longer; the proof "clip"), as the clips of a run of `fetch` for `reply` and `real`: below `user-side/<run
    id>/`, `clips.json` with each turn's `pause`, `place` and `proof`. Where its check fails (MANIFEST_MOST), "manifest"
    proves no end: such a turn is dropped (in dev, kept with no proof). Leaves out a clip that a build of M7-B4 holds
    outside `train` (`recorded_b4`; `rules.matched`: label, text and seconds of speech, so a recording fetched again
    too), not its speaker's other clips (the owner, 2026-12-10); `clean` sweeps the rest. With `split` "dev" (no
    `clips`), the stored set `stored_as` (E1_SET, or a new name: a set is written once, FileExistsError before the
    hearing) of at most `most` items from the held-out dev parts of J-CHAT, pauses of E1_PAUSE_S, no end required (each
    clip names its proof). A cut turn is heard again (Qwen3-ASR, kana CER up to GATE against the corpus's words) and
    timed again in its clip; its pause must hold."""
    from saplex.eval import sets

    if split != "train" and (clips or part_range):
        raise ValueError("the clips of `fetch` and a part range are for `--split train` alone: dev is J-CHAT's dev")
    stored_set = Path(commonvoice.MOUNT, "sets", stored_as)
    if split == "dev" and stored_set.exists():  # C1's arms read the set they began with (the lead, 2026-12-10)
        raise FileExistsError(f"{stored_set} is written once: name a new set")
    began = time.time()
    volume.claim(Path(volume.RUNS_MOUNT, TASK, run_id, "attempt-natural"), runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, aligner, where = tts_bakeoff.load_ears()
    low, high = rules.PAUSE_S if split == "train" else E1_PAUSE_S
    rate, counts = encode.RATE, Counter()

    def count(*key):
        counts[", ".join(key)] += 1

    # J-CHAT: the turns that `cut_job` cuts out of every part on the CPU
    chosen = [part.name for part in jchat_parts(split, parts, part_range)]
    cut, origin = [], {}  # (source, voice, wave, text, proof) of every turn cut at a pause; a voice's dialogue, show
    for result in cut_job.starmap([(split, name, split == "train") for name in chosen]):
        counts.update(result["counts"])
        for voice, episode, show, wave, text, proof in result["turns"]:
            origin[voice] = (episode, show)
            cut.append(("jchat", voice, wave, text, proof))
    checked = counts["manifest check, short silences"]
    passed = counts["manifest check, short silences passed"] / max(1, checked)
    if passed > MANIFEST_MOST:  # the manifest does not see short silences: it proves no end; E1 needs none
        counts["jchat, manifest dropped" if split == "train" else "jchat, manifest unproved"] += sum(
            one[4] == "manifest" for one in cut
        )
        if split == "train":
            cut = [one for one in cut if one[4] != "manifest"]
        else:  # the dev set of E1 keeps the turn, with no proof of its end
            cut = [(*one[:4], None) if one[4] == "manifest" else one for one in cut]
    print(f"{len(chosen)} parts, {len(cut)} turns cut after {time.time() - began:.0f} s", flush=True)

    # the clips of `fetch`: whole clips of one speaker; none that a build of M7-B4 holds, also fetched again
    held = builds.clips_of(row for rows in recorded_b4().values() for row in rows if row["split"] != "train")
    stored = []
    for name in clips:
        root = f"{builds.ROOT}/{name}"
        listed = json.loads(Path(root, "clips.json").read_text(encoding="utf-8"))
        out = set(rules.matched(builds.clips_of(listed), held))
        for at in sorted(out):
            count(listed[at]["source"], "held by M7-B4")
        stored += [(root, row) for at, row in enumerate(listed) if at not in out]
    waves = [replay.read_wav(Path(root, row["file"])) for root, row in stored]
    words = aligned(aligner, waves, [row["text"] for _, row in stored], deadline)

    # every cut turn is heard and timed again in its clip; a clip of `fetch` is timed in itself already
    heard = tts_bakeoff.recognize(
        Path(tempfile.mkdtemp()),
        deadline,
        asr,
        aligner,
        [{"file": str(k), "text": one[3]} for k, one in enumerate(cut)],
        8,
        lambda path: cut[int(path.name)][2],
    )
    kept = []
    for (source, voice, wave, text, proof), one in zip(cut, heard, strict=True):
        want, got = (normalize(to_kana(numerals(t))) for t in (text, one["heard"]))
        if not want or cer([(want, got)])["distance"] > builds.GATE * len(want):
            count(source, "not heard")
            continue
        kept.append((source, voice, wave, text, [tuple(word) for word in one["words"]], proof))
    for (_, row), wave, said in zip(stored, waves, words, strict=True):
        kept.append((row["source"], row["voice"], wave, row["text"], said, "clip"))  # a whole clip ends
    turns, taken = [], Counter()
    for source, voice, wave, text, said, proof in kept:
        cut_out = proof != "clip"
        loud, gaps = rules.loudness(wave, rate), [b[1] - a[2] for a, b in zip(said, said[1:], strict=False)]
        places = rules.placed(said, text)
        found = [one for one in rules.pauses(said, loud, low, high) if not cut_out or places[one[0]] != "elsewhere"]
        if not cut_out:
            for at, _, _ in found:
                count(source, "pauses", places[at])
        if not found or max(gaps) > high:
            continue
        at, first, last = max(found, key=lambda one: one[2] - one[1])
        if not said[0][1] < first < last < said[-1][2]:  # a word of no length at an edge: no pause inside
            continue
        episode = origin.get(voice, (None,))[0]
        if episode is not None and taken[episode] >= EPISODE_MOST:
            count(source, "episode cap")
            continue
        taken[episode] += 1
        turns.append((source, voice, wave, text, [said[0][1], said[-1][2]], [first, last], places[at], proof))
        count(source, "kept", places[at])
    print(f"{len(turns)} turns with a pause after {time.time() - began:.0f} s", flush=True)

    if split == "dev":  # the set: one turn of a dialogue after another, as many dialogues as there are
        by_talk = {}
        for one in turns:
            by_talk.setdefault(one[1], []).append(one)
        order = [
            group[k]
            for k in range(max(map(len, by_talk.values()), default=0))
            for group in by_talk.values()
            if k < len(group)
        ]
        items, waves = [], {}
        for number, (_, voice, wave, text, speech, pause, place, proof) in enumerate(order[:most]):
            name = f"e1j-{number:03d}"
            first = max(0, round((speech[0] - builds.EDGE) * rate))
            clip = {"file": f"clips/{name}-0.wav", "text": text, "role": "statement", "place": place, "proof": proof}
            clip |= {
                "speech": [round(t - first / rate, 3) for t in speech],
                "pause": [round(t - first / rate, 3) for t in pause],
            }
            waves[clip["file"]] = augment.levelled(wave[first : round((speech[1] + builds.EDGE) * rate)], builds.LEVEL)
            items.append({"id": name, "voice": name, "dialogue": voice, "clips": [clip], "checks": []})
        index = {"name": stored_as, "kind": "e1", "group": "jchat", "split": "dev", "variant": "plain"}
        index["items"] = items
        index["note"] = "turns of the held-out dev parts of J-CHAT with a pause of their own; an end's `proof` or none"
        sets.write(stored_set, index, waves)
    else:
        out = Path(builds.ROOT, run_id)
        (out / "clips").mkdir(parents=True)
        listed = []
        for source, voice, wave, text, speech, pause, place, proof in turns:
            first = max(0, round((speech[0] - builds.EDGE) * rate))
            file = f"clips/{len(listed):06d}.wav"
            replay.write_wav(
                out / file, augment.levelled(wave[first : round((speech[1] + builds.EDGE) * rate)], builds.LEVEL)
            )
            row = {"file": file, "source": source, "voice": voice, "text": text, "place": place, "proof": proof}
            row |= {
                "speech": [round(t - first / rate, 3) for t in speech],
                "pause": [round(t - first / rate, 3) for t in pause],
            }
            listed.append(row)
        (out / "clips.json").write_text(json.dumps(listed, ensure_ascii=False), encoding="utf-8")
    data.commit()
    lengths = [pause[1] - pause[0] for *_, pause, _, _ in turns]
    voices = Counter(voice for source, voice, *_ in turns if source == "jchat")
    by_show = Counter(origin[voice][1] for voice in voices.elements())
    spread = {  # how many voices, dialogues of the corpus and shows give 1, 2, ... turns; the largest shares of a show
        "voices": dict(sorted(Counter(voices.values()).items())),
        "dialogues": dict(sorted(Counter(n for one, n in taken.items() if one is not None).items())),
        "shows": len(by_show),
        "largest show shares": [round(n / max(1, voices.total()), 3) for _, n in by_show.most_common(3)],
    }
    edges = (0.4, 0.6, 0.8, 1.0, 1.5, 2.51)
    bins = {f"{a}-{b} s": sum(a <= x < b for x in lengths) for a, b in zip(edges, edges[1:], strict=False)}
    return {
        "run": run_id,
        "split": split,
        "turns": len(turns),
        "counts": counts,
        "lengths": bins,
        "jchat": spread,
        "manifest check": {"short silences": checked, "passed": round(passed, 3), "used": passed <= MANIFEST_MOST},
        "proofs": dict(Counter(turn[-1] for turn in turns)),
        "seconds": {"job": time.time() - began},
    } | where


E5_SET = "e5-jchat-dev"  # below /data/backchannels (not /data/sets: no index.json): acknowledgements of the
# speakers of J-CHAT's dev parts, each its own
DRAWN = 2  # times SHOW_TURNS that `floor_cut_job` draws of a part for `floor_job` to hear until the show is full
FLOOR_SIZES = (2, 6)  # exchanges of a dialogue of `floor` (decision 0131; every other source has builds.SIZES)
RULER = 4.0  # s of a diarizer turn inside which a control word of the ruler lies, at the least
CONTROL = (0.3, 1.2)  # s of a control word of the ruler
REFERENCE = 10.0  # s of a voice's speech that the ruler hears as the voice, at the most
SHORTEST = 0.1  # s of a stretch that the ruler hears at the least: the encoder's mel needs frames


def unused_pause(said, loud, text, first, last, taken) -> str | None:
    """None if the turn of the words `first` to `last` of `said` (stored words of a window with the levels `loud`
    and the text `text`) is one that `floor --paused` takes, else why not: its text, punctuation, spaces and `_`
    aside (an aligner drops them), is in or holds one of `taken` (the voice's texts of turns that earlier runs took,
    so stripped), or no pause of PAUSE_S behind a filler or a particle lies between these words."""
    said_text = rules.excerpt(said, text, first, last)
    bare = re.sub(r"[\W_]", "", said_text)
    if any(bare in one or one in bare for one in taken):
        return "turns taken before"
    words = said[first : last + 1]
    places = rules.placed(words, said_text)
    if not any(places[at] != "elsewhere" for at, _, _ in rules.pauses(words, loud, *rules.PAUSE_S)):
        return "turns without a pause"
    return None


def piece(wave, said, first, last, rate):
    """The samples of the words `first` to `last` of `said` (the aligner's words of `wave`), with EDGE s around
    them, or half the silence to the word beside them where that is less."""
    before = min(builds.EDGE, (said[first][1] - said[first - 1][2]) / 2 if first else said[first][1])
    after = min(builds.EDGE, (said[last + 1][1] - said[last][2]) / 2) if last + 1 < len(said) else builds.EDGE
    return wave[max(0, round((said[first][1] - before) * rate)) : round((said[last][2] + after) * rate)].copy()


def apart(spans, away) -> list:
    """The stretches of one voice's speech of `spans` ((first, last) samples at 16 kHz, in order) that do not
    touch `away`, joined where less than BREAK lies between two, the longest first and REFERENCE s in all at the
    most: what the ruler hears as the voice."""
    from saplex.cloud import jchat

    joined = []
    for first, last in (span for span in spans if span[1] <= away[0] or span[0] >= away[1]):
        if joined and first - joined[-1][1] < rules.BREAK * jchat.RATE:
            joined[-1] = (joined[-1][0], last)
        else:
            joined.append((first, last))
    kept, total = [], 0
    for first, last in sorted(joined, key=lambda span: span[0] - span[1]):
        if total < REFERENCE * jchat.RATE:
            kept.append([first, last])
            total += last - first
    return sorted(kept)


@app.function(
    image=ears,
    secrets=[HF],
    max_containers=CUTTERS,
    **(PRIVATE | {"cpu": (4, 4), "memory": 1024 * 16, "timeout": 3600}),
)
def floor_cut_job(split: str, name: str, items: list, keep: bool = True, taken: dict | None = None) -> dict:
    """The dialogues, of one voice each, of the J-CHAT part `name` of `split` for `floor` (decision 0131), on the CPU,
    from its stored words (`words_job`) and the manifest of its archive read again in memory (its diarizer turns, whose
    labels become `rules.talker`). A dialogue of the corpus whose id a held-out part has, or another part of `split`
    (the same ids are in both subsets; a run of a part of them is as another), is passed over (the counts are kept); in
    the others with a voice of FLOOR_SIZES[0] (with `taken`, one) diarizer turns of SECONDS[0] or more, the turns of
    each voice where the floor passes (`rules.floor_turns`: from a sentence's start to a sentence with a proof, "floor"
    or "quiet"; a window begins a sentence if the stored window of its dialogue before it, or the dialogue's start, lies
    less than `jchat.SHORT` before it and its text ends a sentence) that no diarizer turn of another voice overlaps
    (`jchat.alone`); `rules.taken` takes every voice of each dialogue with FLOOR_SIZES turns, DRAWN x SHOW_TURNS in the
    part (a part has one show), in its order. A turn's text is the corpus's with its punctuation (`rules.excerpt`). The
    acknowledgements of the user items `items` (`rules.acknowledgements`) outside the turns (those that `taken` leaves
    out too), each with an entry of the ruler (`ruler_job`): the part's folder below the J-CHAT root, its stretch, the
    voice's other speech, the other speaker's, and a control word of the voice. With `split` "dev", every
    acknowledgement and no turn. Returns the drawn dialogues (voice, turns of (wave, text, proof)), the acknowledgements
    (voice, item, wave, entry) and counts; without `keep`, the counts alone. With `taken` (voice: the texts of its
    turns in earlier runs, `floor --paused`), only the turns that `unused_pause` passes, and a voice with one of them
    or more gives a dialogue."""
    import random

    from saplex.cloud import jchat

    root, rate, counts = Path(jchat.ROOT), encode.RATE, Counter()
    if split == "train":  # `jchat.parts` refuses a held-out part
        part, every = jchat.parts(root, [name])[0], jchat.parts(root)
    else:
        part, every = root / "heldout" / "dev" / name, [one.parent for one in root.glob("heldout/dev/*/meta.json")]
    metas = {one.name: json.loads((one / "meta.json").read_text(encoding="utf-8")) for one in every}
    meta = metas[name]
    stored = json.loads(Path(WORDS, split, f"{name}.json").read_text(encoding="utf-8"))["windows"]
    texts, spans, cuts, starts = jchat.talks(part)[0], jchat.stored(part), meta["cuts"], meta["starts"]
    twice = Counter(cut for one in metas.values() for cut in set(one["cuts"]))  # the parts of the split with each id
    held = set()
    if split == "train":
        held = {cut for one in root.glob("heldout/*/*/meta.json") for cut in json.loads(one.read_text("utf-8"))["cuts"]}
    diarized = jchat.manifest(part, os.environ["HF_TOKEN"], tempfile.mkdtemp(), {})  # (turns, starts of speech)

    def enough(cut):
        long = Counter(label for a, b, label in diarized.get(cut, ([], []))[0] if b - a >= builds.SECONDS[0])
        return max(long.values(), default=0) >= (FLOOR_SIZES[0] if taken is None else 1)

    eligible = {cut for cut in cuts if cut not in held and twice[cut] == 1 and (split != "train" or enough(cut))}
    counts.update({"cuts": len(set(cuts)), "held cuts": len(set(cuts) & held), "cuts eligible": len(eligible)})
    counts["cuts in two parts"] = sum(twice[cut] > 1 for cut in set(cuts))
    audio = part_audio(part)
    by_cut, found, spoken_by, windows = {}, [], {}, {}  # spoken_by: every word of each voice of a dialogue
    within = set()  # the words of every turn of one speaker, `--paused` leaving it out too: a nod in one is part of it
    for k, (text, said, (first, last), cut, second) in enumerate(zip(texts, stored, spans, cuts, starts, strict=True)):
        if cut not in eligible or not said:
            continue
        before = k > 0 and cuts[k - 1] == cut  # the stored window of its dialogue before it (its start, if none)
        stop = starts[k - 1] + (spans[k - 1][1] - spans[k - 1][0]) / jchat.RATE if before else 0.0
        ended = not before or re.search(f"[{rules.STOPS}]\\W*$", texts[k - 1])  # its text ends a sentence
        opened = bool(ended) and second - stop < jchat.SHORT  # nearer than a window: no window was dropped between
        said, turns = [tuple(one) for one in said], diarized.get(cut, ([], []))[0]
        wave = audio[first * 3 // 2 : last * 3 // 2]  # 16 to 24 kHz
        diarizer = [(a, b, rules.talker(cut, label)) for a, b, label in turns]
        voices, loud = rules.speakers_of(said, diarizer, second), rules.loudness(wave, rate)
        windows[k] = (wave, said, text)
        counts["windows"] += 1
        for a, b, end in rules.floor_turns(said, loud, voices, text, builds.SECONDS, opened):
            if jchat.alone(diarizer, second + said[a][1], second + said[b][2]) != voices[a]:
                counts["turns not one speaker"] += 1  # another voice's diarizer turn inside its span
                continue
            within.update((k, at) for at in range(a, b + 1))
            if taken is not None and (why := unused_pause(said, loud, text, a, b, taken.get(voices[a], []))):
                counts[why] += 1
                continue
            by_cut.setdefault(cut, {}).setdefault(voices[a], []).append((k, a, b, end))
            counts[f"turns, {end}"] += 1
        found += [
            (cut, k, a, b, item, voices[a], voices[a - 1])
            for a, b, item in rules.acknowledgements(said, loud, voices, items)
        ]
        for word, voice in zip(said, voices, strict=True):
            middle = second + (word[1] + word[2]) / 2
            inside = any(a <= middle < b and b - a >= RULER for a, b, one in diarizer if one == voice)
            span = (first + round(word[1] * jchat.RATE), first + round(word[2] * jchat.RATE))
            spoken_by.setdefault(cut, []).append((voice, span, inside, word[2] - word[1]))
    counts["voices with 2 turns"] = sum(len(t) >= FLOOR_SIZES[0] for v in by_cut.values() for t in v.values())
    counts["acknowledgements inside a turn"] = sum((nod[1], nod[2]) in within for nod in found)
    found = [nod for nod in found if (nod[1], nod[2]) not in within]  # an acknowledgement that begins a turn is in it
    owned, room = {nod[5] for nod in found}, DRAWN * rules.SHOW_TURNS
    sizes = FLOOR_SIZES if taken is None else (1, FLOOR_SIZES[1])
    picked = rules.taken(by_cut, 0, sizes, owned, room) if split == "train" else []
    counts.update({"cuts drawn": len({cut for cut, _, _ in picked}), "dialogues drawn": len(picked)})
    counts["turns drawn"] = sum(len(turns) for _, _, turns in picked)
    counts["acknowledgement candidates"] = len(found)
    if not keep:
        return {"dialogues": [], "nods": [], "counts": dict(counts)}
    drawn = [
        (
            voice,
            [(piece(*windows[k][:2], a, b, rate), rules.excerpt(*windows[k][1:], a, b), end) for k, a, b, end in turns],
        )
        for _, voice, turns in picked
    ]
    nods = []
    for cut, k, a, b, item, voice, other in found:
        wave, said, _ = windows[k]
        first = spans[k][0]
        span = (first + round(said[a][1] * jchat.RATE), first + round(said[b][2] * jchat.RATE))
        own = [one[1] for one in spoken_by[cut] if one[0] == voice]
        itself, others = apart(own, span), apart([one[1] for one in spoken_by[cut] if one[0] == other], span)
        entry = {"part": str(part.relative_to(root)), "clip": [[list(span)], itself, others]}
        entry = entry if itself and others else None
        controls = [
            one[1]
            for one in spoken_by[cut]
            if one[0] == voice and one[2] and CONTROL[0] <= one[3] <= CONTROL[1] and not span[0] <= one[1][0] < span[1]
        ]
        if entry and controls:  # a word of the same voice that the diarizer is sure of, against the same speech
            control = random.Random(f"{cut}:{voice}:{span[0]}").choice(controls)
            entry["control"] = [[list(control)], apart(own, control), others]
        nods.append((voice, item, piece(wave, said, a, b, rate), entry))
    return {"dialogues": drawn, "nods": nods, "counts": dict(counts)}


@app.function(image=ears, **PRIVATE)
def floor_job(run_id: str, deadline: float, split: str, names: list, items: list, taken: dict | None = None) -> dict:
    """`floor`: the parts `names` of `split` cut on the CPU (`floor_cut_job`, side by side), and each part heard on
    the GPU as its cut comes. Its drawn dialogues are heard in batches, each batch as many turns as the show still
    has room for (SHOW_TURNS, counted in turns kept), until less than FLOOR_SIZES[0] is left: a turn is heard if
    Qwen3-ASR hears its text (kana CER up to GATE); a voice with FLOOR_SIZES[0] turns so heard is kept, each turn
    with its longest pause of PAUSE_S behind a filler or a particle if it has one. An acknowledgement is kept if
    Qwen3-ASR hears its item, for training only of a voice kept. For training, below `user-side/<run id>/` as the
    clips of a run of `fetch` (`clips.json`, each turn with its part, its proof `end` and its pause), the
    acknowledgements as `clips/bc/` and `backchannels.json` (`{voice: [[item, file]]}`); for dev the
    acknowledgements alone as the
    folder E5_SET below `backchannels/`. Both files are written again after every part; a part that might not end
    before the deadline is not begun (counted), so the run ends with what it did. Every hearing goes longest first:
    its first batch is its worst. On the volume of the runs, `ruler.json` (stretches of audio and the folder of
    their part below the J-CHAT root, no voice) and `result.json` (counts). With `taken` (`floor --paused`), the
    turns of `floor_cut_job` with `taken`, a voice with one heard turn is kept, and a turn is kept only if the
    recognizer's words have such a pause too, inside them and with no gap over PAUSE_S[1], as `natural` takes one
    (counted where not); the show counts the turns kept."""
    began, longest = time.time(), 0.0
    volume.claim(Path(volume.RUNS_MOUNT, TASK, run_id, "attempt-floor"), runs.commit)
    volume.check_deadline(deadline)
    out = Path(builds.ROOT, run_id) if split == "train" else Path(commonvoice.MOUNT, "backchannels", E5_SET)
    if out.exists():
        raise FileExistsError(f"{out} is written once")
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, aligner, where = tts_bakeoff.load_ears()
    rate, counts, listed, bank, ruler, used = encode.RATE, Counter(), [], {}, [], []
    (out / "clips" / "bc").mkdir(parents=True)

    def hear(waves, texts) -> list:  # the rows of `tts_bakeoff.recognize`, in the order of `waves`
        order = sorted(range(len(waves)), key=lambda k: -len(waves[k]))
        asked = [{"file": str(k), "text": texts[k]} for k in order]
        rows = tts_bakeoff.recognize(
            Path(tempfile.mkdtemp()), deadline, asr, aligner, asked, 8, lambda path: waves[int(path.name)]
        )
        return [row for _, row in sorted(zip(order, rows, strict=True), key=lambda one: one[0])]

    def heard(text, row):
        want, got = (normalize(to_kana(numerals(one))) for one in (text, row["heard"]))
        return bool(want) and cer([(want, got)])["distance"] <= builds.GATE * len(want)

    def keep(voice, wave, text, end, row, name):  # a turn heard: its clip and its row of `clips.json`
        said, loud = [tuple(word) for word in row["words"]], rules.loudness(wave, rate)
        places = rules.placed(said, text)
        paused = [one for one in rules.pauses(said, loud, *rules.PAUSE_S) if places[one[0]] != "elsewhere"]
        first = max(0, round((said[0][1] - builds.EDGE) * rate))
        kept = {"file": f"clips/{len(listed):06d}.wav", "source": "jchat", "voice": voice, "part": name}
        kept |= {"text": text, "end": end}
        kept["speech"] = [round(said[0][1] - first / rate, 3), round(said[-1][2] - first / rate, 3)]
        if taken is not None:  # `--paused`: the recognizer's words have the pause too, as `natural` takes one
            longest = max(paused, key=lambda one: one[2] - one[1], default=(0, 0.0, 0.0))
            gaps = [b[1] - a[2] for a, b in zip(said, said[1:], strict=False)]
            if not paused or max(gaps) > rules.PAUSE_S[1] or not said[0][1] < longest[1] < longest[2] < said[-1][2]:
                counts["turns heard without a pause"] += 1
                return False
        if paused:
            k, a, b = max(paused, key=lambda one: one[2] - one[1])
            kept |= {"pause": [round(a - first / rate, 3), round(b - first / rate, 3)], "place": places[k]}
        clip = wave[first : round((said[-1][2] + builds.EDGE) * rate)]
        replay.write_wav(out / kept["file"], augment.levelled(clip, builds.LEVEL))
        listed.append(kept)
        return True

    fewest = FLOOR_SIZES[0] if taken is None else 1  # `--paused`: a voice with one turn is a dialogue
    cuts = floor_cut_job.starmap([(split, one, items, True, taken) for one in names])
    for name, result in zip(names, cuts, strict=True):
        if time.time() + 1.5 * longest + 300 > deadline:  # what is done is written: no part is begun that cannot end
            counts["parts left for the time"] += 1
            continue
        started = time.time()
        counts.update(result["counts"])
        queue, kept_voices, room = list(result["dialogues"]), set(), rules.SHOW_TURNS
        while queue and room >= fewest:
            batch, left = [], room
            while queue and left >= fewest:
                voice, turns = queue.pop(0)
                batch.append((voice, turns[:left]))
                left -= len(batch[-1][1])
            drawn = [(voice, *turn) for voice, turns in batch for turn in turns]
            counts.update({"dialogues taken": len(batch), "turns taken": len(drawn)})
            mine = {}  # the turns of each voice drawn that Qwen3-ASR hears: the show counts these alone
            for (voice, wave, text, end), row in zip(
                drawn, hear([one[1] for one in drawn], [one[2] for one in drawn]), strict=True
            ):
                if heard(text, row):
                    mine.setdefault(voice, []).append((voice, wave, text, end, row))
                else:
                    counts["turns not heard"] += 1
            for voice, heard_turns in mine.items():
                if len(heard_turns) < fewest:  # too few for a dialogue of `real`: not kept, not counted
                    counts["turns of voices under 2 heard"] += len(heard_turns)
                    continue
                for turn in heard_turns:  # the show counts the turns kept
                    if keep(*turn, name):
                        room -= 1
                        kept_voices.add(voice)
        used.append(rules.SHOW_TURNS - room)
        nods = result["nods"]
        for (voice, item, wave, entry), row in zip(
            nods, hear([one[2] for one in nods], [one[1] for one in nods]), strict=True
        ):
            if not heard(item, row):
                counts["acknowledgements not heard"] += 1
                continue
            counts["acknowledgements heard"] += 1
            ruler += [entry] if entry else []
            if split != "train" or voice in kept_voices:
                file = f"clips/bc/{sum(map(len, bank.values())):06d}.wav"
                replay.write_wav(out / file, augment.levelled(wave, builds.LEVEL))
                bank.setdefault(voice, []).append([item, file])
        if split == "train":
            (out / "clips.json").write_text(json.dumps(listed, ensure_ascii=False), encoding="utf-8")
        (out / "backchannels.json").write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
        data.commit()
        longest = max(longest, time.time() - started)
        print(
            f"{name}: {len(listed)} turns, {len(bank)} voices with acknowledgements after {time.time() - began:.0f} s",
            flush=True,
        )
    voices = {row["voice"] for row in listed}
    counts.update(
        {"turns kept": len(listed), "voices": len(voices), "acknowledgements kept": sum(map(len, bank.values()))}
    )
    counts.update({"voices with an acknowledgement": len(bank), "voices covered": len(voices & set(bank))})
    counts.update({"paused turns": sum("pause" in row for row in listed)})
    counts["trailing turns"] = sum(rules.trailing(row["text"]) for row in listed)
    counts["speech_s"] = round(sum(row["speech"][1] - row["speech"][0] for row in listed), 1)
    made = Path(volume.RUNS_MOUNT, TASK, run_id)
    (made / "ruler.json").write_text(json.dumps(ruler), encoding="utf-8")
    result = {
        "run": run_id,
        "split": split,
        "parts": len(names),
        "counts": dict(counts) | {"turns per show": sorted(used, reverse=True)},
        "seconds": {"job": time.time() - began},
    }
    (made / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result | where


voiceprint = image("qwen-tts==0.1.1", "torch==2.8.0", "torchaudio==2.8.0")  # the extra `tts`


@app.function(image=voiceprint, **PRIVATE)
def ruler_job(deadline: float, names: list) -> dict:
    """Whether the diarizer gives a J-CHAT acknowledgement to its speaker (decision 0129): of the entries of
    `ruler.json` of the runs `names` of `floor`, how many clips the speaker encoder of Qwen3-TTS Base hears
    closer to the other speaker's speech of the dialogue than to their own voice's other speech, and the same of
    the control word paired with each (a word of 0.3-1.2 s inside a turn of 4 s or more of the same voice). The
    encoder is a ruler: its embeddings stay in memory, no embedding and no score is stored or returned, nothing
    goes to a synthesis. Returns counts and `excess`, the share of clips heard closer to the other speaker less
    that of the controls."""
    from collections import Counter

    import numpy as np

    from saplex.cloud import jchat

    began = time.time()
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.BASE,))
    base = tts.load(volume.snapshot(tts_bakeoff.BASE))
    entries = [
        one
        for name in names
        for one in json.loads(Path(volume.RUNS_MOUNT, TASK, name, "ruler.json").read_text(encoding="utf-8"))
    ]
    counts = Counter()
    for part in sorted({one["part"] for one in entries}):
        arguments = ["-i", str(Path(jchat.ROOT, part, "audio.flac")), "-f", "f32le", "-ar", "24000"]  # part: its folder
        audio = np.frombuffer(augment.ffmpeg([*arguments, "-ac", "1"], None), "<f4")

        def wave(spans, audio=audio):  # the stretches (samples at 16 kHz) one after the other, at 24 kHz
            return np.concatenate([audio[a * 3 // 2 : b * 3 // 2] for a, b in spans])

        def voice(made):  # one embedding of a wave
            made = tts.embedding(base, made).ravel()
            return made / np.linalg.norm(made)

        for one in (one for one in entries if one["part"] == part):
            volume.check_deadline(deadline)
            for kind in ("clip", "control"):
                if kind in one and all(one[kind]):
                    waves = [wave(spans) for spans in one[kind]]
                    if min(map(len, waves)) < SHORTEST * 24000:  # a word the aligner gave no length: not heard
                        counts[kind + "s too short"] += 1
                        continue
                    clip, own, other = map(voice, waves)
                    counts[kind + "s"] += 1
                    counts[kind + "s closer to the other"] += float(clip @ other) > float(clip @ own)
        del audio
    shares = [counts[f"{kind}s closer to the other"] / max(1, counts[f"{kind}s"]) for kind in ("clip", "control")]
    return dict(counts) | {"excess": round(shares[0] - shares[1], 4), "seconds": time.time() - began}


@app.function(image=codec, **(PRIVATE | {"cpu": (16, 16), "memory": 1024 * 64, "timeout": 5400}))
def survey_job(run_id: str, folders: list, every: int, decoded: int) -> dict:
    """`scanned` for each of `folders`, in processes side by side, into `survey.json` of the run, which it
    returns."""
    from concurrent.futures import ProcessPoolExecutor

    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as pool:
        found = dict(zip(folders, pool.map(scanned, [(folder, every, decoded) for folder in folders]), strict=True))
    (out / "survey.json").write_text(json.dumps(found), encoding="utf-8")
    runs.commit()
    return found


def begin() -> str:
    """The id of a new run. The task is named: a run is billed to it and lies below its folder."""
    if TASK == "M1-03":
        sys.exit("the user side is task M7-A3: run it with SAPLEX_TASK=M7-A3")
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def summary(rows) -> dict:
    """The numbers of a sample that the recognizer compared (`heard_job`): the kana CER of what it hears after
    the chain against what it heard before, over all and by step, and the utterances above the gate of a user."""
    by_step = {"all": rows}
    for row in rows:
        for step in json.loads(row[2]):
            by_step.setdefault(step["step"], []).append(row)
    return {
        name: {
            "utterances": len(found),
            "cer": round(sum(row[3] for row in found) / max(1, sum(row[4] for row in found)), 4),
            "above_gate": sum(row[3] > builds.GATE * row[4] for row in found),
        }
        for name, found in by_step.items()
    }


@app.local_entrypoint()
def process(
    data: str = "",
    kind: str = "",
    run: str = "",
    jobs: int = 1,
    count: int = 0,
    longest: int = 0,
    seed: int = 0,
    sample: int = 2,
    gpu: str = "L4",
    minutes: int = 30,
):
    sources = (
        data.split(",")
        if data
        else tomllib.loads((CONFIGS / "data" / "user_side.toml").read_text("utf-8"))["sets"][kind]
    )
    run, deadline = run or begin(), time.time() + 60 * minutes
    options, usd = bake.host(gpu, 60 * minutes)
    numbered = list(enumerate(sources))
    print(f"run {run}: {len(sources)} sources in {jobs} jobs, at most ${jobs * 60 * minutes * usd:.2f} at list price")
    calls = [
        process_job.with_options(**options).spawn(run, deadline, numbered[k::jobs], count, longest, seed, sample)
        for k in range(jobs)
    ]
    made, failed = [], 0
    for call in calls:  # a job that fails leaves the parts it finished: `--run` starts the others again
        try:
            made.append(call.get())
        except Exception as error:
            failed += 1
            print(f"a job failed: {error!r}")
    parts = [one for job in made for one in job["parts"].values()]
    frames = [n for one in parts for n in one["frames"]]
    hours = encode.SAMPLES * sum(frames) / encode.RATE / 3600
    seconds = sum(job["seconds"]["job"] for job in made)
    peak = max((job["peak"] for job in made), default=0) / 2**30
    print(
        f"Run `{run}`: {len(parts)} of {len(sources)} parts, {len(frames)} records "
        f"({sum(one['back'] for one in parts)} read back), {hours:.2f} h of audio, {seconds:.0f} s, "
        f"${seconds * usd:.2f}, {peak:.1f} GiB of the GPU at most"
    )
    if hours:
        print(f"${seconds * usd / hours:.3f} an hour of audio, ${seconds * usd / len(frames):.5f} a record")
    if sample and not failed:
        heard = heard_job.with_options(**options).spawn(run, deadline).get()
        print(f"heard in {heard['seconds']['job']:.0f} s, ${heard['seconds']['job'] * usd:.2f}:")
        print(json.dumps(summary(heard["rows"]), indent=1))


@app.local_entrypoint()
def fetch(
    speakers: int = 15,
    each: int = 5,
    utterances: int = 30,
    seed: int = 0,
    gpu: str = "L4",
    minutes: int = 60,
    detail: bool = False,
    archives: int = 1,
):
    run = begin()
    options, usd = bake.host(gpu, 60 * minutes)
    print(f"run {run}: at most ${60 * minutes * usd:.2f} at list price")
    job = fetch_job.with_options(**options)
    result = job.spawn(run, time.time() + 60 * minutes, speakers, each, utterances, seed, detail, archives).get()
    print(json.dumps(result | {"usd": round(result["seconds"]["job"] * usd, 2)}, indent=1))


@app.local_entrypoint()
def reply(clips: str, first: int = 0, count: int = 10_000, minutes: int = 20):
    if count > 10_000:
        sys.exit("a text run numbers its scripts with four digits: at most 10,000 clips a run")
    run = begin()
    usd = japanese.price(json.loads(bake.PRICES.read_text(encoding="utf-8")), 8, 128, "H200")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True)
    persona = (CONFIGS / "persona_ja.txt").read_text(encoding="utf-8")
    print(f"run {run}: at most ${60 * minutes * usd:.2f} at list price")
    job = reply_job.with_options(timeout=60 * minutes)
    result = job.spawn(run, time.time() + 60 * minutes, persona, head.stdout.strip(), clips, first, count).get()
    seconds = result["seconds"]["job"]
    print(f"Run `{run}`: {result['dialogues']}, {result['counts']}, {seconds:.0f} s, ${seconds * usd:.2f}")


@app.local_entrypoint()
def real(
    scripts: str,
    times: int = 1,
    seed: int = 0,
    gpu: str = "L4",
    batch: int = 16,
    minutes: int = 30,
    run: str = "",
    again: str = "",
    stage: str = "3b",
    draw: int = 0,
    fewest: int = builds.SIZES[0],
    only: str = "",
):
    if only not in ("", "singles", "dialogues"):
        sys.exit("--only names one set: singles or dialogues")
    begin()
    said = json.loads(Path(scripts, "said.json").read_text(encoding="utf-8"))
    who = next(iter(voices.load(CONFIGS / "voices.jsonl").values()))
    agent = voice_bank.voice("a", who.seed, who.description)
    rows = [row | {"target": "", "yomi": ""} for row in voice_bank.lines(scripts, 10**9)]
    replies = [row for row in rows if row["role"] == "agent"]
    started = time.time()
    cells = [voice_bank.cell("line", agent, 1, replies)]
    options, usd = bake.host(gpu, 60 * minutes)
    run, last = run or begin(), started + 60 * minutes
    print(f"run {run}: {len(replies)} replies, at most ${60 * minutes * usd:.2f} a job at list price")
    if again:  # the replies of the run `again` of the task SAPLEX_SOURCE as they were made, heard and timed
        clips, heard, second = (bake.stored(again, name) for name in ("synthesis", "recognition", "alignment"))
    else:
        # Each job goes on from what an earlier start of the run (`--run`) wrote. The synthesis stops after four
        # fifths of the time, and the clips it made are heard.
        clips = bake.synthesize_job.with_options(**options).spawn(run, started + 48 * minutes, [agent], cells, batch)
        clips = clips.get()
        asked = tts_bakeoff.asked(rows, clips["clips"])
        heard = bake.patient(lambda attempt: hear_job.with_options(**options).spawn(run, attempt, last, asked, batch))
    passed = [
        clip
        for clip in tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"])
        if clip["cell"] == "line" and clip["passes"]
    ]
    if not again:
        second = bake.left(run, "alignment") or bake.again(replies, passed, run, gpu, batch, last)
    made_in = again or run  # the run whose folder holds the replies
    found = {clip["row"]: clip | {"file": f"{made_in}/{clip['file']}"} for clip in passed}
    words = {f"{made_in}/{row['file']}": row["words"] for row in heard["rows"]}
    spans = {f"{made_in}/{row['file']}": row["spans"] for row in second["rows"]}
    job, source = real_job.with_options(**bake.host(gpu, 60 * minutes)[0]), again and (bake.SOURCE or TASK)
    made = bake.patient(
        lambda attempt: job.spawn(
            run,
            attempt,
            last,
            said,
            rows,
            agent["id"],
            found,
            words,
            spans,
            times,
            seed,
            source,
            again,
            stage.split(","),
            draw,
            fewest,
            only,
        )
    )
    seconds = sum(one["seconds"]["job"] for one in ((made,) if again else (clips, heard, second, made)))
    print(f"Run `{run}` on `{made['device']}`: {len(replies)} replies, {len(passed)} clips pass their gates,")
    print(f"{made['exchanges']} exchanges; {seconds:.0f} s for the four jobs, ${seconds * usd:.2f} at list price.")
    for name, one in made["sets"].items():
        hours = encode.SAMPLES * sum(one["frames"]) / encode.RATE / 3600
        print(f"{name}: {len(one['frames'])} records of {one['groups']} ({one['back']} read back), {hours:.2f} h")
        print(f"  dropped {one['dropped']}, rights {one['rights']}, {one['bytes'] / 1e6:.0f} MB")
        owners, records = one["owners"], len(one["frames"])
        print(f"  user backchannels: {owners[0]} of {owners[1]} voices have clips of their own, ", end="")
        print(f"{one['asides']} of {records} records have one ({one['asides'] / max(1, records):.0%})")


def listed(store, folder) -> dict:
    """The `records.json` of the folder `folder` of a volume."""
    return json.loads(b"".join(store.read_file(f"{folder}/records.json")))


def trained(found) -> tuple[int, float]:
    """The training records of a folder and their hours, by its `records.json` `found`."""
    frames = [
        count for (_, split, _), count in zip(found["manifest"], found["frames"], strict=True) if split == "train"
    ]
    return len(frames), encode.SAMPLES * sum(frames) / encode.RATE / 3600


@app.local_entrypoint()
def manifest(
    processed: str,
    real: str,
    seed: int = 0,
    out: str = str(CONFIGS / "data" / "user_side_mix.json"),
    stages: str = ",".join(rules.NEEDS),
):
    """`processed`: `<kind>=<name>+<name>,...`, runs of `process` (of this task, or `<task>/<run>`) with all their
    parts, or parts alone (`<task>/<run>/<part>`); `real`: `<kind>=<set>+<set>,...`, the sets of `real` (a run id,
    `-3b` for its dialogues) below `saplex.cloud.user_side.RECORDS`; the plain sets are `[sets]` of
    `configs/data/user_side.toml`. `stages`: the stages written into `out` (2 and 3a, one mix, together); the others
    it has stay as they are, drawn with its `seed`; `shares` are those of the last write, and the `pools` of a kind
    those of the last write that read it. Every kind that a stage written reads needs a processed name, and a part or
    a real set is named once. Prints the folders read whose compositions are known by the folder alone (no `text`,
    `said` or `run` in its `records.json`)."""
    only = stages.split(",")
    if ("2" in only) != ("3a" in only):
        raise ValueError("stages 2 and 3a are one mix: write them together")
    made = json.loads(Path(out).read_text(encoding="utf-8")) if Path(out).exists() else {}
    if set(made.get("stages", {})) - set(only) and made["seed"] != seed:
        raise ValueError(f"{out} keeps stages drawn with the seed {made['seed']}: write them all for another seed")
    tables = tomllib.loads((CONFIGS / "data" / "user_side.toml").read_text(encoding="utf-8"))
    needed = [kind for kind in tables["sets"] if any(kind in rules.NEEDS[stage] for stage in only)]
    kinds = {kind: {"plain": {}} for kind in needed}
    drawn, sources, alone = {}, {}, {}  # each folder's compositions; a part and its source; folders known alone

    def add(kind, pool, folder, found, composed=None):
        kinds[kind].setdefault(pool, {})[folder] = trained(found)
        composed, origin = composed or found, sources.get(folder, folder)
        drawn[folder] = rules.compositions(composed, origin)
        if not {"text", "said", "run"} & set(composed):
            alone[folder] = origin

    for kind in needed:
        for folder in tables["sets"][kind]:
            add(kind, "plain", folder, listed(runs, folder))
    for kind, names in (one.split("=") for one in filter(None, processed.split(","))):
        if kind not in needed:
            raise ValueError(f"--processed names {kind}, which the stages {stages} do not read")
        for name in names.split("+"):
            named = name if "/" in name else f"{TASK}/{name}"  # a run of `process` of another task as `<task>/<run>`
            whole = not named.rsplit("/", 1)[-1].isdigit()  # a run, not one of its parts
            parts = [entry.path for entry in runs.listdir(named)] if whole else [named]
            if not (parts := sorted(part for part in parts if part.rsplit("/", 1)[-1].isdigit())):
                raise ValueError(f"{named} is no run of `process` nor one of its parts")
            for part in parts:  # its own records, of its source's dialogues and draw
                if part in sources:
                    raise ValueError(f"--processed names {part} twice")
                found = listed(runs, part)
                sources[part] = found["source"]
                add(kind, "processed", part, found, listed(runs, found["source"]) | {"manifest": found["manifest"]})
    if unnamed := [kind for kind in needed if "processed" not in kinds[kind]]:
        raise ValueError(f"--processed names no run for {unnamed}, which the stages {stages} read")
    on_data = builds.RECORDS.removeprefix(f"{commonvoice.MOUNT}/")
    for kind, sets in (one.split("=") for one in filter(None, real.split(","))):
        if kind not in needed:
            raise ValueError(f"--real names {kind}, which the stages {stages} do not read")
        for name in sets.split("+"):
            if any(f"{builds.RECORDS}/{name}" in pools.get("real", {}) for pools in kinds.values()):
                raise ValueError(f"--real names {name} twice")
            add(kind, "real", f"{builds.RECORDS}/{name}", listed(data, f"{on_data}/{name}"))
    kinds = {
        kind: {pool: {f: one for f, one in folders.items() if one[0]} for pool, folders in pools.items()}
        for kind, pools in kinds.items()
    }
    stage = tomllib.loads((CONFIGS / "stages" / "4b.toml").read_text(encoding="utf-8"))
    last = stage["steps"] * stage["batch"] * stage["accumulate"]  # 4b reads each of its records about once
    written = rules.stages(kinds, tables["mix"], seed, last, sources, only, drawn)
    made |= {"seed": seed, "shares": tables["mix"], "stages": made.get("stages", {}) | written}
    made["pools"] = made.get("pools", {}) | {
        kind: {
            pool: {
                "folders": len(f),
                "records": sum(n for n, _ in f.values()),
                "hours": round(sum(h for _, h in f.values()), 2),
            }
            for pool, f in pools.items()
        }
        for kind, pools in kinds.items()
    }
    Path(out).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({kind: made["pools"][kind] for kind in kinds}, indent=1))
    print(json.dumps({stage: one["read"] for stage, one in written.items()}, indent=1))
    if read := {alone[f] for one in written.values() for f in one["data"].split(",") if f in alone}:
        print(f"known by the folder alone (no `text`, `said` or `run`): {', '.join(sorted(read))}")


@app.local_entrypoint()
def audio(folders: str = "", manifest: str = "", every: int = 10):
    """Whether the records keep the user's audio: `folders`, or every folder of the stages of `manifest`."""
    named = folders.split(",") if folders else []
    if manifest:
        stages = json.loads(Path(manifest).read_text(encoding="utf-8"))["stages"]
        named += sorted({folder for one in stages.values() for folder in one["data"].split(",")} - set(named))
    found = audio_job.spawn(named, every).get()
    print(json.dumps(found, indent=1))


@app.local_entrypoint()
def clean(replies: str = "", manifest: str = str(CONFIGS / "data" / "user_side_mix.json")):
    """The leak sweep (`clean_job`) of every set of `real`, every folder of the stages of `manifest` and every head
    set; `replies`: `<run>=<reply run>,...`, the run of the replies of a set's records, which `said` of its
    `records.json` names from then on (and in its place). `configs/data/left_out.json` is written again whole: the
    records of a match in a folder that a stage still to be trained may read (not one of TRAINED alone), with the
    counts by held set as the reason; a folder that only TRAINED stages read keeps what it had, so that a stage goes
    on as it began, and its matches are counted. Never exits on a match: the counts are printed and kept in
    `clean.json` of the run."""
    run = begin()
    stages = {}
    for stage, one in json.loads(Path(manifest).read_text(encoding="utf-8"))["stages"].items():
        for folder in one["data"].split(","):
            stages.setdefault(folder, set()).add(stage)
    given = dict(one.split("=") for one in replies.split(",") if one)
    made = clean_job.remote(run, given, sorted(stages))
    before = json.loads(Path(rules.LEFT_OUT).read_text(encoding="utf-8"))
    trained = {folder for folder, read in stages.items() if read <= TRAINED}
    written = {folder: one for folder, one in before.items() if folder in trained}
    for folder, by_set in sorted(made["found"].items()):
        if folder not in trained and by_set:
            why = ", ".join(f"{len(ids)} by {name}" for name, ids in by_set.items())
            written[folder] = {"records": sorted(set().union(*by_set.values())), "why": f"clean {TASK}/{run}: {why}"}
    Path(rules.LEFT_OUT).write_text(json.dumps(dict(sorted(written.items())), indent=1) + "\n", encoding="utf-8")
    print(json.dumps(made["counts"], indent=1))


@app.local_entrypoint()
def natural(
    split: str = "train",
    clips: str = "",
    parts: int = 0,
    most: int = 60,
    gpu: str = "L4",
    minutes: int = 60,
    part_range: str = "",
    stored_as: str = E1_SET,
):
    """`natural_job`: the turns with a pause of their own for training (`--split train`, then `reply --clips <run>`
    and `real`), or the stored set E1_SET or `--stored-as <name>` (`--split dev`), from the stored words of `words`:
    all training parts, `--parts` of them spread over all, or those of `--part-range <first>:<end>` in their order.
    The cut runs on the CPU (`cut_job`, a part at a time side by side, not in the price printed); the GPU hears the
    turns again."""
    run = begin()
    options, usd = bake.host(gpu, 60 * minutes)
    print(f"run {run}: at most ${60 * minutes * usd:.2f} at list price", flush=True)
    names = [name for name in clips.split(",") if name]
    result = (
        natural_job.with_options(**options)
        .spawn(run, time.time() + 60 * minutes, split, names, parts, most, part_range, stored_as)
        .get()
    )
    print(json.dumps(result | {"usd": round(result["seconds"]["job"] * usd, 2)}, indent=1, ensure_ascii=False))


@app.local_entrypoint()
def floor(
    split: str = "train",
    names: str = "",
    after: str = "",
    cut_only: bool = False,
    gpu: str = "L4",
    minutes: int = 240,
    paused: str = "",
):
    """`floor_job` over the J-CHAT parts `names` of `split` (all whose words `words` stored, without it; a part
    named twice is refused) but those with a clip in the earlier finished runs `--after <run,...>`: the
    dialogues of one voice for training (then `reply --clips <run>` and `real`), or with `--split dev` the folder
    E5_SET. With `--cut-only`, the CPU cut alone (`floor_cut_job`, no wave kept), its counts summed and the turns
    drawn of each part: the pilot. With `--paused <run,...>` (runs below user-side with `clips.json`), only the turns
    with a pause of their own whose text, punctuation, spaces and `_` aside, no clip of those runs of the same voice
    is in or holds (`unused_pause`), a voice with one such turn or more a dialogue. The CPU is not in the price
    printed."""
    stored = sorted(Path(one.path).stem for one in data.listdir(f"jchat/words/{split}") if one.path.endswith(".json"))
    parted = [one for one in names.split(",") if one] or stored
    if len(set(parted)) < len(parted):
        sys.exit("a part is named twice: its turns would be taken twice")
    if missing := sorted(set(parted) - set(stored)):
        sys.exit(f"no stored words for {', '.join(missing)}: run `words` for them first")
    heard = {
        row["part"]
        for run in after.split(",")
        if run
        for row in json.loads(b"".join(data.read_file(f"user-side/{run}/clips.json")))
    }
    parted = [one for one in parted if one not in heard]
    taken = {} if paused else None  # each voice's texts of the runs `paused`, punctuation, spaces and `_` aside
    for run in paused.split(",") if paused else []:
        for row in json.loads(b"".join(data.read_file(f"user-side/{run}/clips.json"))):
            if bare := re.sub(r"[\W_]", "", row["text"]):
                taken.setdefault(row["voice"], []).append(bare)
    items = list(json.loads((CONFIGS / "backchannels.json").read_text(encoding="utf-8"))["u"])
    if cut_only:
        counts, drawn = Counter(), []
        for result in floor_cut_job.starmap([(split, one, items, False, taken) for one in parted]):
            counts.update(result["counts"])
            drawn.append(result["counts"].get("turns drawn", 0))
        summed = {"parts": len(parted)} | dict(sorted(counts.items())) | {"turns drawn per part": sorted(drawn)}
        print(json.dumps(summed, indent=1))
        return
    run = begin()
    options, usd = bake.host(gpu, 60 * minutes)
    print(f"run {run}: {len(parted)} parts, at most ${60 * minutes * usd:.2f} at list price", flush=True)
    job = floor_job.with_options(**options)
    result = job.spawn(run, time.time() + 60 * minutes, split, parted, items, taken).get()
    print(json.dumps(result | {"usd": round(result["seconds"]["job"] * usd, 2)}, indent=1, ensure_ascii=False))


@app.local_entrypoint()
def ruler(runs: str, gpu: str = "", minutes: int = 30):
    """`ruler_job` over the runs `runs` of `floor`: counts only."""
    options, usd = bake.host(gpu, 60 * minutes)
    found = ruler_job.with_options(**options).spawn(time.time() + 60 * minutes, runs.split(",")).get()
    print(json.dumps(found | {"usd": round(found["seconds"] * usd, 2)}, indent=1))


@app.local_entrypoint()
def words(split: str = "train", part_range: str = "", gpu: str = "L4", minutes: int = 240):
    """`words_job`: the aligner's words of every window of the J-CHAT training parts `<first>:<end>` (all without
    `--part-range`), or of all dev parts, once; jobs side by side take ranges of their own."""
    if split != "train" and part_range:
        raise ValueError("a part range is of the training parts")
    run = begin()
    options, usd = bake.host(gpu, 60 * minutes)
    print(f"run {run}: at most ${60 * minutes * usd:.2f} at list price", flush=True)
    result = words_job.with_options(**options).spawn(run, time.time() + 60 * minutes, split, part_range).get()
    print(json.dumps(result | {"usd": round(result["seconds"]["job"] * usd, 2)}, indent=1, ensure_ascii=False))


@app.local_entrypoint()
def survey(manifest: str, stages: str = "3b,4a,4b", every: int = 20, decoded: int = 2):
    """The pauses of the user in the records of the stages `stages` of `manifest` (`survey_job`): by stage and by
    pool of the user side, the turns of the user (each has one true end), those with a thinking pause that the
    builder made (and with one of 1.0 s or more), those through which the agent's target does not hold, and those
    whose longest silence is 0.4 to 1.0 s, 1.0 to 2.5 s and longer; and how many frames the user's sounds start
    behind the frame their record names, by kind of sound. By stage and kind of user voice, what the records have
    of speaking over the agent (`rules.spoken_over`): barge-ins as planned and as drawn (their share of the answers
    with an utterance behind them), pairs, stop phrases, the user's backchannels over long answers said whole,
    gaps of the agent above pause_12, the records with the agent's echo, and the quartiles of where the user starts
    and of the overlaps."""
    import numpy as np

    named = json.loads(Path(manifest).read_text(encoding="utf-8"))["stages"]
    data = {stage: named[stage]["data"].split(",") for stage in stages.split(",")}
    run_id = begin()
    found = survey_job.spawn(
        run_id, sorted({folder for folders in data.values() for folder in folders}), every, decoded
    ).get()

    def pool(folder) -> str:  # a processed part is a numbered folder of a run of `process`
        return "real" if folder.startswith("/") else "processed" if folder.rsplit("/", 1)[-1].isdigit() else "plain"

    for stage, folders in data.items():
        for name in ("plain", "processed", "real"):
            mine = [found[folder] for folder in folders if pool(folder) == name]  # a folder as often as it is read
            pauses = [pause for one in mine for pause in one["pauses"]]
            long = sum(frames >= 13 for frames, _ in pauses)  # of 80 ms: 1.0 s or more
            counts = {"records": sum(one["records"] for one in mine), "turns": sum(one["turns"] for one in mine)}
            counts |= {"paused": len(pauses), "1.0 s or more": long, "not held": sum(not held for _, held in pauses)}
            quiet = [frames for one in mine for frames in one["quiet"]]
            counts |= {"silence 0.4-1.0 s": sum(5 <= frames < 13 for frames in quiet)}
            counts |= {"silence 1.0-2.5 s": sum(13 <= frames <= 31 for frames in quiet)}
            counts |= {"silence longer": sum(frames > 31 for frames in quiet)}
            print(stage, name, json.dumps(counts))
    for stage, folders in data.items():  # speaking over the agent, by kind of user voice (M7-C8)
        for voice in sorted({voice for folder in folders for voice in found[folder]["over"]}):
            mine = [found[folder]["over"][voice] for folder in folders if voice in found[folder]["over"]]
            total = {name: sum((one[name] for one in mine), type(mine[0][name])()) for name in mine[0]}
            counts = {name: total[name] for name in ("answers", "planned", "drawn", "pairs", "stops", "keeps")}
            counts |= {"drawn share": round(total["drawn"] / max(1, total["answers"]), 3)}
            counts |= {"asides": total["asides"], "of long answers": total["long"]}
            counts |= {"aside share": round(total["asides"] / max(1, total["long"]), 3)}
            counts |= {"long gaps": total["long gaps"], "of gaps": total["gaps"]}
            counts |= {"echo": total["echo"], "of records": total["records"]}
            for name in ("starts", "overlaps"):  # quartiles; overlaps in frames
                counts[name] = (
                    np.quantile(total[name], [0, 0.25, 0.5, 0.75, 1]).round(2).tolist() if total[name] else []
                )
            print(stage, voice, json.dumps(counts))
    for kind in ("audio", "wave", "codes"):
        rows = Counter((sound, offset) for one in found.values() for sound, offset in one["onsets"][kind])
        print(kind, sorted(rows.items(), key=str))
    print(f"run {run_id}")
