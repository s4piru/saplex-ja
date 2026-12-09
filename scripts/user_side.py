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
same exchanges (`--times` cuts of every speaker's exchanges). No audio of a recorded clip leaves the data volume
but inside the records, on the volume of the runs.

`mix` prints the folders for `--data` of `scripts/train_thinker.py::train` at the shares of
`configs/data/user_side.toml` (`saplex.datagen.user_side.mix`).
"""

import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import time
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
SINGLE, DIALOGUE = ["1b", "2", "3a"], ["3b"]  # the stages of the two sets of `real`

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
def process_job(run_id: str, deadline: float, sources: list, count: int, seed: int, sample: int) -> dict:
    import soundfile
    from moshi.models import loaders

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt-process", runs.commit)
    volume.check_deadline(deadline)
    where = device()
    mimi = loaders.get_mimi(str(volume.snapshot(encode.REPO) / encode.FILE), device=where)
    mimi.set_num_codebooks(encode.CODEBOOKS)
    cfg = table("user_side")["processed"]

    def unpack(audio):
        samples, _ = soundfile.read(io.BytesIO(audio), dtype="float32")
        return samples[:, 0], samples[:, 1]

    def codes(waves):
        return encode.encode_many(mimi, waves, where)

    test, rows, sampled = codes(list(encode.tone())), [], []
    for folder in ("shards", "heard"):
        (out / folder).mkdir()
    for number, source in enumerate(sources):
        volume.check_deadline(deadline)
        found = (
            one
            for shard in sorted(Path(volume.RUNS_MOUNT, source, "shards").glob("*.tar"))
            for one in shards.read_shard(shard)
            if one["meta"].split == "train"
        )
        last = len(sampled) + -(-sample // len(sources))  # the sample is spread over the sources

        def made(source=source, found=found, last=last):
            for one, clips in builds.processed(islice(found, count or None), source, seed, cfg, unpack, flac, codes):
                meta = one["meta"]
                rows.append([source, meta.id, meta.split, meta.user_voice, meta.frames, meta.gen["user_side"]])
                if len(sampled) < last and len(clips[0]) >= encode.RATE // 2:  # the recognizer takes no shorter one
                    for kind, clip in zip(("plain", "processed"), clips, strict=True):
                        replay.write_wav(out / "heard" / f"{len(sampled):04d}-{kind}.wav", clip)
                    sampled.append([source, meta.id, meta.gen["user_side"]])
                yield one

        shard = out / "shards" / f"{number:06d}.tar"
        shards.write_shard(made(), shard, test)
        runs.commit()
        print(f"{source}: {len(rows)} records after {time.time() - began:.0f} s", flush=True)
    back = sum(1 for shard in sorted((out / "shards").glob("*.tar")) for _ in shards.read_shard(shard))
    result = {
        "run": run_id,
        "sources": sources,
        "rows": rows,
        "manifest": [row[1:4] for row in rows],
        "sampled": sampled,
        "back": back,
        "bytes": sum(shard.stat().st_size for shard in (out / "shards").glob("*.tar")),
        "seconds": {"job": time.time() - began},
        "device": where,
    }
    (out / "records.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


@app.function(image=ears, **bake.HOST)
def heard_job(run_id: str, deadline: float) -> dict:
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    volume.claim(out / "attempt-heard", runs.commit)
    volume.check_deadline(deadline)
    tts_bakeoff.verify(LOCK, (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    asr, _, where = tts_bakeoff.load_ears()
    sampled = json.loads((out / "records.json").read_text(encoding="utf-8"))["sampled"]
    texts = {"plain": [], "processed": []}
    for kind, heard in texts.items():
        for at in range(0, len(sampled), 16):
            clips = [out / "heard" / f"{number:04d}-{kind}.wav" for number in range(at, min(at + 16, len(sampled)))]
            found = asr.transcribe(audio=[(replay.read_wav(clip), tts.RATE) for clip in clips], language=tts.LANGUAGE)
            heard += [normalize(to_kana(numerals(one.text))) for one in found]
    pairs = list(zip(texts["plain"], texts["processed"], strict=True))
    rows = [[*one, cer([pair])["distance"], len(pair[0])] for one, pair in zip(sampled, pairs, strict=True)]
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
) -> dict:
    import numpy as np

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
    for number in usable:
        by_voice.setdefault(clips[number]["voice"], []).append(number)

    def stream():
        return encode.streaming(volume.snapshot(encode.REPO) / encode.FILE, where)

    def read(file):  # a recorded clip on the data volume, or a reply below the folder of its run
        return replay.read_wav(root / file if file.startswith("clips/") else out.parent / file)

    with stream() as step:
        test = encode.encode(step, *encode.tone())
    gen, results = {"audio": f"{TASK}/{run_id}", "moshi": "0.2.13", "clips": said["clips"]}, {}
    sets = {"": ([[number] for number in usable], SINGLE)}
    sets["-3b"] = (rules.dialogues(by_voice, seed, builds.SIZES, times), DIALOGUE)
    for suffix, (groups, stage) in sets.items():
        volume.check_deadline(deadline)
        made, dropped, kept = builds.real(
            groups,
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
        )
        folder = Path(f"{out}{suffix}")
        (folder / "shards").mkdir(parents=True, exist_ok=True)
        shards.write_shard(made, folder / "shards" / "000000.tar", test)
        back = list(shards.read_shard(folder / "shards" / "000000.tar"))
        same = [
            one["meta"] == two["meta"] and all(np.array_equal(one[name], two[name]) for name in shards.ARRAYS)
            for one, two in zip(made, back, strict=True)
        ]
        metas = [one["meta"] for one in made]
        results[f"{run_id}{suffix}"] = {
            "groups": len(groups),
            "dropped": dropped,
            "kept": kept,
            "manifest": [[meta.id, meta.split, meta.user_voice] for meta in metas],
            "rights": sorted({meta.rights_id for meta in metas}),
            "chains": {meta.id: meta.gen["user_side"] for meta in metas},
            "frames": [meta.frames for meta in metas],
            "same": sum(same),
            "bytes": (folder / "shards" / "000000.tar").stat().st_size,
        }
        (folder / "records.json").write_text(json.dumps(results[f"{run_id}{suffix}"]), encoding="utf-8")
        runs.commit()
    return {"sets": results, "exchanges": len(usable), "seconds": {"job": time.time() - began}, "device": where}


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
def process(data: str, count: int = 0, seed: int = 0, sample: int = 40, gpu: str = "L4", minutes: int = 30):
    run, deadline = begin(), time.time() + 60 * minutes
    options, usd = bake.host(gpu, 60 * minutes)
    print(f"run {run}: at most ${60 * minutes * usd:.2f} at list price")
    made = process_job.with_options(**options).spawn(run, deadline, data.split(","), count, seed, sample).get()
    hours = encode.SAMPLES * sum(row[4] for row in made["rows"]) / encode.RATE / 3600
    seconds = made["seconds"]["job"]
    print(
        f"Run `{run}` on `{made['device']}`: {len(made['rows'])} records ({made['back']} read back), {hours:.2f} h "
        f"of audio, {made['bytes'] / 1e6:.0f} MB, {seconds:.0f} s, ${seconds * usd:.2f}: "
        f"${seconds * usd / hours:.3f} an hour of audio, ${seconds * usd / len(made['rows']):.5f} a record"
    )
    if made["sampled"]:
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
def real(scripts: str, times: int = 1, seed: int = 0, gpu: str = "L4", batch: int = 16, minutes: int = 30):
    begin()
    said = json.loads(Path(scripts, "said.json").read_text(encoding="utf-8"))
    who = next(iter(voices.load(CONFIGS / "voices.jsonl").values()))
    agent = voice_bank.voice("a", who.seed, who.description)
    rows = [row | {"target": "", "yomi": ""} for row in voice_bank.lines(scripts, 10**9)]
    replies = [row for row in rows if row["role"] == "agent"]
    started = time.time()
    cells = [voice_bank.cell("line", agent, 1, replies)]
    clips, heard, usd = bake.both(rows, [agent], cells, gpu, batch, minutes)
    run, last = clips["run"], started + 60 * minutes
    passed = [
        clip
        for clip in tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"])
        if clip["cell"] == "line" and clip["passes"]
    ]
    second = bake.again(replies, passed, run, gpu, batch, last)
    found = {clip["row"]: clip | {"file": f"{run}/{clip['file']}"} for clip in passed}
    words = {f"{run}/{row['file']}": row["words"] for row in heard["rows"]}
    spans = {f"{run}/{row['file']}": row["spans"] for row in second["rows"]}
    job = real_job.with_options(**bake.host(gpu, 60 * minutes)[0])
    made = bake.patient(
        lambda attempt: job.spawn(run, attempt, last, said, rows, agent["id"], found, words, spans, times, seed)
    )
    seconds = sum(one["seconds"]["job"] for one in (clips, heard, second, made))
    print(f"Run `{run}` on `{made['device']}`: {len(replies)} replies, {len(passed)} clips pass their gates,")
    print(f"{made['exchanges']} exchanges; {seconds:.0f} s for the four jobs, ${seconds * usd:.2f} at list price.")
    for name, one in made["sets"].items():
        hours = encode.SAMPLES * sum(one["frames"]) / encode.RATE / 3600
        print(f"{name}: {len(one['frames'])} records of {one['groups']} ({one['same']} read back), {hours:.2f} h")
        print(f"  dropped {one['dropped']}, rights {one['rights']}, {one['bytes'] / 1e6:.0f} MB")


@app.local_entrypoint()
def mix(real: str, processed: str, plain: str, seed: int = 0, size: int = 0):
    def trained(folder) -> int:
        manifest = json.loads(b"".join(runs.read_file(f"{folder}/records.json")))["manifest"]
        return sum(split == "train" for _, split, _ in manifest)

    named = {"real": real, "processed": processed, "plain": plain}
    pools = {name: {folder: trained(folder) for folder in folders.split(",")} for name, folders in named.items()}
    shares = tomllib.loads((CONFIGS / "data" / "user_side.toml").read_text(encoding="utf-8"))["mix"]
    folders, read = rules.mix(pools, shares, seed, size or None)
    print(",".join(folders))
    print(json.dumps({name: round(share, 3) for name, share in read.items()}))
