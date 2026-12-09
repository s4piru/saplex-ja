"""The data of stage 1b on the new ear (task M7-B4; docs/spec/03-data-pipeline.md, "Fresh questions for stage 1b").

    SAPLEX_TASK=M7-B4 modal run scripts/fresh_questions.py::texts --count 40000  statistics of the texts
    SAPLEX_TASK=M7-B4 modal run --detach scripts/fresh_questions.py::build --count 400  the pilot
    SAPLEX_TASK=M7-B4 modal run --detach scripts/fresh_questions.py::build --count 40000 --voices-count 157 --parts 3
    SAPLEX_TASK=M7-B4 modal run --detach scripts/fresh_questions.py::build --run <run id> <options of its 1st call>
    SAPLEX_TASK=M7-B4 modal run scripts/fresh_questions.py::regate --run <run id>  the recognizer's gate again

`build` makes `count` utterances, a share `real` of them recorded turns: questions with one to three details
(`saplex.datagen.details`) that no text of the evaluation shares a name, a number set or a template with
(`saplex.datagen.fresh.guard`, which stops the build); the frozen thinker's answer to each text, kept if it repeats
every detail; the questions spoken by designed voices of the training split (Qwen3-TTS, up to `quality.TRIES`
tries, the recognizer must hear every detail) and the recorded sentences of Common Voice and ReazonSpeech with a
detail (`scripts/user_side.py::fetch_job` with `detail`, which gates them as for every user side); then plain or
through a chain of `saplex.datagen.augment`, encoded by Mimi and written as folders `train-NNN` and `dev-NNN` below
`M7-B4/<run id>/` with the files that `train_thinker.py::uttered` reads and `meta.json`. The state of a stage is
kept in `state.json` and `--run` skips what is done.
"""

import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import modal
import replay
import tomllib
import tts_bakeoff as bake
import user_side as side

from saplex.cloud import japanese, real_sets, tts_bakeoff, voice_bank, volume
from saplex.cloud import user_side as builds
from saplex.datagen import details, encode, fresh, heldout, quality, voices
from saplex.eval import factsets

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
TASK = os.environ.get("SAPLEX_TASK", "M7-B4")
TEACH = 48  # the longest answer, in tokens, that the teacher writes (as `teach` of train_thinker.py)
SHARD = 2000  # utterances of a folder
BATCH = 16  # windows of the codec
SPEAK = 24  # clips in a batch of the speech: 1.48 s a clip against 1.96 s with 16; 32 does not fit an L4
EXTRA = 2.0  # candidates asked for each recorded turn: 0.66 heard as written, 0.90 pass the overlap check
ANSWERED = 0.87  # of the recorded turns have an answer that repeats every detail
PER_ARCHIVE = 400  # candidates that an archive of ReazonSpeech gives (not measured)
AUDIO = f"{builds.commonvoice.MOUNT}/fresh"  # `<task>/<run>/<folder>/audio.flac`: the user's audio of a folder, 16 kHz

# The jobs below import `user_side` for the tables and the device of the user side, so the images carry it too;
# the packer checks the voices against the held-out ones.
thinker = side.thinker.add_local_python_source("user_side")
codec = side.codec.add_local_python_source("user_side").add_local_file(
    CONFIGS / "eval" / "heldout.json", "/configs/eval/heldout.json"
)
# The driver only calls the other functions and reads and writes small files, but it needs the tables of `configs`.
driver = (
    side.image("numpy")
    .add_local_python_source("user_side")
    .add_local_file(CONFIGS / "eval" / "facts_v2.json", "/configs/eval/facts_v2.json")
    .add_local_file(CONFIGS / "eval" / "heldout.json", "/configs/eval/heldout.json")
    .add_local_file(CONFIGS / "voices.jsonl", "/configs/voices.jsonl")
    .add_local_file(CONFIGS / "persona_ja.txt", "/configs/persona_ja.txt")
    .add_local_file(CONFIGS / "data" / "user_side.toml", "/configs/data/user_side.toml")
    .add_local_file(ROOT / "locks" / "prices.json", "/locks/prices.json")
)
app = modal.App("saplex-fresh-questions", tags={"task": TASK})
app.include(side.app)
runs, data = side.runs, side.data


@app.function(image=thinker, **(side.PRIVATE | {"gpu": "H200", "cpu": (8, 8), "memory": (1024 * 128, 1024 * 128)}))
def answer_job(run_id: str, deadline: float, persona: str) -> dict:
    """The frozen thinker's greedy answer (at most TEACH tokens) to each text of `todo.json`, as `teach` writes it."""
    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    rows = json.loads((out / "todo.json").read_text(encoding="utf-8"))
    tokens = japanese.vocabulary()
    japanese.verify(side.LOCK, weights=True)
    thinker, tok, _ = japanese.load(False)
    loaded = time.time()

    def write(prompts):
        return japanese.generate(thinker, tok, prompts, max_new_tokens=TEACH)

    prompts = [japanese.chat_prompt(persona, row["text"]) for row in rows]
    ids, numbers = japanese.batched(prompts, write, deadline, most=8 * japanese.MOST)
    ids = [row[: row.index(japanese.END) + 1] if japanese.END in row else row for row in ids]
    found = {row["id"]: {"ids": one, "text": japanese.text(tokens, one)} for row, one in zip(rows, ids, strict=True)}
    (out / "answers.json").write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    seconds = {"load": loaded - began, "job": time.time() - began}
    return {"answers": len(found), "seconds": seconds} | {name: numbers[name] for name in ("tokens", "cut", "batch")}


@app.function(image=codec, **side.PRIVATE)
def pack_job(run_id: str, deadline: float, folder: str, rows: list, answers: list) -> dict:
    """The folder `folder` of the utterances `rows` (`fresh.utterance` of each) with their codes and `answers`."""
    import soundfile
    from moshi.models import loaders

    began = time.time()
    where = side.device()
    heldout.check([row["voice"] for row in rows if row["kind"] != "real"])
    mimi = loaders.get_mimi(str(volume.snapshot(encode.REPO) / encode.FILE), device=where)
    mimi.set_num_codebooks(encode.CODEBOOKS)
    cfg = {name: side.table("user_side")[name] for name in ("processed", "real")}
    waves, made = [], []
    for row in rows:
        clip = replay.read_wav(Path(row["root"], row["file"]))
        wave, steps = fresh.utterance(*sample(row, clip), row["kind"], row["seed"], cfg)
        waves.append(wave)
        made.append(row | {"chain": steps})
    codes = [None] * len(waves)
    order = sorted(range(len(waves)), key=lambda at: -len(waves[at]))
    for start in range(0, len(order), BATCH):
        volume.check_deadline(deadline)
        part = order[start : start + BATCH]
        for at, one in zip(part, encode.encode_many(mimi, [waves[at] for at in part], where), strict=True):
            codes[at] = one
    out = Path(volume.RUNS_MOUNT, TASK, run_id, folder)
    fresh.write_folder(out, codes, made, answers)
    runs.commit()
    kept = Path(AUDIO, TASK, run_id, folder)  # the user's audio stays on the private data volume
    kept.mkdir(parents=True, exist_ok=True)
    soundfile.write(kept / "audio.flac", fresh.user_audio(waves), fresh.USER_RATE, format="FLAC")
    data.commit()
    frames = sum(len(one) for one in codes)
    return {"folder": folder, "utterances": len(rows), "hours": frames * 0.08 / 3600, "seconds": time.time() - began}


def sample(row, clip):
    """The clip of a row as `fresh.utterance` takes it: a synthetic clip cut to its sound and all speech, a
    recorded one as `gather` stored it with the seconds of its speech."""
    if row["kind"] == "real":
        return clip, row["speech"]
    clip = factsets.trimmed(clip)
    return clip, [0.0, len(clip) / encode.RATE]


def left(run) -> dict:
    try:
        return json.loads(b"".join(runs.read_file(f"{TASK}/{run}/state.json")))
    except FileNotFoundError:
        return {}


def save(run, name, value):
    """A file of the run on the volume, below `{TASK}/{run}/`."""
    import io

    with runs.batch_upload(force=True) as batch:
        text = json.dumps(value, ensure_ascii=False)
        batch.put_file(io.BytesIO(text.encode()), f"{TASK}/{run}/{name}")


def load(run, name):
    return json.loads(b"".join(runs.read_file(f"{TASK}/{run}/{name}")))


def evaluation() -> dict:
    """What a question may not share with the evaluation: fact test v2 and the stored sets of real speech on the
    private volume. A build that finds no stored set of real speech stops: its check could not be complete."""
    facts = json.loads((CONFIGS / "eval" / "facts_v2.json").read_text(encoding="utf-8"))
    real = []
    for entry in data.listdir("sets"):
        if entry.path.endswith("/runs"):  # the folder of the runs that built the sets
            continue
        index = json.loads(b"".join(data.read_file(f"{entry.path}/index.json")))
        real += [index] if index["group"] in ("common-voice", "reazonspeech", "jchat") else []
    if not real:
        sys.exit("no stored set of real speech on the data volume: the overlap check would be incomplete")
    return fresh.marks(facts, real, fresh.question_texts(facts))


def statistics(rows) -> dict:
    frames = Counter(row["frame"] for row in rows)
    clauses = Counter(part for row in rows for part in row["frame"].split("。") if part)
    return {
        "texts": len(rows),
        "unique frames": len(frames),
        "commonest frame": round(frames.most_common(1)[0][1] / len(rows), 5),
        "commonest sentence": round(clauses.most_common(1)[0][1] / len(rows), 5),
        "pairs": round(sum(row["pair"] is not None for row in rows) / len(rows), 3),
        "details": dict(sorted(Counter(len(row["details"]) for row in rows).items())),
        "types": dict(Counter(one["type"] for row in rows for one in row["details"])),
    }


@app.local_entrypoint()
def texts(count: int = 40000, seed: int = 0, check: bool = True):
    """The statistics of `count` questions, and with `check` their overlap with the evaluation."""
    found = evaluation() if check else {"keys": [], "frames": [], "whole": set()}
    rows, numbers = details.questions(count, seed, lambda text: bool(fresh.overlaps(text, found)))
    fresh.guard([row["text"] for row in rows], found)
    print(json.dumps(statistics(rows) | {"redrawn": numbers}, ensure_ascii=False))


def price(gpu) -> float:
    prices = json.loads(bake.PRICES.read_text(encoding="utf-8"))
    return japanese.price(prices, 8, 128, gpu) if gpu == "H200" else bake.host(gpu, 60)[1]


def synthesize(run, names, uses, rows_by_use, seed, parts, chunk, batch, minutes, spent) -> dict:
    """The clips of `uses` that pass: designed voices speak, the recognizer hears, up to `quality.TRIES` tries for
    a use that fails. The cells of the voices go to jobs of about `chunk` clips each, `parts` of them at a time.
    Returns `{use id: {run, file}}`; adds the seconds of L4 jobs to `spent`."""
    registry = voices.load(CONFIGS / "voices.jsonl")
    options, _ = bake.host("L4", 60 * minutes)
    wanted, passed = list(rows_by_use.values()), {}
    for attempt in range(1, quality.TRIES + 1):
        todo = {use["id"]: use for use in uses if use["id"] not in passed}
        if not todo:
            break
        cells, people = [], {}
        for name in dict.fromkeys(use["voice"] for use in todo.values()):
            people[name] = voice_bank.voice("u", registry[name].seed, registry[name].description)
            mine = [rows_by_use[use["id"]] for use in todo.values() if use["voice"] == name]
            cells.append(voice_bank.cell("line", people[name], attempt + seed, mine))
        groups = factsets.shares(cells, max(parts, -(-len(todo) // chunk)))
        for first in range(0, len(groups), parts):
            ids = [f"{run}-b{batch}t{attempt}p{first + k}" for k in range(len(groups[first : first + parts]))]
            deadline = time.time() + 60 * minutes
            calls = [
                bake.synthesize_job.with_options(**options).spawn(
                    ids[k], deadline, [people[cell["voice"]] for cell in part], part, batch
                )
                for k, part in enumerate(groups[first : first + parts])
            ]
            made = [call.get() for call in calls]
            speech = [c["seconds"] for one in made for c in one["clips"] if c["cell"] != "reference"]
            print(
                f"try {attempt}: {len(speech)} clips spoken, {sum(speech) / max(len(speech), 1):.2f} s a clip",
                flush=True,
            )
            listened = [
                bake.recognize_job.with_options(**options).spawn(
                    ids[k], f"a{attempt}", deadline, tts_bakeoff.asked(wanted, one["clips"]), batch
                )
                for k, one in enumerate(made)
            ]
            for k, (one, call) in enumerate(zip(made, listened, strict=True)):
                heard = call.get()
                spent["L4"] += one["seconds"]["job"] + heard["seconds"]["job"]
                said = {row["file"]: row["heard"] for row in heard["rows"]}
                for clip in tts_bakeoff.tabulate(wanted, one["clips"], heard["rows"]):
                    use = todo.get(clip["row"]) if clip["cell"] != "reference" else None
                    ok = use and not clip["problems"]
                    ok = ok and fresh.heard(said.get(clip["file"], ""), rows_by_use[use["id"]]["details"])
                    if ok:
                        passed[use["id"]] = {"run": ids[k], "file": clip["file"]}
        print(f"try {attempt}: {len(passed)} of {len(uses)} clips pass", flush=True)
    return passed


@app.local_entrypoint()
def regate(run: str):
    """The clips of `speech.json` of `run` whose stored transcript has every detail (`fresh.heard`), again; the
    packing then runs again at the next `build --run`. Speaks and hears nothing."""
    rows = {row["id"]: row for row in load(run, "rows.json")}
    said, state = load(run, "speech.json"), left(run)
    heard = {}
    for sub in {one["run"] for one in said.values()}:
        heard |= {(sub, row["file"]): row["heard"] for row in load(sub, "recognition.json")["rows"]}
    kept = {
        use: one
        for use, one in said.items()
        if fresh.heard(heard.get((one["run"], one["file"]), ""), rows[use.rsplit("-", 1)[0]]["details"])
    }
    save(run, "speech.json", kept)
    save(run, "state.json", {k: v for k, v in state.items() if k != "packed"} | {"speech": len(kept)})
    print(f"{len(kept)} of {len(said)} clips pass", flush=True)


@app.local_entrypoint()
def build(
    count: int = 400,
    voices_count: int = 24,
    times: int = 1,
    dev: float = 0.02,
    real: float = 0.30,
    cv: float = 0.6,
    archives: int = 0,
    each: int = 0,
    clips: str = "",
    batch: int = SPEAK,
    chunk: int = 1000,
    seed: int = 0,
    parts: int = 3,
    minutes: int = 120,
    run: str = "",
    redo: bool = False,
):
    """Starts `drive` on Modal and returns: the build goes on when this process ends (`modal run --detach`)."""
    run = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = drive.spawn(**locals())
    print(
        f"run {run}: function call {call.object_id}; follow it with `modal app logs`, the state is {TASK}/{run}/",
        flush=True,
    )


@app.function(image=driver, timeout=86400, cpu=2, memory=4096, volumes=side.PRIVATE["volumes"])
def drive(
    count, voices_count, times, dev, real, cv, archives, each, clips, batch, chunk, seed, parts, minutes, run, redo
) -> dict:
    """The build of `count` utterances (see the head of this file), one stage after the other; the state of each is
    kept below `{TASK}/{run}/`, so a call with the same `run` goes on where the last one ended (`redo`: the speech
    again). A recorded turn is a candidate of `clips` (the run of an earlier fetch on the private volume, which
    needs no download) or of a fetch that is made now: Common Voice for the share `cv` of them and ReazonSpeech
    for the rest, from `archives` archives (0: as many as 400 candidates an archive need)."""
    state, spent = left(run), {"L4": 0.0, "H200": 0.0, "fetch": 0.0}
    spent |= state.get("spent", {})
    if redo:
        state = {k: v for k, v in state.items() if k not in ("speech", "packed")}
    shares = tomllib.loads((CONFIGS / "data" / "user_side.toml").read_text(encoding="utf-8"))["mix"]
    wanted_real = round(count * real / ANSWERED)  # a recorded turn survives the answer check with ANSWERED
    yields = state.get("yields", {})
    print(f"run {run}: {count} utterances, {wanted_real} recorded turns", flush=True)

    if "rows" not in state:  # recorded turns, texts and the overlap check
        marks = evaluation()
        recorded = []
        if wanted_real:
            asked = {
                "common-voice": math.ceil(wanted_real * cv * EXTRA),
                "reazonspeech": math.ceil(wanted_real * (1 - cv) * EXTRA),
            }
            rs_archives = archives or max(1, -(-asked["reazonspeech"] // PER_ARCHIVE)) * bool(asked["reazonspeech"])
            if not clips:
                clips = run
                options, _ = bake.host("L4", 60 * minutes)
                fetched = (
                    side.fetch_job.with_options(**options)
                    .spawn(
                        run,
                        time.time() + 60 * minutes,
                        asked["common-voice"],
                        each,
                        asked["reazonspeech"],
                        seed,
                        True,
                        max(rs_archives, 1),
                    )
                    .get()
                )
                spent["fetch"] += fetched["seconds"]["job"]
                yields |= {"supply": fetched["common_voice"], "kept": fetched["kept"], "archives": rs_archives}
            found = json.loads(b"".join(data.read_file(f"user-side/{clips}/clips.json")))
            yields["recorded clips gated"] = len(found)
            found = [clip for clip in found if not fresh.overlaps(clip["text"], marks)]
            fresh.guard([clip["text"] for clip in found], marks)
            yields["recorded after overlap"] = len(found)
            for number, clip in enumerate(found[:wanted_real]):
                details_of = [
                    {"type": d["type"], "surface": d["answer"][0], "forms": d["answer"]}
                    for d in real_sets.details(clip["text"])
                ]
                recorded.append(
                    clip | {"id": f"r{number:06d}", "details": details_of, "pair": None, "frame": None, "topic": None}
                )
        rows, redrawn = details.questions(count - len(recorded), seed, lambda text: bool(fresh.overlaps(text, marks)))
        fresh.guard([row["text"] for row in rows], marks)
        for row in rows:
            row["source"] = "synthetic"
        yields |= {"questions drawn": len(rows) + redrawn.get("overlap", 0), "questions after overlap": len(rows)}
        yields["statistics"] = statistics(rows)
        rows += recorded
        state |= {"rows": True, "clips": clips}
        save(run, "rows.json", rows)
        save(run, "todo.json", [{"id": row["id"], "text": row["text"]} for row in rows])
        state["yields"] = yields
        save(run, "state.json", state | {"spent": spent})
    rows = load(run, "rows.json")

    if "answers" not in state:  # the teacher
        persona = (CONFIGS / "persona_ja.txt").read_text(encoding="utf-8")
        deadline = time.time() + 60 * minutes
        done = answer_job.with_options(timeout=60 * minutes).spawn(run, deadline, persona).get()
        spent["H200"] += done["seconds"]["job"]
        state["answers"] = {"seconds": done["seconds"], "tokens": done["tokens"]}
        save(run, "state.json", state | {"spent": spent})
    answers = load(run, "answers.json")
    kept = [row for row in rows if fresh.covers(answers[row["id"]]["text"], row["details"])]
    by_source = Counter(row["source"] for row in rows), Counter(row["source"] for row in kept)
    yields["answers repeat every detail"] = {name: [by_source[1][name], by_source[0][name]] for name in by_source[0]}
    print(f"answers: {len(kept)} of {len(rows)} repeat every detail", flush=True)

    registry_names = fresh.train_voices(CONFIGS / "voices.jsonl", voices_count, seed)
    synthetic = [row for row in kept if row["source"] == "synthetic"]
    uses = fresh.plan(synthetic, registry_names, shares, times, seed, dev)
    uses += fresh.recorded([r for r in kept if r["source"] != "synthetic"], times, seed, dev)
    by_row = {row["id"]: row for row in rows}
    rows_by_use = {
        use["id"]: {"id": use["id"], "voice": use["voice"], "kind": "question", "display": by_row[use["row"]]["text"]}
        | {
            "text": by_row[use["row"]]["text"],
            "reading": "",
            "target": "",
            "yomi": "",
            "details": by_row[use["row"]]["details"],
        }
        for use in uses
        if use["kind"] != "real"
    }
    if "speech" not in state:  # the voices and the recognizer's gate
        said = synthesize(
            run,
            registry_names,
            [u for u in uses if u["kind"] != "real"],
            rows_by_use,
            seed,
            parts,
            chunk,
            batch,
            minutes,
            spent,
        )
        save(run, "speech.json", said)
        state["speech"] = len(said)
        save(run, "state.json", state | {"spent": spent})
    said = load(run, "speech.json")
    if strange := fresh.strangers(uses, said):
        sys.exit(f"{len(strange)} clips were spoken in other voices: give the options the run was started with")
    uses = [use for use in uses if use["kind"] == "real" or use["id"] in said]
    yields["clips pass the recognizer"] = [len(said), len(rows_by_use)]
    pairs = Counter((by_row[use["row"]]["pair"] or {}).get("id") for use in uses if use["kind"] != "real")
    final = []
    for use in uses:
        row = by_row[use["row"]]
        where = {"root": f"{builds.ROOT}/{state['clips']}", "file": row.get("file")} if use["kind"] == "real" else {}
        if use["kind"] != "real":
            where = {"root": f"{volume.RUNS_MOUNT}/{TASK}/{said[use['id']]['run']}", "file": said[use["id"]]["file"]}
        pair = row["pair"] if row["pair"] and pairs[row["pair"]["id"]] == 2 * times else None
        final.append(
            use
            | where
            | {k: row.get(k) for k in ("text", "source", "details", "frame", "topic", "speech")}
            | {"pair": pair}
        )
    save(run, "uses.json", final)
    if "packed" not in state:
        packs, plans = [], []
        for split in ("train", "dev"):
            mine = [use for use in final if use["split"] == split]
            plans += [(f"{split}-{k // SHARD:03d}", mine[k : k + SHARD]) for k in range(0, len(mine), SHARD)]
        options, _ = bake.host("L4", 60 * minutes)
        for start in range(0, len(plans), parts):  # at most `parts` GPU containers at a time
            calls = [
                pack_job.with_options(**options).spawn(
                    run, time.time() + 60 * minutes, name, part, [answers[u["row"]]["ids"] for u in part]
                )
                for name, part in plans[start : start + parts]
            ]
            packs += [call.get() for call in calls]
        spent["L4"] += sum(one["seconds"] for one in packs)
        state["packed"] = packs
        save(run, "state.json", state | {"spent": spent})
    packs = state["packed"]
    usd = {"L4": price("L4"), "H200": price("H200"), "fetch": price("L4")}
    cost = {name: round(seconds * usd[name], 2) for name, seconds in spent.items()}
    summary = {"run": run, "yields": yields, "packed": packs, "seconds": spent, "usd": cost}
    summary |= {"utterances": len(final), "hours": round(sum(one["hours"] for one in packs), 3)}
    save(run, "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary
