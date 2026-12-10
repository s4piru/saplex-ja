"""Head data (task M7-D2; docs/spec/03-data-pipeline.md, "Head data").

    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::write --count 240
                             the head hears user turns of the manifest's records and Gemma writes the readings
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::speak --run <run id of write>
                             the agent's voice says the readings; they are heard and timed
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::build --run <run id of write> --audio <run id of speak>
                             the head records, every turn with a script delegated: the set `<run id of write>`
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::label --data <set> --pack M4-03/20261208T103018Z
                             how much each script lowers the loss of that mouth on its reading
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::build --run <..> --audio <..> --labels <run id of label>
                             the set `<run id of write>-<run id of label>`: the mouth answers by itself where the
                             script helps it by less than --margin (or, with --alone, where its loss without the
                             script is below that)
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::build --run <..> --audio <..> --tag <tag>
                             the set `<run id of write>-<tag>` (with --labels, `<..>-<run id of label>-<tag>`): the
                             same plan built again, with the SE drawn from `configs/data/timeline.toml` as it is now
    SAPLEX_TASK=M7-D2 modal run scripts/head_data.py::users --count 360
                             the user's turns of the pool `recall`: a statement, then a question about one detail
    SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::served
                             `hear` against the served head: the dev fact items of run M7-D1/20261210T052200Z

`write` takes the folders of `--stages` of `--manifest` (`configs/data/user_side_mix.json`: a later manifest
brings its new folders), or those of `--folders`, but no source record that the plans of the runs `--after` hold
(another set of the same folders), on one H200 that holds the thinker, as the head, and Gemma. A
folder of the fresh questions of stage 1b (`M7-B4/<run>/train-NNN`) gives records of the pool `fact`: its plain
utterances for which the head's script has a number or a name; a run of `users` (`M7-D2/<run>`) gives records
of the pool `recall` whose question the head's script answers. The sets lie on the private data volume,
`head/<set>/shards/` with `records.json` (`saplex.cloud.head_data.ROOT`): a trainer names one as
`/data/head/<set>`. Every job goes on from what an earlier start of its run wrote; `build` and `label` refuse
parts that another start made with other arguments, or before `build.json` and `label.json` were kept.
"""

import json
import time
from collections import Counter
from pathlib import Path

import modal
import replay
import tts_bakeoff as bake
import user_side as side

from saplex.cloud import commonvoice, japanese, tts_bakeoff, voice_bank, volume
from saplex.cloud import head_data as builds
from saplex.cloud import user_side as parted
from saplex.datagen import encode, voices
from saplex.datagen.user_side import LEFT_OUT, stage_data
from saplex.stream import Spec

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
TASK = bake.TASK
BANK = "/root/backchannels.json"
MEASURED = "M7-D1/20261210T052200Z"  # the served head on the dev fact sets (`saplex.cloud.delegated.stopped`)
CORES, GIB = 8, 96  # the host of the H200, as a trainer's: the weights of a model pass through its memory
H200 = {"gpu": "H200", "cpu": (CORES, CORES), "memory": (1024 * GIB, 1024 * GIB)}

runs, data = bake.runs, side.data
# The extras `thinker` and `textgen`, with FLAC for the audio of the source records.
writer = side.image(
    "torch==2.8.0",
    "transformers==5.12.1",
    "huggingface_hub==1.14.0",
    "tokenizers==0.22.2",
    "safetensors==0.7.0",
    "soundfile==0.14.0",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
).add_local_python_source("user_side", "train_thinker")
composer = side.codec.add_local_python_source("user_side").add_local_file(CONFIGS / "backchannels.json", BANK)
writer, composer = (one.add_local_file(LEFT_OUT, "/configs/data/left_out.json") for one in (writer, composer))
app = modal.App("saplex-head-data", tags={"task": TASK})
app.include(bake.app)  # the synthesis, the recognition and the second hearing of the readings


@app.function(image=writer, **(side.PRIVATE | H200))
def write_job(run: str, attempt: str, deadline: float, persona: str, names: list, count: int, seed: int, after: list):
    out = Path(volume.RUNS_MOUNT, TASK, run)
    volume.claim(out / f"attempt-write-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    plans = [json.loads((out.parent / one / "plan.json").read_text(encoding="utf-8")) for one in after]
    taken = {(plan["folder"], plan["id"]) for one in plans for plan in one}
    timing = side.table("timeline")
    return builds.write(out, runs.commit, deadline, side.LOCK, persona, names, count, seed, timing, taken)


@app.function(image=writer, **(side.PRIVATE | H200))
def served_job(run: str, attempt: str, deadline: float, persona: str, names: list, measured: str) -> dict:
    from saplex.eval import sets
    from saplex.serve.engines.head import Beside, Head
    from saplex.serve.protocol import SAMPLE_RATE

    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run)
    volume.claim(out / f"attempt-served-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    stored = json.loads(Path(volume.RUNS_MOUNT, measured, "result.json").read_text(encoding="utf-8"))["items"]
    homes = (Path(volume.RUNS_MOUNT, "M7-A1", "sets"), Path(commonvoice.MOUNT, "sets"))  # synthetic, recorded
    found = [next(home / name for home in homes if (home / name / "index.json").exists()) for name in names]
    items = [(path.name, item) for path in found for item in sets.load(path)["items"]]
    thinker, tok, extractor = japanese.load(False)
    head = Head(thinker, tok, extractor, persona)
    head.open()
    rows = builds.served(Beside(head, lambda token: None, SAMPLE_RATE), items, stored)
    (out / "served.json").write_text(json.dumps({"measured": measured, "items": rows}), encoding="utf-8")
    runs.commit()
    return {"items": rows, "seconds": time.time() - began}


@app.function(image=writer, **(side.PRIVATE | H200))
def label_job(run: str, attempt: str, deadline: float, persona: str, name: str, pack: str) -> dict:
    import train_thinker as trainer

    from saplex.train import thinker_data

    began, out = time.time(), Path(volume.RUNS_MOUNT, TASK, run)
    volume.claim(out / f"attempt-label-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    model, tok, _ = trainer.loaded(False, pack)
    alone = tok(thinker_data.PERSONA.format(persona)).input_ids
    made = builds.label(out, runs.commit, deadline, model.eval(), alone, name, pack, trainer.SPEC, japanese.PAD)
    return made | {"seconds": time.time() - began}


@app.function(image=composer, **side.PRIVATE)
def build_job(name: str, attempt: str, deadline: float, run: str, audio: str, selves: list, seed: int) -> dict:
    began, folder, out = time.time(), Path(volume.RUNS_MOUNT, TASK), Path(builds.ROOT, name)
    volume.claim(folder / run / f"attempt-build-{name}-{attempt}", runs.commit)
    volume.check_deadline(deadline)
    timing = side.table("timeline")  # the SE of every turn, as the composed dialogues draw theirs
    told = {"run": run, "audio": audio, "seed": seed, "selves": sorted(list(one) for one in selves)}
    told["se_offset"] = timing["se_offset"]
    builds.started(out / "build.json", told, out / "shards")
    where = side.device()

    def load(path):
        return json.loads((folder / path).read_text(encoding="utf-8"))

    def stream():
        return encode.streaming(volume.snapshot(encode.REPO) / encode.FILE, where)

    plans, rows, heard = load(f"{run}/plan.json"), load(f"{run}/rows.json"), load(f"{audio}/recognition.json")["rows"]
    clips = tts_bakeoff.tabulate(rows, load(f"{audio}/synthesis.json")["clips"], heard)
    found = {clip["row"]: clip | {"file": f"{audio}/{clip['file']}"} for clip in clips if clip["cell"] == "line"}
    words = {f"{audio}/{row['file']}": row["words"] for row in heard}
    spans = {f"{audio}/{row['file']}": row["spans"] for row in load(f"{audio}/alignment.json")["rows"]}
    bank = json.loads(Path(BANK).read_text(encoding="utf-8"))["a"]
    fillers = {
        item: [(ids, replay.read_wav(Path(volume.RUNS_MOUNT, file))) for file in bank[item]]
        for item, ids in load(f"{run}/fillers.json").items()
    }
    with stream() as step:
        test = encode.encode(step, *encode.tone())
    gen = {"audio": f"{TASK}/{audio}", "scripts": f"{TASK}/{run}", "moshi": "0.2.13"}
    by_id, chosen, done = {row["id"]: row for row in rows}, {tuple(one) for one in selves}, []
    for at in range(0, len(plans), builds.PART):  # a restart skips the parts that are written
        volume.check_deadline(deadline)

        def make(numbers, at=at):
            counts, made = Counter(), []
            for one in builds.build(
                plans[at : at + builds.PART],
                by_id,
                found,
                words,
                spans,
                lambda file: replay.read_wav(folder / file),
                fillers,
                chosen,
                Spec.from_first_id(),
                timing,
                stream,
                side.flac,
                gen,
                japanese.vocabulary(),
                seed,
                at,
                counts,
            ):
                made.append([one["meta"].id, one["meta"].split, one["meta"].user_voice, one["meta"].frames])
                yield one
            numbers |= {
                "counts": dict(counts),
                "manifest": [row[:3] for row in made],
                "frames": [row[3] for row in made],
            }

        shard = out / "shards" / f"{at // builds.PART:06d}.tar"
        done.append(parted.part(shard, shard.with_suffix(".json"), make, test))
        data.commit()
    counts = sum((Counter(one["counts"]) for one in done), Counter())
    merged = {key: [item for one in done for item in one[key]] for key in ("manifest", "frames")}
    merged |= {"counts": dict(counts), "run": run, "audio": audio, "selves": len(chosen)}
    (out / "records.json").write_text(json.dumps(merged), encoding="utf-8")
    data.commit()
    return {"counts": dict(counts), "frames": sum(merged["frames"]), "seconds": time.time() - began, "device": where}


def usd(gpu, cores, gib) -> float:
    return japanese.price(json.loads(bake.PRICES.read_text(encoding="utf-8")), cores, gib, gpu)


def stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


@app.local_entrypoint()
def write(
    manifest: str = str(CONFIGS / "data" / "user_side_mix.json"),
    stages: str = "2,3b",
    folders: str = "",
    count: int = 240,
    seed: int = 0,
    minutes: int = 30,
    run: str = "",
    after: str = "",
):
    names = [name for stage in stages.split(",") for name in stage_data(f"{manifest}:{stage}").split(",")]
    names = folders.split(",") if folders else names
    run, price = run or side.begin(), usd("H200", CORES, GIB)
    persona = (CONFIGS / "persona_ja.txt").read_text(encoding="utf-8").strip()
    print(f"run {run}: {len(names)} folders, at most ${60 * minutes * price:.2f} at list price")
    job, last = write_job.with_options(timeout=60 * minutes), time.time() + 60 * minutes - 120
    after = after.split(",") if after else []
    made = bake.patient(lambda attempt: job.spawn(run, attempt, last, persona, names, count, seed, after))
    seconds = sum(made["seconds"].values())
    print(json.dumps(made, ensure_ascii=False))
    print(f"Run `{run}`: {seconds:.0f} s, ${seconds * price:.2f} at list price")


@app.local_entrypoint()
def speak(run: str, gpu: str = "L4", batch: int = 16, minutes: int = 60, audio: str = ""):
    rows = json.loads(b"".join(runs.read_file(f"{TASK}/{run}/rows.json")))
    who = next(iter(voices.load(CONFIGS / "voices.jsonl").values()))
    agent = voice_bank.voice("a", who.seed, who.description)
    options, price = bake.host(gpu, 60 * minutes)
    audio, started = audio or side.begin(), time.time()
    last = started + 60 * minutes
    print(f"run {audio}: {len(rows)} lines, at most ${60 * minutes * price:.2f} a job at list price")
    # The synthesis goes on from what an earlier start of the run (`--audio`) wrote and stops after four fifths
    # of the time; the clips it made are heard.
    cells = [voice_bank.cell("line", agent, 1, rows)]
    clips = bake.synthesize_job.with_options(**options).spawn(audio, started + 48 * minutes, [agent], cells, batch)
    clips = clips.get()
    heard, _ = bake.hear(rows, clips, gpu, batch, last)
    passed = [
        clip
        for clip in tts_bakeoff.tabulate(rows, clips["clips"], heard["rows"])
        if clip["cell"] == "line" and clip["passes"]
    ]
    second = bake.left(audio, "alignment") or bake.again(rows, passed, audio, gpu, batch, last)
    seconds = sum(one["seconds"]["job"] for one in (clips, heard, second))
    print(
        f"Run `{audio}`: {len(passed)} of {len(rows)} lines pass; {seconds:.0f} s, ${seconds * price:.2f} at list price"
    )


@app.local_entrypoint()
def build(
    run: str,
    audio: str,
    labels: str = "",
    margin: float = 0.0,
    alone: float = 0.0,
    seed: int = 0,
    tag: str = "",
    gpu: str = "L4",
    minutes: int = 60,
):
    selves, name = [], run
    if labels:
        found = json.loads(b"".join(runs.read_file(f"{TASK}/{labels}/labels.json")))
        selves, name = builds.margins(found["turns"], margin, alone or None), f"{run}-{labels}"
    name += f"-{tag}" if tag else ""  # another set of the same plan: with another timeline, say
    options, price = bake.host(gpu, 60 * minutes)
    print(f"set {name}: {len(selves)} turns by the mouth itself, at most ${60 * minutes * price:.2f} at list price")
    job, last = build_job.with_options(**options), time.time() + 60 * minutes - 60
    made = bake.patient(lambda attempt: job.spawn(name, attempt, last, run, audio, selves, seed))
    hours = encode.SAMPLES * made["frames"] / encode.RATE / 3600
    print(json.dumps(made["counts"], ensure_ascii=False, sort_keys=True))
    print(f"Set `{name}`: {hours:.2f} h, {made['seconds']:.0f} s on {made['device']}, ${made['seconds'] * price:.2f}")


@app.local_entrypoint()
def label(data: str, pack: str = "M4-03/20261208T103018Z", minutes: int = 30, run: str = ""):
    run, price = run or side.begin(), usd("H200", CORES, GIB)
    persona = (CONFIGS / "persona_ja.txt").read_text(encoding="utf-8").strip()
    print(f"run {run}: the set {data} read by {pack}, at most ${60 * minutes * price:.2f} at list price")
    job, last = label_job.with_options(timeout=60 * minutes), time.time() + 60 * minutes - 120
    made = bake.patient(lambda attempt: job.spawn(run, attempt, last, persona, data, pack))
    print(json.dumps(made))
    print(f"Run `{run}`: {made['seconds']:.0f} s, ${made['seconds'] * price:.2f} at list price")


@app.local_entrypoint()
def served(sets: str = "facts-dev-voices,facts-common-voice-dev", measured: str = MEASURED, minutes: int = 20):
    run, price = side.begin(), usd("H200", CORES, GIB)
    persona = (CONFIGS / "persona_ja.txt").read_text(encoding="utf-8").strip()
    print(f"run {run}: the items of {sets} against {measured}, at most ${60 * minutes * price:.2f} at list price")
    job, last = served_job.with_options(timeout=60 * minutes), time.time() + 60 * minutes - 120
    made = bake.patient(lambda attempt: job.spawn(run, attempt, last, persona, sets.split(","), measured))
    for paused in (True, False):
        rows = [row for row in made["items"] if bool(row["pauses"]) == paused]
        stops = sorted(n for row in rows for n in row["stopped"])
        print(f"{'with' if paused else 'without'} a pause: {sum(row['same'] for row in rows)} of {len(rows)} the same;")
        print(f"  differ: {[(row['id'], row['tokens'], row['stored']) for row in rows if not row['same']]}")
        print(f"  tokens of the scripts that the user went on behind: {stops}")
    print(f"Run `{run}`: {made['seconds']:.0f} s, ${made['seconds'] * price:.2f} at list price")


@app.local_entrypoint()
def users(
    count: int = 360, voices_count: int = 157, seed: int = 0, parts: int = 2, batch: int = 24, minutes: int = 60, run=""
):
    """The user's turns of the pool `recall`, the run `M7-D2/<run>` that `write --folders` names: `count`
    statements of the generator of M7-B4's questions with the question that asks back one of their details
    (`saplex.datagen.details.recalls`; no text that shares anything with the evaluation), each pair spoken by one
    designed voice of the training split, plain or through one chain, as M7-B4 spoke its questions
    (`fresh_questions.synthesize`, the recognizer's gate). `turns.json` has the records whose two turns pass. With
    `--run`, a start that ran out of time goes on, with the same arguments."""
    import fresh_questions as asked  # the synthesis of M7-B4, and what may not be shared with the evaluation
    import tomllib

    from saplex.datagen import details, fresh

    run, marks, price = run or side.begin(), asked.evaluation(), bake.host("L4", 60)[1]
    rows = details.recalls(count, seed, lambda text: bool(fresh.overlaps(text, marks)))
    fresh.guard([text for row in rows for text in (row["text"], row["question"])], marks)
    table = tomllib.loads((CONFIGS / "data" / "user_side.toml").read_text(encoding="utf-8"))
    names = fresh.train_voices(CONFIGS / "voices.jsonl", voices_count, seed)
    uses, lines = fresh.plan([row | {"pair": None} for row in rows], names, table["mix"], 1, seed), {}
    by_row = {row["id"]: row for row in rows}
    for use in uses:
        row = by_row[use["row"]]
        for k, (text, found) in enumerate(((row["text"], row["details"]), (row["question"], []))):
            lines[f"{use['id']}-{k}"] = {"id": f"{use['id']}-{k}", "voice": use["voice"], "kind": "question"}
            lines[f"{use['id']}-{k}"] |= {"display": text, "text": text, "reading": "", "target": "", "yomi": ""}
            lines[f"{use['id']}-{k}"]["details"] = found
    print(f"run {run}: {len(lines)} lines of {len(names)} voices, at most ${60 * minutes * price:.2f} a job")
    spent = Counter()
    wanted = [{"id": one, "voice": line["voice"]} for one, line in lines.items()]
    said = asked.synthesize(run, names, wanted, lines, seed, parts, 1000, batch, minutes, spent)
    records = []
    for use in uses:
        files = [said.get(f"{use['id']}-{k}") for k in (0, 1)]
        if all(files):
            row = by_row[use["row"]]
            records.append({key: use[key] for key in ("id", "voice", "kind", "seed")} | {"asked": row["asked"]})
            records[-1] |= {"texts": [row["text"], row["question"]], "details": row["details"]}
            records[-1]["files"] = [f"{TASK}/{one['run']}/{one['file']}" for one in files]
    asked.save(run, "turns.json", {"cfg": {name: table[name] for name in ("processed", "real")}, "records": records})
    types = Counter(one["asked"]["type"] for one in records)
    print(f"Run `{run}`: {len(records)} of {len(uses)} records, {dict(types)}; ${spent['L4'] * price:.2f}")
