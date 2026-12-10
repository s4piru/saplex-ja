"""Run an engine offline over the items of JA-FDB-mini and keep what the scoring needs (docs/spec/06-evaluation.md).

`main` runs in a cloud job that has the engine's packages, the model volume and the volume of the runs."""

import io
import json
import random
from pathlib import Path

import numpy as np

from saplex.eval import chain, overlap, scoring, tasks
from saplex.serve.relay import SPEECH_PEAK

SEED = 0  # of every conversation


def trace(engine, item) -> dict:
    """One conversation of the open `engine` over the whole frames of the item's `pcm`: the item without its audio,
    with `loud`, whether the agent's frame was audible (1 or 0), and `text`, what its tokens write.

    An item with a `clip` is one of overlapping speech: the clip is added to what the engine hears from the
    frame on at which `overlap.trigger` fires, once. The trace has that frame as `at` (None: it never fired),
    the whole frames of the clip as `clip_frames`, and `text_at`, the characters written before it."""
    n, text = engine.frame_samples, getattr(engine, "token_text", str)
    clip, at, before = item.get("clip"), None, None
    engine.start(SEED)
    loud, said = [], []
    for frame in range(item["pcm"].size // n):
        heard = item["pcm"][frame * n : (frame + 1) * n]
        if clip is not None and at is None and overlap.trigger(loud, item["end"]):
            at, before = frame, sum(map(len, said))
        if at is not None and (frame - at + 1) * n <= clip.size:
            heard = heard + clip[(frame - at) * n : (frame - at + 1) * n]
        out = engine.step(heard)
        loud.append(int(np.abs(out.pcm).max() > SPEECH_PEAK))
        said += [] if out.token is None else [text(out.token)]
    found = {key: value for key, value in item.items() if not isinstance(value, np.ndarray)}
    found |= {"at": at, "clip_frames": clip.size // n, "text_at": before} if clip is not None else {}
    watched = getattr(engine, "frames", None)
    return found | {"loud": loud, "text": "".join(said)} | ({"frames": watched} if isinstance(watched, list) else {})


def dev_items(folders, count, paused) -> list[dict]:
    """`count` items for E3 and E7 and then `paused` items for E1, each kind spread over the records with one
    turn of each side in the split `dev` of the shards of `folders` on the volume of the runs, but those whose
    user's turn has a thinking pause of its own (`tasks.item` knows of none). Every item has
    `reference`, the answer of its record; the pause of an item of E1 has a length of E1, drawn with SEED."""
    import soundfile

    from saplex.cloud import japanese, volume
    from saplex.datagen.shards import read_shard
    from saplex.stream import Spec

    spec, tokens = Spec.from_first_id(), japanese.vocabulary()
    shards = [shard for folder in folders for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar"))]
    records = (one for shard in shards for one in read_shard(shard))
    single = [
        one
        for one in records
        if one["meta"].split == "dev"
        and one["fed"].tolist().count(spec.se) == 1
        and not any(event.get("pause") for event in one["meta"].events if event["type"] == "user_turn")
    ]
    chance, out = random.Random(SEED), []
    plain, more = (japanese.spread(single, wanted) if wanted else [] for wanted in (count, paused))
    for record, pause in [(one, 0) for one in plain] + [(one, chance.randint(*tasks.PAUSE)) for one in more]:
        both, rate = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
        if rate != 24000:
            raise ValueError(f"{record['meta'].id}: the audio has {rate} Hz, expected 24000")
        reference = japanese.text(tokens, [token for token in record["fed"].tolist() if token < spec.pad])
        out.append(tasks.item(record, both[:, 0], pause) | {"reference": reference})
    return out


def barged_items(folders, plain, count, clips=None, items=None) -> tuple[list[dict], int]:
    """The items of E4 for `count` of the traces `plain` of items without a pause, spread over them, and how many
    these are. An item is made where the answer of the trace can be interrupted (`overlap.interruptible`): the
    user speaks the question of the next item of the same voice into the answer, and `until` is the frame
    behind that answer in the trace. With `clips`, pairs of a name and samples, the items of E5: the user says
    one of them into the answer, each item the next one, where the answer lasts a take-over's length behind it.
    `items` are the items without a pause of `folders`, where they are read already."""
    from saplex.cloud import japanese

    items = items or dev_items(folders, 10**9, 0)
    place = {item["id"]: at for at, item in enumerate(items)}
    wanted = japanese.spread([trace for trace in plain if not trace["pause"]], count)
    made = []
    for trace in wanted:
        item = items[place[trace["id"]]]
        if clips:
            name, clip = clips[len(made) % len(clips)]
            if overlap.interruptible(trace, clip.size // tasks.FRAME + scoring.LEAST):
                made.append(tasks.overlapped(item, clip, name))
            continue
        if not overlap.interruptible(trace):
            continue
        later = items[place[trace["id"]] + 1 :] + items[: place[trace["id"]]]
        other = next(other for other in later if other["voice"] == item["voice"])
        made.append(tasks.barged(item, other) | {"until": overlap.answer(trace)[1]})
    return made, len(wanted)


def backchannel_clips(bank) -> list[tuple[str, np.ndarray]]:
    """The user's backchannels of the bank `bank` (`configs/backchannels.json`) for E5, the first clip of each that
    has one: its file and the samples in which it sounds (`saplex.datagen.backchannel.sound`). The bank has voices
    of `train` alone, so the clip of an item is not in the voice of its question."""
    import soundfile

    from saplex.cloud import volume
    from saplex.datagen import backchannel

    made = []
    for files in filter(None, json.loads(Path(bank).read_text(encoding="utf-8"))["u"].values()):
        pcm, rate = soundfile.read(Path(volume.RUNS_MOUNT, files[0]), dtype="float32")
        if rate != 24000:
            raise ValueError(f"{files[0]} has {rate} Hz, expected 24000")
        start, stop = backchannel.sound(pcm)
        made.append((files[0], pcm[start:stop]))
    return made


def monologue_items(folders, count) -> list[dict]:
    """`count` items of E2, spread over the records with a monologue in the split `dev` of the shards of `folders`
    (stage 4b; the variants of a dialogue have other silences between its sentences)."""
    import soundfile

    from saplex.cloud import japanese, volume
    from saplex.datagen.shards import read_shard

    shards = [shard for folder in folders for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar"))]
    made = []
    for record in (one for shard in shards for one in read_shard(shard) if one["meta"].split == "dev"):
        both, _ = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
        made.append(tasks.monologue(record, both[:, 0]))
    return japanese.spread([item for item in made if item], count)


def chain_items(folders, count, turns) -> list[dict]:
    """`count` conversations of E11, spread over those that the records with one turn of each side in the split
    `dev` of `folders` give: `turns` questions of one voice after the other. `clips` are the questions as the
    synthesis left them below the folder of their record (`line/<voice>/<dialogue>-00.wav`: no room tone), each
    cut to where it sounds, and `ids` their records."""
    import soundfile

    from saplex.cloud import japanese, volume
    from saplex.datagen import backchannel
    from saplex.datagen.shards import read_shard
    from saplex.stream import Spec

    spec, voices = Spec.from_first_id(), {}
    for folder in folders:
        for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar")):
            for one in read_shard(shard):
                meta = one["meta"]
                clip = Path(volume.RUNS_MOUNT, folder, "line", meta.user_voice, f"{meta.id.split('-')[1][-4:]}-00.wav")
                if meta.split == "dev" and one["fed"].tolist().count(spec.se) == 1 and clip.exists():
                    voices.setdefault(meta.user_voice, []).append((meta.id, clip))
    groups = [rows[k : k + turns] for rows in voices.values() for k in range(0, len(rows) - turns + 1, turns)]
    made = []
    for group in japanese.spread(groups, count):
        clips = []
        for name, file in group:
            pcm, rate = soundfile.read(file, dtype="float32")
            if rate != 24000:
                raise ValueError(f"{name}: the clip has {rate} Hz, expected 24000")
            clips.append(pcm[slice(*backchannel.sound(pcm))])
        made.append({"ids": [name for name, _ in group], "clips": clips})
    return made


def heard_items(folder, count, turns) -> list[dict]:
    """`count` conversations of E11 in other voices than those of the records: the audio files of `folder`, in
    the order of their names, `turns` after one another. ffmpeg reads each as 24 kHz mono, and it is cut to where
    it sounds; `ids` are the names of the files."""
    import subprocess

    from saplex.datagen import backchannel

    files = sorted(path for path in Path(folder).iterdir() if path.suffix in (".wav", ".mp3"))[: count * turns]
    clips = []
    for file in files:
        command = ["ffmpeg", "-v", "error", "-i", str(file), "-f", "f32le", "-ac", "1", "-ar", "24000", "-"]
        pcm = np.frombuffer(subprocess.run(command, check=True, capture_output=True).stdout, np.float32)
        clips.append(pcm[slice(*backchannel.sound(pcm))])
    groups = range(0, len(files) - turns + 1, turns)
    return [{"ids": [file.name for file in files[k : k + turns]], "clips": clips[k : k + turns]} for k in groups]


def judged(traces, own, ask) -> dict:
    """E7 for `traces`: path A are the answers `own` of the frozen thinker through its own ear, by id, path B the
    text of the traces. `ask` gives the judge's reply to every question of `scoring.blind`, which hides the path.
    Returns the scores as `E7` and, as `rows`, the id, the path and the verdict of every question."""
    references = {trace["id"]: trace["reference"] for trace in traces}
    items = tasks.e7(references, {"A": own, "B": {trace["id"]: trace["text"] for trace in traces}})
    asked, key = scoring.blind(items, SEED)
    verdicts = [reply.strip().lower().startswith("yes") for reply in ask(asked)]
    rows = [[name, path, verdict] for (name, path), verdict in zip(key, verdicts, strict=True)]
    return {"E7": scoring.e7(items, key, verdicts), "rows": rows}


def main(
    engine,
    folders,
    count,
    paused,
    out,
    barged=0,
    plain="",
    backs=0,
    bank="",
    monologues=0,
    chains=None,
    plan=None,
    gate=None,
) -> dict:
    """The traces of `engine` over `dev_items`, written to `out` as `traces.json`, and their scores on E1 and E3,
    returned and written as `result.json`. With `barged`, the traces of that many items of E4 instead, and the
    score on E4: `plain` is the folder of a run of this engine over the items without a pause. With `backs`, as
    many items of E5 from `plain`, with the user's backchannels of the bank `bank`; with `monologues`, as many
    items of E2 from the records of stage 4b in `folders`. With `chains`, `[conversations, turns, how]`, the
    conversations of E11 (`chain_items`, `chain.converse`) once for every entry of `how`, in one open engine, and
    the score of each on E11. An entry names what is other than served: `gap`, the seconds between two questions
    in the place of the closed loop, `lead`, the seconds of silence before the first one, `data`, a folder of
    audio files to ask in the place of the questions of `dev` (`heard_items`), `gain`, the dB by which the user is
    louder, `count`, its conversations where they are fewer, and what `PaperJaEngine.tune` takes. A trace has
    `peaks`, the peak of every question in dBFS. With `plan`, the runs of that plan instead, stored sets and
    these modes in one open engine (`saplex.eval.plan.main`); `gate` names the gate that reads a sealed set."""
    if plan:
        from saplex.eval import plan as planned  # it reads the items with the functions above

        return planned.main(engine, folders, plan, out, bank, gate)
    out, candidates = Path(out), 0
    if chains:  # every question is read before the engine is opened
        own = chain_items(folders, *chains[:2]) if not all("data" in how for how in chains[2]) else []
        counts = [how.get("count", chains[0]) for how in chains[2]]
        items = [
            heard_items(how["data"], count, chains[1]) if "data" in how else own[:count]
            for how, count in zip(chains[2], counts, strict=True)
        ]
    elif barged or backs:
        before = json.loads((Path(plain) / "traces.json").read_text(encoding="utf-8"))
        items, candidates = barged_items(folders, before, barged or backs, backchannel_clips(bank) if backs else None)
    elif monologues:
        items = monologue_items(folders, monologues)
    else:
        items = dev_items(folders, count, paused)
    out.mkdir(parents=True, exist_ok=True)
    engine.open()
    if chains:
        ours = ("gap", "lead", "data", "gain", "count")  # what is not of the engine
        traces, tunes = [], any(set(how) - set(ours) for how in chains[2])
        for how, asked in zip(chains[2], items, strict=True):
            if tunes:
                engine.tune(**{key: value for key, value in how.items() if key not in ours})
            timing = {key: round(how[key] / scoring.SECONDS) for key in ("gap", "lead") if key in how}
            for item in asked:
                clips = [clip * 10 ** (how.get("gain", 0) / 20) for clip in item["clips"]]
                peaks = [round(20 * float(np.log10(np.abs(clip).max())), 1) for clip in clips]
                found = chain.converse(engine, clips, **timing)
                traces.append(found | {"ids": item["ids"], "how": how, "peaks": peaks})
    else:
        traces = [trace(engine, item) for item in items]
    engine.close()
    result = {"engine": engine.name}
    if chains:
        result["E11"] = [{"how": how} | chain.e11([one for one in traces if one["how"] == how]) for how in chains[2]]
    elif barged:
        result |= {"E4": overlap.e4(traces, candidates)}
    elif backs:
        result |= {"E5": overlap.e5(traces, candidates)}
    elif monologues:
        result |= {"E2": overlap.e2(traces)}
    else:
        result |= {"E1": scoring.e1(traces), "E3": scoring.e3(traces)}
    (out / "traces.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
