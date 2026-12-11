"""The user side of the training data beyond one generator (task M7-A3; docs/spec/03-data-pipeline.md, "User
side"): synthetic records whose user channel is processed, and records whose user is a recorded clip.

`processed` takes the records of a shard, puts the user's channel through a chain of `saplex.datagen.augment`
and encodes it again; labels, the agent's codes and the split stay. For real speech, `speakers` and `utterances`
choose clips of Common Voice and of ReazonSpeech, `gather` keeps those that the recognizer hears as their
sentence, cut to the speech and at one level, and `real` makes records of them: the frozen thinker answered the
sentence (`saplex.datagen.textgen.given`), and its reply is spoken, timed and laid as in every other record.

The terms of both corpora forbid identifying a speaker. The speaker field of Common Voice is read in memory for
the choice; what is written is a label that says nothing about it. Audio of the clips stays on the private data
volume. No clip of a speaker or an archive that the evaluation holds out is taken (`saplex.datagen.user_side.refuse`).
"""

import hashlib
import json
import random
import zlib
from collections import ChainMap, Counter
from pathlib import Path

import numpy as np

from saplex.cloud import commonvoice, real_sets, reazon
from saplex.cloud import records as real_records
from saplex.datagen import augment, heldout, shards
from saplex.datagen.quality import check_record
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.datagen.user_side import kind, label, left_out, matched, quiet_pauses, refuse, reworked, spans, trailing
from saplex.text import charset
from saplex.text.cer import cer, normalize
from saplex.text.kana import numerals, to_kana

ROOT = f"{commonvoice.MOUNT}/user-side"  # on the private data volume: `<run id>/clips/<number>.wav`, `clips.json`
RECORDS = f"{ROOT}/records"  # records whose user is a recorded clip, on the private data volume: `<run id>[-3b]/`
PART = 400  # records of a part of a set of `real`, which is written when it is done
# The row of `configs/rights.jsonl` for the clips of each source. A third source (J-CHAT, plan v2 B1) plugs in
# here and in `scripts/user_side.py::fetch_job`, which gives `gather` its candidates like those of these two.
RIGHTS = {"common-voice": "common-voice-27.0-ja", "reazonspeech": "reazonspeech-v2-medium", "jchat": "jchat-ja"}
# ReazonSpeech has no speaker field: the evaluation would hold out whole archives (`reazon.HELD`, none today).
ARCHIVE = 0
CAPS = (4, 8, 16, 32, 64, 128)  # clips of one speaker that a build may take, at the most
LENGTH = (8, 60)  # characters of a sentence that is a user's turn
SECONDS = (1.5, 12.0)  # of its speech
GATE = 0.20  # kana CER of the recognizer against the sentence above which a clip is not used (as for a TTS user)
EDGE = 0.15  # s of a clip that stay before its first and behind its last word
LEVEL = -23.0  # dBFS of the speech of a stored clip; the chain of a record draws its level
BATCH = 8  # channels that the codec takes in one call
SIZES = (3, 6)  # exchanges of a dialogue of one recorded speaker


def order(seed, name) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def fits(sentence) -> bool:
    """Whether `sentence` can be a user's turn: of LENGTH characters, all of the set that the scripts allow."""
    return LENGTH[0] <= len(sentence) <= LENGTH[1] and charset.is_allowed_text(sentence)


def detailed(sentence) -> bool:
    """Whether `sentence` fits and has one to three details that a listener can be asked back (a number with its
    counter, a time, a proper name: `saplex.cloud.real_sets.details`), as stage 1b wants its real turns."""
    return fits(sentence) and 1 <= len(real_sets.details(sentence)) <= 3


def speakers(validated, held, durations, count, each, seed, keep=fits) -> tuple[list[dict], dict]:
    """`each` clips of each of `count` speakers of Common Voice: `path`, `sentence` and `voice`, the label of the
    speaker. No speaker of the rows `held` (the test and the development set) is taken, no clip outside SECONDS
    and no sentence that does not fit. The speakers stand in the order of sha256(seed:speaker); the label is
    `cv-` and the place in that order, which says nothing about the speaker field: that is read here and is not
    in what is returned. `keep(sentence)` says which sentences fit (`fits`, or `detailed`).
    With `each` 0, `count` is the number of clips wanted: every speaker gives up to the smallest of CAPS that
    has so many clips among its speakers, and the first `count` clips are returned.
    Also returns counts: the speakers outside `held`, those with `each` usable clips, their usable clips, the usable
    clips of all speakers outside `held`, and `by each`: for each of CAPS the speakers with that many usable clips
    and the clips they give at most."""
    out, free = {row["client_id"] for row in held}, {}
    for row in validated:
        seconds = durations.get(row["path"], 0) / 1000
        usable = commonvoice.CLIP_NAME.fullmatch(row["path"]) and SECONDS[0] <= seconds <= SECONDS[1]
        if row["client_id"] not in out:
            free.setdefault(row["client_id"], []).extend([row] if usable and keep(row["sentence"]) else [])
    ranked = list(enumerate(sorted(free, key=lambda name: order(seed, name))))
    curve = {
        cap: [
            sum(len(free[name]) >= cap for _, name in ranked),
            sum(min(cap, len(free[name])) for _, name in ranked if len(free[name]) >= cap),
        ]
        for cap in CAPS
    }
    auto = not each
    each = each or next((cap for cap in CAPS if curve[cap][1] >= count), CAPS[-1])
    enough = [(rank, name) for rank, name in ranked if len(free[name]) >= each]
    taken = enough if auto else enough[:count]
    refuse([name for _, name in taken], out, "speakers")
    rows = [
        {"path": row["path"], "sentence": row["sentence"], "voice": f"cv-{rank:05d}"}
        for rank, name in taken
        for row in sorted(free[name], key=lambda row: order(seed, row["path"]))[:each]
    ]
    rows = rows[:count] if auto else rows
    counts = {"speakers": len(free), "enough": len(enough), "clips": sum(len(free[name]) for _, name in enough)}
    return rows, counts | {"usable": sum(map(len, free.values())), "by each": curve}


def utterances(texts, count, seed, archive=ARCHIVE, keep=fits) -> dict[str, str]:
    """`count` clips of the archive `archive` of ReazonSpeech whose sentence fits, in the order of
    sha256(seed:name): the label of each by its name in `texts` (`reazon.sentences`), `keep` as in `speakers`. The
    corpus names no speaker, so every clip has a label of its own, `rs-` and a hash of its name."""
    refuse([archive], reazon.HELD, "archives")
    names = [name for name in texts if int(name[:3], 16) == archive and keep(texts[name])]
    names.sort(key=lambda name: order(seed, name))
    return {name: label(name) for name in names[:count]}


def gather(candidates, heard, write) -> tuple[list[dict], dict]:
    """The clips that can be user turns among `candidates`, `(source, voice, sentence, wave)` with the wave at
    24 kHz, as the rows of `clips.json`, and how many of each source were kept or why not. `heard` are the rows
    of `saplex.cloud.tts_bakeoff.recognize` for them, in their order: the transcript, and the words of the
    sentence with their times. A clip is kept if the recognizer hears its sentence (kana CER up to GATE) and its
    speech lasts SECONDS; `write(file, samples)` gets it cut to its speech with EDGE around it and with the
    speech at LEVEL. A row has `file`, `source`, `voice`, `text` and `speech`, the seconds of the speech in the
    file."""
    rows, counts = [], Counter()
    for (source, voice, sentence, wave), found in zip(candidates, heard, strict=True):
        want, got = (normalize(to_kana(numerals(text))) for text in (sentence, found["heard"]))
        start, end = (found["words"][0][1], found["words"][-1][2]) if found["words"] else (0.0, 0.0)
        if not SECONDS[0] <= end - start <= SECONDS[1]:
            counts[source, "length"] += 1
        elif not want or cer([(want, got)])["distance"] > GATE * len(want):
            counts[source, "not heard"] += 1
        else:
            first = max(0, round((start - EDGE) * RATE))
            clip = augment.levelled(wave[first : round((end + EDGE) * RATE)], LEVEL)
            file, begins = f"clips/{len(rows):06d}.wav", start - first / RATE
            write(file, clip)
            rows.append({"file": file, "source": source, "voice": voice, "text": sentence})
            rows[-1]["speech"] = [round(begins, 3), round(begins + end - start, 3)]
            counts[source, "kept"] += 1
    return rows, {f"{source}, {reason}": count for (source, reason), count in sorted(counts.items())}


def number_of(seed, *names) -> int:
    """A seed for numpy from `seed` and what a record is named by."""
    return zlib.crc32(":".join(map(str, (seed, *names))).encode())


def processed(records, source, seed, cfg, unpack, pack, codes):
    """The training records `records` of the run `source` with the user's channel after a chain of the table
    `cfg` (`[processed]` of `configs/data/user_side.toml`), one after the other, each with the first utterance
    of the user before and after (two clips, for a recognizer to compare).

    `unpack(audio)` gives the two channels of `audio.flac`, `pack(user, agent)` its bytes, `codes(waves)` the
    codes of some channels. The chain of a record is drawn with `seed`, the run and the id of the record; its
    user codes and its audio are new, its meta says so in `gen` (`saplex.datagen.user_side.reworked`), and
    everything else is as it was; a record with the agent's echo (`gen.echo`) keeps it the agent's voice and the
    user's level (`augment.process`). A record that is not for training, or of a held-out voice, is refused."""
    part = []

    def flush():
        made = codes([wave for _, wave, *_ in part])
        for (one, wave, agent, meta, clips), user in zip(part, made, strict=True):
            yield one | {"meta": meta, "user_codes": user, "audio": pack(wave, agent)}, clips
        part.clear()

    for one in records:
        user, agent = unpack(one["audio"])
        said = spans(one["meta"].events)
        seeded, echoed = number_of(seed, source, one["meta"].id), "echo" in one["meta"].gen
        wave, chain = augment.process(user, said, seeded, cfg, echoed, quiet_pauses(one["meta"].events, user))
        first = slice(*said[0]) if said else slice(0)
        part.append((one, wave, agent, reworked(one["meta"], chain, source), (user[first], wave[first])))
        if len(part) == BATCH:
            yield from flush()
    if part:  # a last batch, smaller
        yield from flush()


def part(shard, done, make, test) -> dict:
    """The numbers of the part of a build whose records are the shard `shard`: those that an earlier start wrote to
    `done` (a restart skips a finished part), else what `make(numbers)` fills in while it yields the records, which
    are written to `shard` (`test` as for `saplex.datagen.shards.write_shard`) and read back, and then `done`.
    The leak check (`saplex.datagen.heldout.check`) sees every user voice before its record is written, and
    `back` counts the records read back."""
    done = Path(done)
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    numbers, ids = {}, []

    def checked():
        for one in make(numbers):
            heldout.check([one["meta"].user_voice])
            ids.append(one["meta"].id)
            yield one

    Path(shard).parent.mkdir(parents=True, exist_ok=True)
    shards.write_shard(checked(), shard, test)
    back = [one["meta"].id for one in shards.read_shard(shard)]
    if back != ids:
        raise RuntimeError(f"{shard} gives back {len(back)} records, not the {len(ids)} written")
    numbers["back"] = len(back)
    done.write_text(json.dumps(numbers), encoding="utf-8")
    return numbers


def own(bank, voice) -> list:
    """The backchannels `[item, file]` of the recorded voice `voice` in `bank`, `backchannels.json` of the run of
    its clips (`{voice: [[item, file], ...]}`): its own recordings, cut out of the same J-CHAT dialogue below
    `clips/bc/`. A real voice is never cloned or imitated: raises for a clip that is not such a recording (a
    designed clip), for one that `bank` gives another voice too, and for any clip of a voice that is not of
    J-CHAT (Common Voice and ReazonSpeech have none)."""
    mine = bank.get(voice, [])
    others = {file for who, rows in bank.items() if who != voice for _, file in rows}
    wrong = [file for _, file in mine if not file.startswith("clips/bc/") or file in others]
    if wrong or (mine and not voice.startswith("jc-")):
        raise ValueError(f"backchannels that are not the own recordings of {voice}: {wrong or len(mine)}")
    return mine


def real(
    groups,
    scripts,
    clips,
    agent,
    found,
    heard,
    seen,
    read,
    cfg,
    table,
    spec,
    stream,
    pack,
    gen,
    tokens,
    stage,
    first=0,
    bank=None,
    draw=0,
):
    """Records whose user is a recorded clip: one for each of `groups`, the exchanges of a dialogue (one for a
    single turn) by their numbers. Returns the records, what `check_record` finds in those it drops by their id,
    the ids of the replies in the records, and by the id of a record the kind of each of its user turns (`kind`).

    `scripts` maps the number of an exchange to its two rows (`voice_bank.lines` of a run of `textgen.given`),
    `clips` to its row of `clips.json`; `read(file)` gives a clip, also a file of `clips`. `found`, `heard` and
    `seen` are those of `saplex.cloud.records.turns` for the replies, `agent` the agent's voice, and `cfg`, `spec`,
    `stream`, `pack`, `gen`, `tokens`, `stage` as for `saplex.cloud.records.build`. `table` is `[real]` of
    `configs/data/user_side.toml`: `speed` of the clips are said `speed_rate` times as fast before the timeline is
    composed, and the user's channel of the record goes through a chain of the table. Every record is of the split
    `train`, has the label of its speaker as the user's voice and the rights row of its source. A user's turn that
    ends on a word that continues the sentence (`trailing`) has the response delay of one, and one whose clip has a
    `pause` (s in the clip) holds it as its `natural` pause (`timeline.compose`), at the clip's speed. A single turn
    (stage 1b) is numbered by its exchange, a dialogue (of one exchange too) by its place in `groups` after `first`,
    the place of `groups` in the whole set. With `bank` (see `own`), the user says the backchannels of its own voice
    over some answers (`compose`). `draw` as for
    `saplex.cloud.records.record`; the speed rates and the chain of the user's channel draw afresh with it. A record
    of 4a has the table's overlap in `gen.overlap_s` (`saplex.cloud.records.overlapping`).
    """
    cfg, gen = real_records.overlapping(cfg, gen, None, stage)
    records, dropped, kept, kinds = [], {}, [], {}
    for index, group in enumerate(groups):
        number = int(group[0]) if stage[0] == "1b" else first + index  # `held_records` reads a d1b name's exchange
        name, source = f"d{stage[0]}-{number:06d}", clips[group[0]]["source"]
        drawn = number + real_records.OFFSET * draw  # the speed and the chain draw afresh in another composition
        rng = random.Random(f"{drawn}:{name}")
        rates = [round(rng.uniform(*table["speed_rate"]), 3) if rng.random() < table["speed"] else 1.0 for _ in group]
        mine = {f"{n}-00": {"passes": True, "file": clips[n]["file"]} for n in group}
        by_file = {clips[n]["file"]: rate for n, rate in zip(group, rates, strict=True)}
        speech = {
            clips[n]["file"]: [["", *(at / by_file[clips[n]["file"]] for at in clips[n]["speech"])]] for n in group
        }

        def hear(file, by_file=by_file):
            rate = by_file.get(file, 1.0)
            return read(file) if rate == 1.0 else augment.speed(read(file), rate)

        def line(wave, events, rates=rates, number=drawn, name=name):
            pauses = quiet_pauses(events, wave)  # of the channel before the chain
            wave, chain = augment.process(wave, spans(events), number_of(number, name), table, pauses=pauses)
            return wave, [{"step": "speed", "rates": rates}] * (set(rates) != {1.0}) + chain

        rows = [  # a turn that ends on a word that continues the sentence ends as a trailing one
            row | {"kind": "trailing"} if row["role"] == "user" and trailing(row["display"]) else row
            for n in group
            for row in scripts[n]
        ]
        said = real_records.turns(
            rows, ChainMap(mine, found), ChainMap(speech, heard), seen, hear, spec, real_records.agent_gap(cfg, draw)
        )
        if not said:
            continue
        for turn in said:  # the clip's own pause, at the speed at which the clip is said
            clip = clips[turn.row[:-3]] if turn.role == "user" else {}
            if clip.get("pause"):
                turn.natural = tuple(second / by_file[clip["file"]] for second in clip["pause"])
        voices, recorded = (agent, clips[group[0]]["voice"]), ("train", RIGHTS[source])
        backs = bank and {"a": [], "u": [(item, read(file)) for item, file in own(bank, voices[1])]}
        with stream() as step:
            one = real_records.record(
                name, said, number, voices, cfg, spec, step, pack, gen, stage, backs, recorded, line, draw
            )
        if problems := check_record(one, spec, tokens):
            dropped[name] = problems
        else:
            records.append(one)
            kept += [turn.row for turn in said if turn.role == "agent"]
            texts = {row["id"]: row["display"] for row in rows}
            kinds[name] = [kind(texts[turn.row]) for turn in said if turn.role == "user"]
    return records, dropped, kept, kinds


def kept_audio(one, unpack) -> dict:
    """What a training record keeps of the user's audio: `audio` (an `audio.flac`), `rate` (24 kHz), `length`
    (two channels of the record's frames) and `user` (channel 0 louder than channel 1 where the user speaks, as it
    is when the user is on channel 0). `unpack(audio)` gives the rate and the samples [n, channels]."""
    if not one["audio"]:
        return {"audio": False, "rate": False, "length": False, "user": False}
    rate, samples = unpack(one["audio"])
    frames = one["meta"].frames * SAMPLES
    said = [slice(*span) for span in spans(one["meta"].events)]
    loud = (
        [float(np.sqrt(np.mean(np.concatenate([samples[s, k] for s in said]) ** 2))) for k in (0, 1)]
        if said
        else [1, 0]
    )
    return {"audio": True, "rate": rate == RATE, "length": samples.shape == (frames, 2), "user": loud[0] > loud[1]}


def held_records(manifest, stored, first, held) -> set[str]:
    """The ids of the records of a set of `real` (the rows `manifest` of its `records.json`) that may speak one of
    the recorded clips `held`, which an evaluation keeps: `stored` are the rows of the `clips.json` that its reply
    run read from `first` on. A single turn `d1b-<n>` is the clip `first + n`; a dialogue, whose clips its record
    does not keep, is held when its speaker said one of `held`."""
    voices = {row["voice"] for row in stored if row["file"] in held}
    return {
        name
        for name, _, voice in manifest
        if (stored[first + int(name.rsplit("-", 1)[1])]["file"] in held if name.startswith("d1") else voice in voices)
    }


def replied_from(manifest, said, gen, stored) -> bool:
    """Whether a set of `real` (the rows `manifest` of its `records.json`, `gen` that of its first record) was
    replied from the clips that `said` names (`clips`, `first`), whose rows of `clips.json` are `stored`: its records
    name that run of clips, a single turn `d1b-<n>` has the voice of the clip `first + n` and a dialogue the voice of
    one of the clips from `first` on."""
    first = said["first"]
    voices = {row["voice"] for row in stored[first:]}

    def voice_of(name):  # of the clip of a single turn
        at = first + int(name.rsplit("-", 1)[1])
        return stored[at]["voice"] if at < len(stored) else None

    return gen.get("clips") == said["clips"] and all(
        voice == voice_of(name) if name.startswith("d1") else voice in voices for name, _, voice in manifest
    )


def clips_of(rows) -> list[tuple]:
    """The rows of a `clips.json` (or of a `uses.json`) as `saplex.datagen.user_side.matched` takes them: the label,
    the text and the seconds of the speech of each."""
    return [(row["voice"], row["text"], row["speech"][1] - row["speech"][0]) for row in rows]


def questions(indexes) -> dict[str, list]:
    """The synthesized questions of the sets of facts among `indexes` (of `saplex.eval.sets.lengths`), which every
    such set says alike: the `seconds` of a clip of each, by its text."""
    return {
        clip["text"]: clip["seconds"]
        for index in indexes
        if index["kind"] == "facts"
        for item in index["items"]
        for clip in item["clips"]
        if clip["role"] == "question"
    }


def held_of(index, gap, asked) -> list[tuple]:
    """The recordings that the evaluation set `index` keeps (`saplex.eval.sets.lengths`: each clip with its
    `seconds`, the shortest and the longest), as `matched` takes them, without a label (a set names no speaker of
    the corpus): every clip with a text; of a set of facts, whose questions `asked` (`questions`, of every set) are
    synthesized, the recording of a fact alone, also where one clip says it and its question behind `gap` s (the
    distance `same`): the clip less the gap and the whole clip of the question (its longest). ValueError for an item
    of the distance `same` whose question no set has a clip of."""
    facts, found = index["kind"] == "facts", []
    for item in index["items"]:
        same = facts and any(check["distance"] == "same" for check in item["checks"])
        for clip in item["clips"]:
            text, seconds = clip.get("text"), clip["seconds"]
            if not text or facts and clip["role"] == "question":
                continue
            if same:
                question = next((q for q in asked if text.endswith(q)), None)
                if question is None:
                    raise ValueError(f"no set of facts has a clip of the question of {item['id']}")
                text, cut = text[: -len(question)], gap + asked[question][1]
                seconds = [seconds[0] - cut, seconds[1] - cut]
            found.append((None, text, tuple(seconds)))
    return found


def leaks(manifest, held, stored, first) -> dict[str, set]:
    """For each held set of `held` (its clips, as `matched` takes them), the ids of the records of a set of `real`
    (the rows `manifest` of its `records.json`) that may speak one of them: those in a held voice, and those of
    `held_records` for the clips that `matched` finds among the rows `stored` of the `clips.json` that the set's
    replies read from `first` on. A recording held there, but before `first`, is not in the set."""
    found = {}
    for name, clips in held.items():
        voices = {label for label, text, _ in clips if text is None}
        hits = {stored[at]["file"] for at in matched(clips_of(stored), clips) if at >= first}
        found[name] = {one for one, _, voice in manifest if voice in voices} | held_records(
            manifest, stored, first, hits
        )
    return found


def sources(manifest, plan) -> dict[str, tuple[str, str]]:
    """The source of every head record of the rows `manifest` of a head set (`h-<N>`): the folder and the id of
    the record of the plan `plan` (`plan.json` of its run) that it was made of."""
    return {name: (plan[int(name[2:])]["folder"], plan[int(name[2:])]["id"]) for name, _, _ in manifest}


def kept_apart(run) -> set[str]:
    """The speakers that the finished sets of the run `run` of `real` keep out of training (`kept_out`): of its
    single turns and of its dialogues (`-3b`, `-4a` or `-4b`), each that has a `records.json` (a set that `--only`
    left out has none). FileNotFoundError for a run with none: what it kept out is not known."""
    finished = [Path(f"{RECORDS}/{run}{suffix}") for suffix in ("", "-3b", "-4a", "-4b")]
    finished = [folder for folder in finished if (folder / "records.json").exists()]
    if not finished:
        raise FileNotFoundError(f"no finished set of the run {run} below {RECORDS}")
    return set().union(*map(kept_out, finished))


def kept_out(folder) -> set[str]:
    """The speakers whose records the set `folder` of `real` (its single turns or its dialogues) keeps out of
    training: of those that `configs/data/left_out.json` names for it (`left_out`) and, where `clean` made its copy
    `<folder>-train`, of those that the copy leaves out. A set composed again from its replies leaves them out."""
    manifest = json.loads(Path(folder, "records.json").read_text(encoding="utf-8"))["manifest"]
    out, train = left_out(str(folder)), Path(f"{folder}-train", "records.json")
    if train.exists():
        kept = {row[0] for row in json.loads(train.read_text(encoding="utf-8"))["manifest"]}
        out |= {row[0] for row in manifest} - kept
    return {voice for name, _, voice in manifest if name in out}
