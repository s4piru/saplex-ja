"""The user side of a training build (docs/spec/03-data-pipeline.md, "User side"): what of a record is the user's
speech, the leak rule, the dialogues of one recorded speaker, and the mix of the pools that a training run reads.
"""

import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from saplex.datagen.augment import MARGIN
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.datagen.voices import DEV
from saplex.text.cer import normalize

HELD_VOICES = frozenset(f"u{number:03d}" for number in range(DEV, 1000))  # the dev and the sealed designed voices
SOUNDS = ("user_turn", "user_aizuchi")  # the events in which the user is heard


def spans(events) -> list[tuple[int, int]]:
    """The samples (first, behind the last) of what the user says in a record with the events `events`."""
    return [(e["start_f"] * SAMPLES, (e["end_f"] + 1) * SAMPLES) for e in events if e["type"] in SOUNDS]


def quiet_pauses(events, wave) -> list[tuple[int, int]] | None:
    """The samples (first, behind the last) of the pauses of the user's turns in a record with the events `events`
    that are a silence in its user channel `wave`, which the step `silence` silences too
    (`saplex.datagen.augment.silenced`), or None if a pause is not: the record then has no step `silence`
    (`augment.process`), as zeros behind its turns' ends and none in that pause would tell an end from a pause.
    The samples begin behind the frame `first` of a pause, in which the speech before it ends, as `spans` ends a
    turn behind its frame `end_f`: zeros begin as long after the speech before a pause as behind a turn's end. A
    pause is a silence if the loudest step (`loudness`) of what `silenced` would silence of it, the pause less
    MARGIN s inside either edge, is a tenth (20 dB) of the loud steps (90th percentile) of its turn or less: a pause
    with a sound there (a breath, a laugh, a word that begins before its aligned start) is not. Its margins stay,
    so what they hold is not judged; a pause with no whole step between them is not listed and stays whole."""
    found, edge = [], round(MARGIN * RATE)
    for turn in (event for event in events if event["type"] == "user_turn"):
        start = turn["start_f"] * SAMPLES
        loud = loudness(wave[start : (turn["end_f"] + 1) * SAMPLES], RATE)
        for first, last in turn.get("pause", []):
            inner = loudness(wave[(first + 1) * SAMPLES + edge : last * SAMPLES - edge], RATE)
            if not len(inner):
                continue
            if inner.max() > np.percentile(loud, 90) / 10:
                return None
            found.append(((first + 1) * SAMPLES, last * SAMPLES))
    return found


def refuse(found, held, what):
    """The leak rule: ValueError if any of `found` is in `held`, what the evaluation keeps for itself (`what`
    names it: voices, speakers, archives). The message has a count and no name: a speaker is never written."""
    leaked = len(set(found) & set(held))
    if leaked:
        raise ValueError(f"{leaked} {what} of the evaluation in a training build")


def label(name) -> str:
    """The label of the clip `name` of ReazonSpeech as the voice of a recorded turn: the corpus names no speaker,
    so every clip has a label of its own, `rs-` and a hash of its name."""
    return "rs-" + hashlib.sha256(name.encode()).hexdigest()[:10]


def talker(dialogue, speaker) -> str:
    """The label of a speaker of J-CHAT as the voice of recorded turns: the diarizer's `speaker` of the dialogue
    `dialogue` of the corpus, `jc-` and a hash of both, so that its turns make dialogues of one speaker and
    neither the corpus's id nor its label is kept."""
    return "jc-" + hashlib.sha256(f"{dialogue}:{speaker}".encode()).hexdigest()[:10]


def reworked(meta, chain, source):
    """The meta of the record `meta` of the run `source` after its user channel went through `chain`: the chain
    and the run are in `gen`, everything else stays (labels, events, split, rights). Refuses a record that is not
    for training, and one of a voice of the evaluation."""
    if meta.split != "train":
        raise ValueError(f"{meta.id} is of the split {meta.split}: only training records are processed")
    refuse([meta.user_voice], HELD_VOICES, "voices")
    return replace(meta, gen=meta.gen | {"user_side": json.dumps(chain), "source": source})


def dialogues(exchanges, seed, sizes, times=1) -> list[list]:
    """Dialogues of one speaker each, out of single exchanges: `exchanges` maps a speaker to the exchanges that
    it has, `sizes` are the fewest and the most exchanges of a dialogue. A speaker's exchanges are put in an
    order drawn with `seed` and cut into dialogues; what is left and too short for one is not used. With `times`
    above 1 every speaker gives that many such cuts, each of another order."""
    made = []
    for speaker in sorted(exchanges):
        for time in range(times):
            rng = random.Random(f"{seed}:{speaker}:{time}")
            left = rng.sample(sorted(exchanges[speaker]), len(exchanges[speaker]))
            while len(left) >= sizes[0]:
                size = rng.randint(sizes[0], min(sizes[1], len(left)))
                made.append(left[:size])
                left = left[size:]
    return made


def mix(pools, shares, seed, size=None) -> tuple[list[str], dict]:
    """What a training run names in `--data` (a folder as often as it is to be read), and the share of the
    records that it then reads from each pool. `pools` maps a pool to its folders and the training records of
    each, `shares` a pool to its share of what is read (`[mix]` of `configs/data/user_side.toml`).

    `size` is the number of records read in all; without it, the most that reads no pool more than once, or,
    where a pool is too small for that, what gives the largest folder of every pool room in its share. A pool
    gives whole folders in an order drawn with `seed`, beginning again behind its last one, until it is as near
    to its share as a whole folder allows; it gives one folder at the least."""
    if set(pools) != set(shares) or abs(sum(shares.values()) - 1.0) > 1e-9 or min(shares.values()) <= 0:
        raise ValueError(f"the shares {shares} must be above 0 for the pools {sorted(pools)} and sum to 1")
    if not all(pools.values()) or any(count <= 0 for folders in pools.values() for count in folders.values()):
        raise ValueError("every pool needs a folder, and every folder a record")
    once = min(sum(pools[name].values()) / shares[name] for name in pools)
    size = size or max(once, *(max(pools[name].values()) / shares[name] for name in pools))
    named, read = [], {}
    for name in sorted(pools):
        order = random.Random(f"{seed}:{name}").sample(sorted(pools[name]), len(pools[name]))
        read[name], at = 0, 0
        while not read[name] or read[name] + pools[name][order[at % len(order)]] / 2 <= shares[name] * size:
            named.append(order[at % len(order)])
            read[name] += pools[name][named[-1]]
            at += 1
    return named, {name: count / sum(read.values()) for name, count in read.items()}


POOLS = ("real", "processed", "plain")  # the pools of `[mix]`
ROOM = 0.05  # how far 4b may be from its records `last` and above its share `late_backchannel`, as shares of them
NEEDS = {  # the kinds of sets that each stage reads
    "2": ("single",),
    "3a": ("single",),
    "3b": ("dialogues",),
    "4a": ("bargein",),
    "4b": ("bargein", "backchannel"),
}


def compositions(found, folder) -> set:
    """The compositions that the training records of `folder` are, by its `records.json` `found`: (the dialogues
    they are composed from: the text run of a synthetic set, the clips and first clip of the replies of a real one,
    else the folder; the record's name behind its stage; the draw, 0 for a composition made before `--draw`). A
    synthetic set is known by its synthesis `run` as well, which a set composed again from its clips keeps."""
    said = found.get("said")
    origin = found.get("text") or (said and f"{said['clips']}:{said['first']}") or folder
    named = [name.split("-", 1)[1] for name, split, _ in found["manifest"] if split == "train"]
    draw = int(found.get("draw", 0))
    return {(one, name, draw) for one in (origin, found.get("run")) if one for name in named}


def stages(kinds, shares, seed, last, sources=None, only=tuple(NEEDS), drawn=None) -> dict:
    """For each stage of the run of plan v2 (2, 3a, 3b, 4a, 4b), the folders that its `--data` names and what it
    then reads: training records and hours by pool and kind. `kinds` maps a kind of set (`single`, `dialogues`,
    `bargein`, `backchannel`) to its pools, and a pool to its folders with the training records and hours of each;
    `shares` is `[mix]` of `configs/data/user_side.toml`. A kind is a `mix` of its pools (a kind without one of the
    pools at the shares of the others among themselves), of as many records as read no pool twice (`once`).

    2 and 3a read the single turns at the shares of `[mix]`, as many as the plain pool has (as C2 read them); 3b
    the dialogues with `real_3b` of them real, processed and plain in their ratio, once; 4a the barge-in kind alone
    at the late shares (`late_real` of them real, processed and plain in their ratio), once. 4b reads `last`
    records: `late_backchannel` of them of the backchannel kind, and of the barge-in kind, of each pool the first
    folders of the order 4a reads, what makes `late_real` of the stage real.

    From 3b on a stage names no composition twice: no folder twice, and no processed part beside the folder it was
    made from (`sources` maps a processed part to it: the same compositions, of the same draw). 4a and 4b read at
    least `least_real` real, measured, and 4b lists `last` records and at most `late_backchannel` of the backchannel
    kind, each within ROOM; anything else is refused. `drawn` maps a folder to its `compositions`: from 3b on a stage
    that would read one composition of a dialogue at one draw twice is refused too.

    `only` names the stages made (each needs the kinds of NEEDS alone), so that a stage can be written before the
    sets of a later one are."""
    early = {pool: shares[pool] for pool in POOLS}

    def late(real) -> dict:  # `real` of the records real, processed and plain in their ratio
        return {"real": real} | {pool: (1 - real) * early[pool] / (1 - early["real"]) for pool in POOLS[1:]}

    where = {}
    for kind, pools in kinds.items():
        where |= {folder: (pool, kind, *one) for pool, folders in pools.items() for folder, one in folders.items()}

    def mixed(kind, table, size=None) -> list[str]:
        counts = {pool: {folder: count for folder, (count, _) in one.items()} for pool, one in kinds[kind].items()}
        share = {pool: table[pool] / sum(table[one] for one in counts) for pool in counts}
        once = min(sum(counts[pool].values()) / share[pool] for pool in counts)
        return mix(counts, share, seed, size or once)[0]

    data = {}
    for stage in ("2", "3a"):
        if stage in only:
            data[stage] = mixed("single", early, sum(count for count, _ in kinds["single"]["plain"].values()))
    if "3b" in only:
        data["3b"] = mixed("dialogues", late(shares["real_3b"]))
    if "4a" in only:
        data["4a"] = mixed("bargein", late(shares["late_real"]))
    if "4b" in only:
        back = mixed("backchannel", early, shares["late_backchannel"] * last)
        rest = last - sum(where[folder][2] for folder in back)
        data["4b"] = mixed("bargein", late(shares["late_real"] * last / rest), rest) + back
    for stage in sorted(set(data) & {"3b", "4a", "4b"}):
        made = [(sources or {}).get(folder, folder) for folder in data[stage]]
        if twice := sorted({folder for folder in made if made.count(folder) > 1}):
            raise ValueError(f"stage {stage} would read the compositions of {twice} twice")
        keys = [key for folder in data[stage] for key in (drawn or {}).get(folder, ())]
        if len(keys) > len(set(keys)):
            raise ValueError(f"stage {stage} would read {len(keys) - len(set(keys))} compositions of a draw twice")
    out = {}
    for stage, folders in data.items():
        read = {}
        for folder in folders:
            pool, kind, count, hours = where[folder]
            was = read.get(f"{pool} {kind}", {"records": 0, "hours": 0.0})
            read[f"{pool} {kind}"] = {"records": was["records"] + count, "hours": was["hours"] + hours}
        read = {name: one | {"hours": round(one["hours"], 2)} for name, one in sorted(read.items())}
        out[stage] = {"data": ",".join(folders), "read": read}
    for stage in sorted(set(out) & {"4a", "4b"}):
        read = out[stage]["read"]
        records = sum(one["records"] for one in read.values())
        real = sum(one["records"] for name, one in read.items() if name.startswith("real ")) / records
        backs = sum(one["records"] for name, one in read.items() if name.endswith(" backchannel")) / records
        far = stage == "4b" and abs(records - last) > ROOM * last
        if real < shares["least_real"] or backs > shares["late_backchannel"] + ROOM or far:
            raise ValueError(f"{stage} would read {records} records ({last} for 4b), real {real:.3f}, back {backs:.3f}")
    return out


def stage_data(data) -> str:
    """What `--data` of a trainer names: `<file>.json:<stage>` the folders of the stage in a manifest of the user
    side (`stages`, written by `scripts/user_side.py::manifest`), anything else the folders as they are."""
    if ".json:" not in data:
        return data
    file, stage = data.rsplit(":", 1)
    return json.loads(Path(file).read_text(encoding="utf-8"))["stages"][stage]["data"]


# Beside the manifests, and in an image that has the package at /root and the file at /configs/data.
LEFT_OUT = Path(__file__).resolve().parents[3] / "configs" / "data" / "left_out.json"


WITHIN = 0.1  # s between two lengths of the speech of one recording: one fetch times it 0.00-0.08 s apart


def matched(clips, held) -> list[int]:
    """The places in `clips` of those that may be one of the recordings `held` that an evaluation keeps, both as
    (label, text, seconds of speech): the texts are one (`normalize`: punctuation and width aside) and the lengths
    WITHIN of each other, for a held clip of the same label or of none (a set of the evaluation names no speaker of
    the corpus); a held clip without a text is a held voice, and every clip of that label matches it. A clip without
    a text matches no text. A held length may be a pair, the shortest and the longest it can be (a file's length
    without the margins it may have, `saplex.eval.sets.lengths`): a clip WITHIN of that range matches."""
    voices, by_text = set(), {}
    for label, text, seconds in held:
        if text is None:
            voices.add(label)
        else:
            shortest, longest = seconds if isinstance(seconds, list | tuple) else (seconds, seconds)
            by_text.setdefault(normalize(text), []).append((label, shortest, longest))
    return [
        at
        for at, (label, text, seconds) in enumerate(clips)
        if label in voices
        or text is not None
        and any(
            other in (None, label) and shortest - WITHIN <= seconds <= longest + WITHIN
            for other, shortest, longest in by_text.get(normalize(text), ())
        )
    ]


def left_out(folder, path=LEFT_OUT) -> set:
    """The ids of the records of `folder` that no trainer reads, each folder with the reason (`left_out.json`)."""
    return set(json.loads(Path(path).read_text(encoding="utf-8")).get(folder, {}).get("records", []))


NEAR = 8  # frames around the start that a record names for a sound in which its first loud frame is looked for


def levels(samples, size=SAMPLES) -> np.ndarray:
    """The level (RMS) of each frame of `size` samples of a channel."""
    whole = np.asarray(samples, np.float64)[: len(samples) // size * size].reshape(-1, size)
    return np.sqrt((whole**2).mean(axis=1))


def said(levels, start, end) -> float:
    """A tenth of the level of the loud frames (the 90th percentile) between the frames `start` and `end`: what a
    frame of speech is above, and a thirtieth of it what a silence between two words is below."""
    return float(np.percentile(levels[start : end + 1], 90)) / 10


def silences(levels, turn) -> list[tuple[int, int]]:
    """The stretches of frames inside the turn `turn` of the user that are as quiet as a silence between two words
    (a third of `said`), never its first or its last frame: the first frame of each and the one behind its last."""
    start, end = turn["start_f"], turn["end_f"]
    quiet = levels[start : end + 1] < said(levels, start, end) / 3
    runs, first = [], None
    for at, low in enumerate([*quiet[1:-1], False], start + 1):
        if low and first is None:
            first = at
        elif not low and first is not None:
            runs, first = [*runs, (first, at)], None
    return runs


def onsets(levels, events) -> list[tuple[str, int]]:
    """For every sound of the user in a record (`user_turn`, `user_aizuchi`; `barge_in` for a turn that starts at
    the `user_f` of a barge-in): its kind and the frames from the start that the record names to the first loud
    frame of `levels` (`said`) within NEAR frames of it; None where there is none."""
    over = {event["user_f"] for event in events if event["type"] == "barge_in"}
    found = []
    for event in (event for event in events if event["type"] in SOUNDS):
        start = event["start_f"]
        near = levels[max(0, start - NEAR) : start + NEAR + 1]
        loud = (near >= said(levels, start, event["end_f"])) & (near > 0)
        kind = "barge_in" if start in over else event["type"]
        found.append((kind, int(np.argmax(loud)) - min(start, NEAR) if loud.any() else None))
    return found


def held(events, label, pad) -> list[tuple[int, bool]]:
    """The pauses that the turns of the user in a record have: the frames of each, and whether the agent's target
    is `pad` in all of them (the mouth holds through the pause)."""
    pauses = [pause for event in events if event["type"] == "user_turn" for pause in event.get("pause", [])]
    return [(b - a, set(label[a:b]) <= {pad}) for a, b in pauses]


def spoken_over(events, label, pause) -> dict:
    """What a record has of speaking over the agent (M7-C8): of its answers with an utterance behind them
    (`answers`), those that the user speaks over as its text planned (`planned`) or as the composer drew (`drawn`;
    `starts`: the share of the answer said when the user starts), `pairs` and `stops` among those, and `keeps`
    (the opening of a pair alone); `overlaps`, the frames from the user's start (in a pair: from the words behind
    the opening) to the end of the agent's clip; of the answers of 3 s or more said whole (`long`), those that the
    user says a backchannel over (`asides`); the gaps between two groups of the agent (`gaps`: the pause tokens of
    `pause` one right behind the other) and those longer than pause_12 (`long gaps`, more than 13 frames)."""
    found = {"starts": [], "overlaps": []} | dict.fromkeys(("answers", "planned", "drawn", "pairs", "stops"), 0)
    found |= dict.fromkeys(("keeps", "long", "asides", "gaps", "long gaps"), 0)
    turns = [k for k, event in enumerate(events) if event["type"] == "agent_turn"]
    found["answers"] = len(turns) - 1
    for k in turns:
        answer, behind = events[k], events[k + 1] if k + 1 < len(events) else {}
        if behind.get("type") == "barge_in":
            found["drawn" if "start" in behind else "planned"] += 1
            found["starts"] += [behind["start"]] if "start" in behind else []
            found["pairs"] += bool(behind.get("pair"))
            found["stops"] += "opening" in behind and not behind.get("pair")
            start = behind["words_f"] if behind.get("pair") else behind["user_f"]  # a stop phrase is the start
            found["overlaps"].append(behind["cut_f"] + 3 - start)  # streams.LEAD frames behind the cut
        elif behind.get("pair"):
            found["keeps"] += 1
        elif (answer["ss_f"] - answer["first_tok_f"]) * SAMPLES / RATE >= 3.0:
            found["long"] += 1
            found["asides"] += behind.get("type") == "user_aizuchi"
    frame, ids = 0, set(pause)
    while frame < len(label):
        run = 0  # frames of the pauses one right behind the other from here: pause_m holds m + 1 frames
        while frame < len(label) and label[frame] in ids:
            run, frame = run + pause.index(label[frame]) + 1, frame + pause.index(label[frame]) + 1
        found["gaps"] += run > 0
        found["long gaps"] += run > len(pause)
        frame += run == 0
    return found


PAUSE_S = (0.6, 2.5)  # s of a pause inside a turn of the user that a training turn has: a thinking pause of spec 03
BREAK = 0.3  # s of silence between two words at which a turn cut out of a recorded dialogue begins
LONGEST = 6.0  # s of speech before the pause of such a turn, and behind it, at the most
STEP_S = 0.02  # s of a level of `loudness`
STOPS = "。？！?!"  # marks behind which a sentence is complete (not …: a speaker who trails off goes on)
CONTINUING = ("助詞", "助動詞")  # the UniDic parts of speech of a morpheme behind which a sentence goes on
# Words behind which a speaker goes on (the forms that nagisa, the aligner's cutter, gives): fillers, and the
# particles and endings that continue a sentence (で, けど, から and the like); a word with neither is "elsewhere".
FILLERS = frozenset(
    {
        "え",
        "ええ",
        "えと",
        "ええと",
        "えっと",
        "あ",
        "あの",
        "あのう",
        "その",
        "ま",
        "まあ",
        "う",
        "うん",
        "ん",
        "なんか",
    }
)
JOINS = (
    "て",
    "で",
    "けど",
    "けれど",
    "けども",
    "から",
    "ので",
    "が",
    "し",
    "たら",
    "ば",
    "のに",
    "とか",
    "は",
    "も",
    "を",
    "に",
    "と",
)


def trailing(text) -> bool:
    """Whether the recorded turn `text` ends on a word that continues the sentence: its last spoken morpheme is
    one of JOINS and a particle or an auxiliary (UniDic), and no ？ or ！ follows it (a question or a call is
    clear). Its end is drawn as that of a trailing turn (`se_offset` of `configs/data/timeline.toml`; the owner,
    2026-12-10)."""
    from saplex.text.segment import analyse

    spoken = [morph for morph in analyse(text) if morph.reading]
    last = spoken[-1] if spoken else None
    asks = last is not None and any(mark in "？！?!" for mark in text[last.end :])
    return last is not None and last.surface in JOINS and last.pos.startswith(CONTINUING) and not asks


CORRECTS = ("いや、", "いえ、", "いいえ", "違")  # how a turn that corrects the agent begins (not the filler いやー)
DENIES = ("、違", "違います", "じゃなくて", "ではなく")  # what a turn that corrects the agent says anywhere
# what a request says (patterns): ください, a te- or de-form with ほしい, くれ or もらえ, お願い, ませんか, ましょう
ASKS = ("ください", "下さい", "[てで]ほしい", "[てで]くれ", "[てで]もらえ", "お願い", "ませんか", "ましょう")
DONE = "たて"  # after one of ASKS: a past or a connective form, not a request (手伝ってくれた, 来てくれて)
ACKS = ("そっか", "そうか", "そうですか")  # acknowledgements that end a turn as a clause of their own: not questions
# interrogative words, UniDic morphemes (なんで is なん and で; not the numeral 何 of 何度, not こんな or なんです)
WHO = "何|なに|なん|なぜ|どう|どこ|どっち|どれ|どの|どんな|いつ|誰|だれ|いくら|いくつ"
ASKS_NOT = (
    "でも|も|か|しても|ぞ|まで|の間"  # behind an interrogative word that asks nothing: 何でも, どこまでも, いつの間に
)
# what ends a question (patterns): a final か behind kana but や or っ (not 静か, 穏やか, そっか), with な or ね behind
# it; でしょう; a final の (and `interrogative`)
ENDS = (
    "(?<=[ぁ-ん])(?<![やっ])か[なね]?$",
    "でしょう$",
    "の$",
)


def interrogative(text) -> bool:
    """Whether the last sentence of `text` has an interrogative word of WHO (a morpheme, not a numeral) that none
    of ASKS_NOT follows, and ends in a plain form."""
    from saplex.text.segment import analyse

    last = re.split("[。！？!?]", text.rstrip("。.！!？?… "))[-1]
    return bool(re.search("[うくすつぬむぶぐるいただ]$", last)) and any(
        one.surface in WHO.split("|")
        and not one.pos.startswith("名詞,数詞")
        and not re.match(ASKS_NOT, last[one.end :])
        for one in analyse(last)
    )


def kind(text) -> str:
    """The kind of the user turn `text` for the reports, the first that fits: "trailing" (`trailing`),
    "correction" (it begins with one of CORRECTS or says one of DENIES), "request" (it says one of ASKS, and no
    character of DONE follows it), "question" (a ？; else an end of ENDS or `interrogative`, but not one of ACKS
    as a clause of its own), else "chit-chat"."""
    if trailing(text):
        return "trailing"
    if text.startswith(CORRECTS) or any(word in text for word in DENIES):
        return "correction"
    if re.search(f"({'|'.join(ASKS)})(?![{DONE}])", text):
        return "request"
    bare = text.rstrip("。.！!？?… ")
    if "？" in text or "?" in text:
        return "question"
    if re.search(f"(^|[、。])({'|'.join(ACKS)})$", bare):
        return "chit-chat"
    return "question" if any(re.search(end, bare) for end in ENDS) or interrogative(bare) else "chit-chat"


def place(word) -> str:
    """Where a pause behind `word` falls: "filler", "particle" (a word that continues the sentence) or
    "elsewhere" (after a complete sentence, or a word that ends nothing)."""
    bare = word.replace("ー", "").replace("〜", "")
    if bare in FILLERS:
        return "filler"
    return "particle" if bare.endswith(JOINS) else "elsewhere"


def follows(words, text) -> list[tuple[int, str] | None]:
    """For each of `words` (the aligner's words of `text`: `text` without its punctuation, in order): where it ends
    in `text` and the marks right behind it there (None for a word that `text` does not have there)."""
    found, at = [], 0
    for word, *_ in words:
        start = text.find(word, at)
        if start < 0:
            found.append(None)
            continue
        at = start + len(word)
        found.append((at, re.match(r"\W*", text[at:]).group()))
    return found


def marks(words, text) -> list[tuple[bool, str | None]]:
    """For each of `words` (as `follows` takes them): whether a mark of STOPS follows it in `text`, and the UniDic
    part of speech of the morpheme of `text` that ends with it (None for a word that `text` does not have there, or
    that no morpheme ends with)."""
    from saplex.text.segment import analyse

    ends = {morph.end: morph.pos for morph in analyse(text)}
    return [
        (any(mark in STOPS for mark in one[1]), ends.get(one[0])) if one else (False, None)
        for one in follows(words, text)
    ]


def joined(words, text, first, last) -> str:
    """The words `first` to `last` of `words` (the aligner's words of `text`) joined, with the marks of STOPS that
    `text` has right behind the word `last` (`follows`): a question or a call stays one (`trailing`, `kind`)."""
    after = (follows(words, text)[last] or (0, ""))[1]
    return "".join(word for word, *_ in words[first : last + 1]) + "".join(mark for mark in after if mark in STOPS)


def placed(words, text) -> list[str]:
    """`place` of each of `words` as `text` says it (`marks`): "elsewhere" behind a mark that ends a sentence and
    for a word that `text` does not have, and "particle" only where its morpheme is a particle or an auxiliary
    (not こんにちは, ほんと, ちょっと, laughter)."""
    found = []
    for (word, *_), (stop, pos) in zip(words, marks(words, text), strict=True):
        kind = "elsewhere" if stop or pos is None else place(word)
        found.append("elsewhere" if kind == "particle" and not pos.startswith(CONTINUING) else kind)
    return found


def loudness(wave, rate) -> np.ndarray:
    """The level (RMS) of every STEP_S of `wave` at `rate`."""
    size = round(STEP_S * rate)
    return levels(wave, size)


def hushed(loud, start, end) -> bool:
    """Whether the stretch from `start` to `end` s of a wave with the levels `loud` (`loudness`) is a silence: the
    median level of its steps (but the first and the last) is a tenth (20 dB) of its loud steps (90th
    percentile) or less."""
    inner = loud[int(start / STEP_S) + 1 : int(end / STEP_S) - 1]
    return bool(len(inner)) and float(np.median(inner)) <= float(np.percentile(loud, 90)) / 10


def pauses(words, loud, lowest, highest) -> list[tuple[int, float, float]]:
    """The silences of `lowest` to `highest` s between two words of `words` ((word, start, end) in s, in order),
    by the levels `loud` (`hushed`): the index of the word before each, its start and its end."""
    found = []
    for at in range(len(words) - 1):
        start, end = words[at][2], words[at + 1][1]
        if lowest <= end - start <= highest and hushed(loud, start, end):
            found.append((at, start, end))
    return found


END_S = 0.6  # s of silence behind a complete sentence that prove that its speaker stopped (decision 0130)
APART_S = 0.4  # s between a window's stop and the next stored window of its dialogue, for the proof "manifest"
GRID_S = 0.08  # s of a step of the aligner's grid (`align.aligner.align`): how far a word may sound past its end


def still(loud, start, end) -> float:
    """The longest run, in s, of the steps from `start` to `end` s of a wave with the levels `loud` (`loudness`)
    that are each as quiet as `hushed` asks of a silence: a tenth (20 dB) of its loud steps or less."""
    limit, longest, run = float(np.percentile(loud, 90)) / 10, 0, 0
    for level in loud[int(start / STEP_S) : int(end / STEP_S)]:
        run = run + 1 if level <= limit else 0
        longest = max(longest, run)
    return round(longest * STEP_S, 3)


def quiet_after(spoken, moment) -> float | None:
    """The seconds from `moment` to the first of `spoken` (the starts, in s of a dialogue of the corpus, of every
    word of its recognizer and every turn of its diarizer, of any speaker) after it; None if none follows."""
    later = [start for start in spoken if start > moment]
    return min(later) - moment if later else None


def unheard(spoken, diarized, moment) -> bool:
    """Whether the manifest of a dialogue shows nobody speaking within END_S behind `moment` (s of the dialogue):
    no word or turn of anyone starts there (`quiet_after` of `spoken`), one does start later (nothing is known
    behind a dialogue's last word), and no turn of its diarizer (`diarized`, `jchat.speakers`) runs into it."""
    after = quiet_after(spoken, moment)
    running = any(first < moment + END_S and last > moment for first, last, _ in diarized)
    return after is not None and after >= END_S and not running


def end_proof(words, at, text, loud, spoken=(), place=None, diarized=()) -> str | None:
    """How a turn that ends at the word `at` of a window is proved to end (decision 0130): never by a sentence
    alone. `words` are the aligner's words of the window's text `text` (the corpus's, with its punctuation;
    (word, start, end) in s of the window), `loud` the window's levels (`loudness`, all of the window), `spoken`
    the starts of `quiet_after` and `diarized` the diarizer turns (`jchat.speakers`) of the window's dialogue, and
    `place` the window's first and last second in its dialogue and the first second of the next stored window of
    that dialogue (None if none). "quiet": `text` ends a sentence with the word (`marks`), and END_S or more of
    unbroken silence (`still`) lie between it and the next word. "manifest": the same sentence end at the window's
    last word, the window quiet behind it (`still`, but for GRID_S), nobody within END_S behind it by the manifest
    (`unheard`; never without `diarized`), and the next stored window APART_S or more behind the window's stop.
    None for anything else. Pure: no I/O."""
    if not marks(words, text)[at][0]:
        return None
    end = words[at][2]
    if at < len(words) - 1:
        return "quiet" if still(loud, end, words[at + 1][1]) >= END_S else None
    window = len(loud) * STEP_S  # behind its last word, the window holds speech the recognizer missed or none
    if place is None or not diarized or still(loud, end, window) < window - end - GRID_S:
        return None
    first, stop, following = place
    if not unheard(spoken, diarized, first + end) or (following is not None and following - stop < APART_S):
        return None
    return "manifest"


def cut_turns(words, loud, lowest, highest, text, spoken=(), place=None, ended=True, diarized=()) -> list[tuple]:
    """Turns of one speaker cut out of a window of a recorded dialogue, `words` the aligner's words of its text
    `text` (the corpus's, with its punctuation), around its pauses (`pauses` of `lowest` to `highest` s behind a
    filler or a particle as `text` says it, `placed`): the first word, the word before the pause, the last word
    of each and the proof of its end (`end_proof` with `spoken`, `place` and `diarized`). A turn begins at the
    window's first word or behind a silence of BREAK or more (`hushed`); it ends at the same (the window's last
    word or before a silence of BREAK), never where LONGEST s of speech behind the pause end in running speech,
    and only with a proof unless `ended` is False (a set that scores only the pause). It has LONGEST s of speech
    at the most on either side of the pause and no other silence of BREAK. Turns do not overlap."""
    gaps = [words[at + 1][1] - words[at][2] for at in range(len(words) - 1)]
    places = placed(words, text)
    made, after = [], -1
    for at, _, _ in pauses(words, loud, lowest, highest):
        if at <= after or places[at] == "elsewhere":
            continue
        first, last = at, at + 1
        while first > 0 and gaps[first - 1] < BREAK and words[at][2] - words[first - 1][1] <= LONGEST:
            first -= 1
        while last < len(words) - 1 and gaps[last] < BREAK and words[last + 1][2] - words[at + 1][1] <= LONGEST:
            last += 1
        begins = first == 0 or (gaps[first - 1] >= BREAK and hushed(loud, words[first - 1][2], words[first][1]))
        ends = last == len(words) - 1 or (gaps[last] >= BREAK and hushed(loud, words[last][2], words[last + 1][1]))
        proof = end_proof(words, last, text, loud, spoken, place, diarized)
        if begins and ends and (proof or not ended):
            made.append((first, at, last, proof))
            after = last
    return made


def boundaries(words, text) -> list[int]:
    """The words of `words` (the aligner's words of `text`, (word, start, end) in s) behind which a pause may be
    put into a synthetic turn, the longest silence behind it first: the words behind which the speaker goes on
    (`placed`: a filler or a particle as `text` says it; never the last word, never behind a mark that ends a
    sentence) with a silence of 0.12 s at least behind them; none if the longest silence is longer than a pause
    (PAUSE_S: a turn that holds one already)."""
    places = placed(words, text)
    found = [
        (words[at + 1][1] - words[at][2], at)
        for at in range(len(words) - 1)
        if places[at] != "elsewhere" and words[at + 1][1] - words[at][2] >= 0.12
    ]
    found.sort(reverse=True)
    return [at for _, at in found] if found and found[0][0] <= PAUSE_S[1] else []


def dotted(words, text) -> list[int]:
    """The words of `words` (the aligner's words of `text`, in order) that a "…" of `text` follows right behind
    them, a 、 or a blank between them aside: where the writer of a synthetic turn asked for a pause."""
    found, at = [], 0
    for k, (word, *_) in enumerate(words):
        start = text.find(word, at)
        if start < 0:
            continue
        at = start + len(word)
        if re.match(r"[、\s]*…", text[at:]):
            found.append(k)
    return found


def boundary(words, text) -> int | None:
    """The first of `boundaries`, the word with the longest silence behind it; None if there is none."""
    return next(iter(boundaries(words, text)), None)


# Dialogues of one voice out of J-CHAT (decision 0131): turns where the floor passes, acknowledgements of their own.
SHOW_TURNS = 300  # turns that a build takes of one show of J-CHAT (`jchat.show`; a part has one), at the most
QUIET = (0.2, 0.3)  # s of quiet before an acknowledgement and behind it, at the least
NOD = 1.2  # s that an acknowledgement sounds, at the most


def speakers_of(words, turns, offset) -> list:
    """For each of `words` ((word, start, end) in s of a window that begins `offset` s into its dialogue): the voice
    of the diarizer turn of `turns` ((start, end, voice) in s of the dialogue) that holds the word's middle; None
    where no turn or turns of two voices hold it."""
    found = []
    for _, start, end in words:
        middle = offset + (start + end) / 2
        holding = {voice for first, last, voice in turns if first <= middle < last}
        found.append(holding.pop() if len(holding) == 1 else None)
    return found


def proof(words, at, text, loud, voices) -> str | None:
    """How the word `at` of a window (`words`, `text`, `loud` and `voices` as for `floor_turns`) is proven to end a
    turn: "floor", `text` ends a sentence with it (`marks`), the next word is another voice's and no later word of
    its own voice or of no one voice (None: perhaps its own) in the window starts within END_S of it (its next
    sentence that soon is the same turn, whatever a listener says between); else the shared proof of M7-C1
    (`end_proof` without the manifest: "quiet"; decision 0131). None: a sentence alone is no end."""
    if at + 1 < len(words) and voices[at + 1] not in (None, voices[at]) and marks(words, text)[at][0]:
        later = range(at + 1, len(words))
        if not any(voices[k] in (None, voices[at]) and words[k][1] - words[at][2] < END_S for k in later):
            return "floor"
    return end_proof(words, at, text, loud)


def floor_turns(words, loud, voices, text, lengths, opened=True) -> list[tuple[int, int, str]]:
    """Turns of one voice in a window of a recorded dialogue: `words` the aligner's words of its text `text` (the
    corpus's, with its punctuation), `voices` the voice of each (`speakers_of`), `loud` its levels (`loudness`), and
    `opened` whether the window begins a sentence of the corpus (the text before it ends one). A run of words of
    one voice goes on through fillers, pauses up to PAUSE_S[1] and the voice's next sentence; it breaks where the
    voice changes or is None, at a longer silence, and at one of BREAK or more that is not quiet (`hushed`). It is a
    turn if it begins a sentence of its voice: behind a mark that ends one (`marks`; at the window's first word,
    `opened`), and the voice's own last word before it in the window ends one too (`opened` if it has none there: a
    listener's はい。 inside its sentence begins nothing), and ends at a word that `proof` proves; its speech lasts
    `lengths` (s). The first and the last word of each and the proof."""
    stops = [stop for stop, _ in marks(words, text)]
    made, first = [], 0
    for at, voice in enumerate(voices):
        if voice is None:
            first = at + 1
            continue
        end = proof(words, at, text, loud, voices)
        if not end and at + 1 < len(words) and voices[at + 1] == voice:
            gap = words[at + 1][1] - words[at][2]
            if gap <= PAUSE_S[1] and (gap < BREAK or hushed(loud, words[at][2], words[at + 1][1])):
                continue
        own = [k for k in range(first) if voices[k] == voice]
        opens = (stops[first - 1] if first else opened) and (stops[own[-1]] if own else opened)
        if end and opens and lengths[0] <= words[at][2] - words[first][1] <= lengths[1]:
            made.append((first, at, end))
        first = at + 1
    return made


def excerpt(words, text, first, last) -> str:
    """What `text` says from the word `first` of `words` (the aligner's words of `text`, which leave out its
    punctuation) to the word `last`, with the marks behind it; `joined` if `text` does not have them all."""
    ends, at = [], 0
    for word, *_ in words[: last + 1]:
        start = text.find(word, at)
        if start < 0:
            return joined(words, text, first, last)
        at = start + len(word)
        ends.append((start, at))
    return text[ends[first][0] : ends[last][1]] + re.match(r"\W*", text[ends[last][1] :]).group()


def taken(by_cut, seed, sizes, owned=frozenset(), room=SHOW_TURNS) -> list[tuple[str, str, list]]:
    """The turns that a build takes of the dialogues of one show: `by_cut` maps a dialogue of the corpus to the
    turns of each of its voices (`floor_turns`, in time order). The dialogues come in the order of
    sha256(seed:dialogue), `room` turns at the most, until less than `sizes[0]` is left; of each, every voice with
    `sizes[0]` turns or more gives its first `sizes[1]` turns (fewer if the room is less), a dialogue of its own: the
    voices of `owned` first, those with an acknowledgement of their own ("real voices first", decision 0129)."""
    made = []
    for cut in sorted(by_cut, key=lambda cut: hashlib.sha256(f"{seed}:{cut}".encode()).hexdigest()):
        for voice in sorted(by_cut[cut], key=lambda voice: (voice not in owned, voice)):
            if room < sizes[0]:
                return made
            if len(by_cut[cut][voice]) >= sizes[0]:
                made.append((cut, voice, by_cut[cut][voice][: min(sizes[1], room)]))
                room -= len(made[-1][2])
    return made


def acknowledgements(words, loud, voices, items) -> list[tuple[int, int, str]]:
    """The acknowledgements in a window of a recorded dialogue (`words`, `loud` and `voices` as for `floor_turns`):
    up to four words of one voice with less than BREAK between two of them (うん うん, そう です ね), whose kana is
    that of one of `items` (the user's backchannels of the bank) and that open their voice's turn right behind a
    word of another voice (so the dialogue has two speakers at least), with QUIET[0] s of quiet before them and
    QUIET[1] behind them, up to the next word (`hushed`), and NOD s of sound at the most: the first and the last
    word, and the item."""
    from saplex.text.kana import to_kana

    kana = {normalize(to_kana(item)): item for item in items}
    said = [normalize(to_kana(word)) for word, _, _ in words]
    found = []
    for at in range(1, len(words) - 1):
        if voices[at] is None or voices[at - 1] in (None, voices[at]):
            continue
        before = words[at][1] - words[at - 1][2]
        if before < QUIET[0] or not hushed(loud, words[at - 1][2], words[at][1]):
            continue
        for last in range(min(at + 3, len(words) - 2), at - 1, -1):  # the longest first: うん うん is one item
            item = kana.get("".join(said[at : last + 1]))
            if item is None or set(voices[at : last + 1]) != {voices[at]}:
                continue
            inner = max((words[k + 1][1] - words[k][2] for k in range(at, last)), default=0.0)
            behind = words[last + 1][1] - words[last][2]
            quiet = behind >= QUIET[1] and hushed(loud, words[last][2], words[last + 1][1])
            if inner < BREAK and quiet and words[last][2] - words[at][1] <= NOD:
                found.append((at, last, item))
                break
    return found
