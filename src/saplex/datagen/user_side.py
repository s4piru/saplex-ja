"""The user side of a training build (docs/spec/03-data-pipeline.md, "User side"): what of a record is the user's
speech, the leak rule, the dialogues of one recorded speaker, and the mix of the pools that a training run reads.
"""

import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from saplex.datagen.timeline import SAMPLES
from saplex.datagen.voices import DEV

HELD_VOICES = frozenset(f"u{number:03d}" for number in range(DEV, 1000))  # the dev and the sealed designed voices
SOUNDS = ("user_turn", "user_aizuchi")  # the events in which the user is heard


def spans(events) -> list[tuple[int, int]]:
    """The samples (first, behind the last) of what the user says in a record with the events `events`."""
    return [(e["start_f"] * SAMPLES, (e["end_f"] + 1) * SAMPLES) for e in events if e["type"] in SOUNDS]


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


BARGE_IN = 8  # times that stage 4a reads the barge-in records over the dialogues of 3b, as in M4-03


def stages(kinds, shares, seed) -> dict:
    """For each stage of the run of plan v2 (2, 3a, 3b, 4a, 4b), the folders that its `--data` names and what it
    then reads: training records and hours by pool and kind. `kinds` maps a kind of set (`single`, `dialogues`,
    `bargein`, `backchannel`) to its pools, and a pool to its folders with the training records and hours of
    each. Every kind is a `mix` of its pools at `shares` (a kind without one of the pools at the shares of the
    others among themselves) of as many records as its plain pool has: a stage reads as much as before the user
    side, a small pool more than once. 2 and 3a read the single turns, 3b the dialogues, 4a the dialogues and
    BARGE_IN times the barge-in records, 4b what 4a reads and the backchannel records."""
    where, mixed = {}, {}
    for kind, pools in kinds.items():
        total = sum(shares[pool] for pool in pools)
        counts = {pool: {folder: count for folder, (count, _) in folders.items()} for pool, folders in pools.items()}
        size = sum(counts["plain"].values())
        mixed[kind] = mix(counts, {pool: shares[pool] / total for pool in pools}, seed, size)[0]
        where |= {folder: (pool, kind, *one) for pool, folders in pools.items() for folder, one in folders.items()}
    talks = mixed["dialogues"] + BARGE_IN * mixed["bargein"]
    data = {"2": mixed["single"], "3a": mixed["single"], "3b": mixed["dialogues"], "4a": talks}
    data["4b"] = talks + mixed["backchannel"]
    out = {}
    for stage, folders in data.items():
        read = {}
        for folder in folders:
            pool, kind, count, hours = where[folder]
            was = read.get(f"{pool} {kind}", {"records": 0, "hours": 0.0})
            read[f"{pool} {kind}"] = {"records": was["records"] + count, "hours": was["hours"] + hours}
        read = {name: one | {"hours": round(one["hours"], 2)} for name, one in sorted(read.items())}
        out[stage] = {"data": ",".join(folders), "read": read}
    return out


def stage_data(data) -> str:
    """What `--data` of a trainer names: `<file>.json:<stage>` the folders of the stage in a manifest of the user
    side (`stages`, written by `scripts/user_side.py::manifest`), anything else the folders as they are."""
    if ".json:" not in data:
        return data
    file, stage = data.rsplit(":", 1)
    return json.loads(Path(file).read_text(encoding="utf-8"))["stages"][stage]["data"]


PLACE = 3  # quiet frames in a row inside a turn of the user: a place between two words, where a pause may be put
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


def places(levels, events, label, fed, pad) -> list[int]:
    """Where a pause may be put into the turns of the user in a record: for each `user_turn` without a pause of
    its own, the middle of its longest silence (`silences`) of PLACE or more frames in and around which the agent
    is fed and gives `pad`: the frame before which frames are put in, with a quiet frame of the turn on either
    side."""
    found = []
    for turn in (event for event in events if event["type"] == "user_turn" and not event.get("pause")):
        runs = [
            (a, b)
            for a, b in silences(levels, turn)
            if b - a >= PLACE and {*label[a - 1 : b + 1], *fed[a - 1 : b + 1]} == {pad}
        ]
        if runs:
            a, b = max(runs, key=lambda run: run[1] - run[0])
            found.append((a + b) // 2)
    return found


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
