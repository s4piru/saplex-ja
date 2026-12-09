"""The data of stage 1b on the new ear (task M7-B4; docs/spec/03-data-pipeline.md, "Fresh questions for stage 1b"):
what a build of it checks, how the uses of a text get their voice and their chain, and the folders that the loader
of stage 1b (`scripts/train_thinker.py::uttered`) reads.

A use is one utterance: a question of `saplex.datagen.details` spoken by a designed voice of the training split, plain
or through a chain of `saplex.datagen.augment`, or the sentence of a recorded clip with a detail
(`saplex.cloud.real_sets.details`). Its answer is what the frozen thinker writes to its text, and is kept only if it
repeats every detail (`saplex.eval.sets.right`). A folder of a shard has the files that `teach` writes
(`train.npz`, `train.json`, `answers.json`) and `meta.json`: for each utterance its id, text, source, kind (`plain`,
`processed`, `real`), voice, chain, details, pair and split. The waves the codec took are kept at 16 kHz in
`audio.flac` of the same folder name on the private data volume (`user_audio`).
"""

import json
import random
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from saplex.datagen import augment, heldout, voices
from saplex.datagen.encode import RATE, SAMPLES
from saplex.eval import factsets, sets

KINDS = ("plain", "processed", "real")
NUMERALS = "〇一二三四五六七八九十百千万"
LEAST = 8  # characters around the key of a frame, as in the frames of fact test v2
PAD = 0.3  # s of silence before and behind an utterance, so that the chain has room around the speech
USER_RATE = 16000  # Hz of the user's audio kept beside the codes (`user_audio`)


def marks(facts, real=(), extra=()) -> dict:
    """What no training text may share with the evaluation, for `overlap`: the names, number sets and templates of
    fact test v2 `facts` (`saplex.eval.factsets.marks`), and as whole sentences every text of `extra` (the generic
    questions of fact test v2) and every sentence of the stored sets of real speech `real` (their `index.json`).
    The facts of the real sets are common words of those sentences (日本, 東京, 十分): only their sentences are held."""
    found = factsets.marks(facts)
    sentences = [clip["text"] for index in real for item in index["items"] for clip in item["clips"]]
    plain = [factsets.plain(part) for text in [*extra, *sentences] for part in factsets.ENDS.split(text)]
    whole = {head for head, tail in found["frames"] if tail is None} | set(filter(None, plain))
    # A sentence that has to be the same is looked up in a set: the stored sets of real speech hold thousands.
    # A frame with next to nothing around its key (a stored sentence that is the key alone) would hold every text.
    frames = [one for one in found["frames"] if one[1] is not None and len(one[0] + one[1]) >= LEAST]
    return found | {"frames": frames, "whole": whole}


def question_texts(facts) -> list[str]:
    """The generic questions of fact test v2 that ask back what was said (`real_questions`)."""
    return [text for texts in facts["real_questions"].values() for text in texts]


def alone(key, whole) -> bool:
    """Whether the number or time `key` stands in `whole` as a number of its own: no numeral before or behind it, so
    十分 is not in 二十分 and 十時 not in 十時十五分 (both as `factsets.plain` writes them)."""
    return bool(re.search(f"(?<![{NUMERALS}]){re.escape(key)}(?![{NUMERALS}])", whole))


def overlaps(text, found) -> list[str]:
    """What `text` shares with the evaluation: a name, the number set or time of a fact (`saplex.eval.factsets.overlap`,
    but a number that is part of a longer one is another number), a template, or a whole sentence of `marks`."""
    whole = factsets.plain(text)
    sentences = filter(None, map(factsets.plain, factsets.ENDS.split(text)))
    kept = [
        one
        for one in factsets.overlap(text, found)
        if not one.startswith(("number ", "time ")) or alone(one.split(" ", 1)[1], whole)
    ]
    return kept + [f"template {one}" for one in sentences if one in found["whole"]]


def guard(texts, found):
    """Raise ValueError if a text of `texts` shares a name, a number set or a template with the evaluation
    (`marks`): the build stops, it does not note it. The message has the count and the first findings."""
    bad = [(text, one) for text in texts if (one := overlaps(text, found))]
    if bad:
        raise ValueError(f"{len(bad)} training texts share {bad[0][1]} with the evaluation, as {bad[0][0]!r}")


def digits(text) -> str:
    """`text` with its numbers in digits (`saplex.eval.sets.numbers`) and no comma of thousands: 4,200円 is 4200円."""
    return re.sub(r"(?<=\d),(?=\d{3})", "", sets.numbers(text))


def says(text, one) -> bool:
    """Whether `text` says the detail `one`: a name in one of its spellings (`right`); a number or a time as that
    number with its counter, in kanji or in digits, so 17箱 is not in 77箱 or 117箱 and 3時 not in 13時 or 3時半.
    The bare numeral of a number does not count."""
    if one["type"] == "name":
        return sets.right(text, one["forms"])
    whole, ways = digits(text), {digits(way) for way in one["forms"]}
    return any(re.search(rf"(?<!\d){re.escape(way)}(?![\d半])", whole) for way in ways if not way.isdecimal())


def heard(transcript, found) -> bool:
    """Whether the recognizer's `transcript` of a clip has every detail of `found`: a name also by its kana reading
    (`saplex.eval.factsets.carries`), a number or a time as `says` takes it."""
    return all(
        factsets.carries(transcript, one["forms"]) if one["type"] == "name" else says(transcript, one) for one in found
    )


def covers(reply, found) -> bool:
    """Whether `reply` repeats every detail of `found` (`says`): a number stands as that number with its counter,
    in kanji or in digits; the bare numeral does not count."""
    return all(says(reply, one) for one in found)


def copied(pieces, found) -> list[bool]:
    """Which tokens of an answer copy a detail of `found`, for the loss weights of stage 1b: `pieces` is the text of
    each token, and for each detail every shortest run of tokens that says it (`says`) where the answer says it is
    marked. The token behind a run is read with it: 3時 is not said where 半 follows."""
    marked = [False] * len(pieces)
    for one in found:
        start = 0
        while start < len(pieces):

            def said(first, end, one=one):
                return says("".join(pieces[first:end]), one)

            ends = range(start + 1, len(pieces) + 1)
            end = next((end for end in ends if said(start, end) and said(start, min(end + 1, len(pieces)))), None)
            if end is None:
                break
            first = next(first for first in range(end - 1, start - 1, -1) if said(first, end))
            marked[first:end] = [True] * (end - first)
            start = end
    return marked


def train_voices(path, count, seed) -> list[str]:
    """`count` user voices of the training split in the registry `path` (not the agent `a000`), in the order of a
    hash with `seed`; the leak check (`heldout.check`) refuses a held-out voice among them."""
    names = [name for name in voices.load(path) if name[0] == "u" and voices.split(name) == "train"]
    names.sort(key=lambda name: zlib.crc32(f"{seed}:{name}".encode()))
    heldout.check(names[:count])
    return names[:count]


def number_of(seed, *names) -> int:
    return zlib.crc32(":".join(map(str, (seed, *names))).encode())


def split_of(unit, seed, dev) -> str:
    """`dev` of the units (a question or a pair, a recorded clip) are of the split `dev`: the same texts and
    voices as training, held back to measure the gap between the loss on seen and unseen questions."""
    return "dev" if random.Random(f"{seed}:{unit}:split").random() < dev else "train"


def plan(rows, names, shares, times, seed, dev=0.0) -> list[dict]:
    """The uses of the synthetic questions `rows`: `times` of each, as dicts with `id` (`<id>-<use>`), `kind`
    (`plain` or `processed` by the shares of `[mix]` of `configs/data/user_side.toml`), `voice` of `names`, `split`
    and `seed` of its chain. A pair is read in one voice, with one kind and one chain; the uses of one text have
    different voices (so `times` is at most the voices) and different chains."""
    if times > len(names):
        raise ValueError(f"{times} uses of a text need as many voices, there are {len(names)}")
    made, units = [], {}
    for row in rows:
        units.setdefault(row["pair"]["id"] if row["pair"] else row["id"], []).append(row)
    chance = shares["processed"] / (shares["processed"] + shares["plain"])
    for unit, members in units.items():
        first, split = random.Random(f"{seed}:{unit}").randrange(len(names)), split_of(unit, seed, dev)
        for use in range(times):
            kind = "processed" if random.Random(f"{seed}:{unit}:{use}").random() < chance else "plain"
            for row in members:
                made.append(
                    {"id": f"{row['id']}-{use}", "row": row["id"], "use": use, "kind": kind, "split": split}
                    | {"voice": names[(first + use) % len(names)], "seed": number_of(seed, unit, use)}
                )
    return made


def recorded(rows, times, seed, dev=0.0) -> list[dict]:
    """The uses of the recorded turns `rows`: `times` of each, of kind `real` in the voice of the clip. The split
    is drawn from the text (`factsets.plain`), so a sentence read by several speakers lands in one split; the
    chain seed is drawn from the row."""
    return [
        {"id": f"{row['id']}-{use}", "row": row["id"], "use": use, "kind": "real", "voice": row["voice"]}
        | {"split": split_of(factsets.plain(row["text"]), seed, dev), "seed": number_of(seed, row["id"], use)}
        for row in rows
        for use in range(times)
    ]


def strangers(uses, said) -> list[str]:
    """The ids of the uses of `uses` that have a clip in `said` (`{use id: {run, file}}`, the file
    `line/<voice>/<use id>.wav`) spoken by another voice than theirs: a run resumed with other options."""
    return [
        use["id"] for use in uses if use["id"] in said and Path(said[use["id"]]["file"]).parent.name != use["voice"]
    ]


def reuse(made) -> bool:
    """Whether every text that is used more than once has a different voice and a different chain seed in each of
    its uses."""
    by_text = {}
    for use in made:
        by_text.setdefault(use["row"], []).append((use["voice"], use["seed"]))
    return all(len({v for v, _ in one}) == len(one) == len({s for _, s in one}) for one in by_text.values())


def share_of(rows, key) -> dict:
    """How often each value of `key(row)` is there, as a share of `rows`."""
    count = Counter(key(row) for row in rows)
    return {value: round(number / len(rows), 4) for value, number in count.most_common()} if rows else {}


def meta_of(row, **more) -> dict:
    """The meta of an utterance: what a loss weight and a scorer need of its details, in every spelling."""
    keys = (
        "id",
        "text",
        "source",
        "kind",
        "voice",
        "seed",
        "chain",
        "details",
        "pair",
        "frame",
        "topic",
        "split",
        "use",
    )
    return {key: row.get(key) for key in keys} | more


def write_folder(folder, codes, rows, answers) -> None:
    """The folder of a shard in the format of `teach` and the meta of its `rows`, in the order of `rows`: `codes`
    are arrays int16 [T, 8], `answers` the ids of the teacher's answer to each."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "train.npz", codes=np.concatenate(codes), ends=np.cumsum([len(one) for one in codes]))
    (folder / "train.json").write_text(json.dumps([row["text"] for row in rows], ensure_ascii=False), encoding="utf-8")
    (folder / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps([meta_of(row) for row in rows], ensure_ascii=False), encoding="utf-8")


def user_audio(waves) -> np.ndarray:
    """The utterances `waves` (at RATE, whole frames, as `utterance` gives them) at USER_RATE, one after the other:
    utterance i is samples `ends[i - 1] * 1280` to `ends[i] * 1280` of it, `ends` those of `train.npz`."""
    return np.concatenate([augment.resampled(w, len(w) * USER_RATE // RATE) for w in waves]).astype(np.float32)


def utterance(wave, speech, kind, seed, cfg) -> tuple[np.ndarray, list[dict]]:
    """The samples of an utterance that the codec takes, and the chain that they went through. `wave` is a clip at
    RATE, `speech` the seconds in it at which the speech begins and ends, `kind` as in KINDS and `cfg` the tables
    `[processed]` and `[real]` of `configs/data/user_side.toml`. PAD of silence is put before and behind the
    clip; a chain (`saplex.datagen.augment.process`) then runs over it with the pads as the room around the
    speech; a recorded clip is first said faster or slower with the chance of `speed` in its table, and the
    result is filled up to whole frames."""
    rng, steps = random.Random(f"fresh:{seed}"), []
    if kind == "real" and rng.random() < cfg["real"]["speed"]:
        rate = round(rng.uniform(*cfg["real"]["speed_rate"]), 3)
        wave, speech, steps = augment.speed(wave, rate), [at / rate for at in speech], [{"step": "speed", "rate": rate}]
    pad = round(PAD * RATE)
    wave = np.concatenate([np.zeros(pad, np.float32), wave, np.zeros(pad, np.float32)])
    spans = [(pad + round(speech[0] * RATE), pad + round(speech[1] * RATE))]
    if kind != "plain":
        wave, chain = augment.process(wave, spans, seed, cfg["processed" if kind == "processed" else "real"])
        steps += chain
    return np.pad(wave, (0, -len(wave) % SAMPLES)), steps
