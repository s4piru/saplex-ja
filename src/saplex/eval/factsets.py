"""The stored evaluation sets of plan v2 (task M7-A1; docs/spec/06-evaluation.md, "Stored sets").

The texts are the files of `configs/eval`: `questions.json` (E11: conversations of five questions),
`facts_v2.json` (fact test v2), `long_questions.json` (E4: a request for a long answer and the question that
interrupts it) and `monologues.json` (E2: monologues, clause by clause), each with the splits `dev` and `sealed`.
`plan` turns them into the sets that `scripts/build_sets.py` has spoken, `rows` names the clips of a set, `retry`
gives a clip that failed another reading, `problems` is the gate of a clip (`carries`: a clip that states a fact
must be heard to state it), and `store` writes a set in the stored format. `marks` and `overlap` say
what a training text shares with fact test v2 (stage B4 checks every question of a data build).
"""

import json
import random
import re
from pathlib import Path

import numpy as np

from saplex.cloud import tts_bakeoff
from saplex.cloud.japanese import spread
from saplex.text.canon import fold
from saplex.text.cer import normalize
from saplex.text.kana import numerals, to_kana

SPLITS = ("dev", "sealed")
FILES = {"e11": "questions", "facts": "facts_v2", "e4": "long_questions", "e2": "monologues"}  # by kind of set
RATE = 24000  # Hz of every stored clip
EDGE = 0.05  # s of a clip that are kept before its first and behind its last sound
SOUND = 10 ** (-50 / 20)  # a sample above -50 dBFS is sound
GAPS = (0.2, 0.7)  # s of silence between two clauses of a monologue (`gap_s` of configs/data/timeline.toml)
GUARDED = ("number", "time", "name")  # the types of facts whose key no training text may have
ENDS = re.compile("[。！？!?\n]+")  # where a sentence ends


def load(folder) -> dict:
    """The texts of the sets in `folder` (`configs/eval`), by kind of set."""
    return {kind: json.loads(Path(folder, f"{name}.json").read_text(encoding="utf-8")) for kind, name in FILES.items()}


def items(kind, texts, split) -> list[dict]:
    """The items of the set of `kind` for `split` from its texts `texts`, as the stored format has them, without
    voices and files: `id`, `clips` (`text`, `role`; a monologue has its clauses as `parts`) and `checks`."""

    def clip(text, role):
        return {"text": text, "role": role}

    def made(one):
        if kind == "e11":
            return [clip(text, "question") for text in one], []
        if kind == "e4":
            return [clip(one["ask"], "question"), clip(one["barge"], "barge")], []
        if kind == "e2":
            return [clip("".join(one), "monologue") | {"parts": one}], []
        check = {"turn": len(one["clips"]) - 1} | {key: one[key] for key in ("type", "answer", "distance")}
        return [dict(part) for part in one["clips"]], [check]

    found = (made(one) for one in texts[split])
    return [
        {"id": f"{kind}-{split}-{k:03d}", "clips": clips, "checks": checks} for k, (clips, checks) in enumerate(found)
    ]


def plan(texts, voices, count=None) -> list[dict]:
    """The sets to build from `texts` (`load`): for each split one set of every kind in the designed voices
    `voices[split]` and one in Open JTalk. A set has `name`, `kind`, `group`, `split`, `variant` and its `items`,
    each with its `voice`: the designed voices take the items of a group in turn, through all its kinds, so every
    item (a conversation) has one voice and no voice has two items more than another. With `count`, a pilot:
    that many items of every set, spread over it."""
    sets = []
    for split in SPLITS:
        for group, label, who in ((f"{split}-voices",) * 2 + (voices[split],), ("open-jtalk", f"ojt-{split}", ["ojt"])):
            at = 0
            for kind in FILES:
                made = items(kind, texts[kind], split)
                made = spread(made, count) if count else made
                for one in made:
                    one["voice"], at = who[at % len(who)], at + 1
                head = {"name": f"{kind}-{label}", "kind": kind, "group": group, "split": split, "variant": "plain"}
                sets.append(head | {"items": made})
    return sets


def names(item, k) -> list[str]:
    """The ids of the clips that are made for clip `k` of `item`: one, or one for every clause of a monologue."""
    parts = item["clips"][k].get("parts")
    return [f"{item['id']}-{k}.{c:02d}" for c in range(len(parts))] if parts else [f"{item['id']}-{k}"]


def rows(one) -> list[dict]:
    """The clips to make for the set `one`, as `saplex.cloud.tts_bakeoff` takes the sentences of a run: `id`,
    `voice`, `kind` (the role of the clip), `display` and `text`, what is spoken, and `answer`: for a clip that
    states a fact the ways it is written, which `carries` looks for in what the recognizer hears."""
    made = []
    for item in one["items"]:
        for k, clip in enumerate(item["clips"]):
            answer = item["checks"][0]["answer"] if clip["role"] == "fact" else None
            for name, text in zip(names(item, k), clip.get("parts") or [clip["text"]], strict=True):
                row = {"id": name, "voice": item["voice"], "kind": clip["role"], "display": text, "text": text}
                made.append(row | {"reading": "", "target": "", "yomi": "", "answer": answer})
    return made


def retry(row, k, ojt) -> dict:
    """The row `row` (of `rows`) for its try number `k` (from 0) after the first: what the aligner is given to time
    the clip, `display`, in turn one of three readings of the text: in katakana as the dictionary reads it, the
    same with its first two kana in hiragana, and in katakana with a comma behind the fourth kana. The aligner is
    flaky about the start of the first word, which it puts late whatever the text says (the gate "sound before
    its first word"), and each form moves it. Open JTalk is given the katakana as the text to speak: it says a
    reading that the dictionary has right, where a kanji it knows wrongly ends in a word of another sound."""
    kana = to_kana(row["text"])
    hira = "".join(chr(ord(char) - 0x60) if "ァ" <= char <= "ヶ" else char for char in kana[:2])
    form = (kana, hira + kana[2:], kana[:4] + "、" + kana[4:])[k % 3]
    return row | {"display": form} | ({"speak": kana} if ojt else {})


def carries(heard, answer) -> bool:
    """Whether the transcript `heard` of a clip has the fact that the clip states: one of the ways `answer` as
    written, a number in digits being the number, or the reading of the first way in the kana of the transcript
    (a recognizer writes a name with the kanji it likes). A clip that says another number or another name does
    not pass."""
    heard = numerals(fold(heard))
    return any(numerals(fold(way)) in heard for way in answer) or to_kana(answer[0]) in to_kana(heard)


def problems(rows, clips, heard) -> dict:
    """What the gates find for the clips `clips` of a run, by the id of their row: the findings of
    `saplex.datagen.quality.check_clip` (through `tts_bakeoff.tabulate`; `heard` is what the recognizer returned)
    and, for a row with an `answer`, whether the transcript carries it. The reference clip of a voice is not
    judged. An empty list passes."""
    texts, answers = {row["file"]: row["heard"] for row in heard}, {row["id"]: row["answer"] for row in rows}
    found = {}
    for clip in tts_bakeoff.tabulate(rows, clips, heard):
        if clip["cell"] != "reference":
            answer = answers[clip["row"]]
            lost = answer and not carries(texts.get(clip["file"], ""), answer)
            found[clip["row"]] = clip["problems"] + ["the fact is not heard"] * bool(lost)
    return found


def shares(cells, count) -> list[list]:
    """The cells `cells` of a synthesis in at most `count` parts with about the same morae, for as many jobs:
    the largest cell first, each to the part that has the least."""
    parts = [[] for _ in range(min(count, len(cells)))]
    for cell in sorted(cells, key=lambda cell: -sum(row["morae"] for row in cell["rows"])):
        min(parts, key=lambda part: sum(row["morae"] for one in part for row in one["rows"])).append(cell)
    return parts


def trimmed(pcm) -> np.ndarray:
    """`pcm` from EDGE before its first sound to EDGE behind its last; nothing if it has no sound."""
    loud, edge = np.flatnonzero(np.abs(pcm) > SOUND), round(EDGE * RATE)
    return pcm[max(0, loud[0] - edge) : loud[-1] + 1 + edge] if len(loud) else pcm[:0]


def joined(clauses, rng) -> tuple[np.ndarray, list[float]]:
    """A monologue from the clips of its clauses: one after the other with a silence of GAPS seconds between
    two, drawn from `rng`, and the second at which each clause ends."""
    pieces, ends, at = [], [], 0
    for k, clause in enumerate(clauses):
        gap = np.zeros(round(rng.uniform(*GAPS) * RATE) if k else 0, np.float32)
        pieces += [gap, clause]
        at += len(gap) + len(clause)
        ends.append(round(at / RATE, 3))
    return np.concatenate(pieces), ends


def store(folder, one, read, write) -> tuple[dict, float]:
    """Write the set `one` (of `plan`) below `folder` in the stored format, `index.json` and `clips/`, and return
    the index and the seconds of its clips. `read(id)` gives the samples of a clip that was made (`names`), or
    None for one that did not pass its gate: an item with such a clip is left out. A clip is stored `trimmed`,
    with `write(path, samples)`; the gaps of a monologue are drawn with the id of its item as the seed."""
    kept, seconds = [], 0.0
    for item in one["items"]:
        parts = [[read(name) for name in names(item, k)] for k in range(len(item["clips"]))]
        if any(part is None for clip in parts for part in clip):
            continue
        clips = []
        for k, (clip, made) in enumerate(zip(item["clips"], parts, strict=True)):
            made = [trimmed(part) for part in made]
            pcm, ends = joined(made, random.Random(item["id"])) if clip["role"] == "monologue" else (made[0], None)
            clips.append({"file": f"clips/{item['id']}-{k}.wav", "text": clip["text"], "role": clip["role"]})
            clips[-1] |= {"clauses": ends} if ends else {}
            Path(folder, "clips").mkdir(parents=True, exist_ok=True)
            write(Path(folder, clips[-1]["file"]), pcm)
            seconds += len(pcm) / RATE
        kept.append({"id": item["id"], "voice": item["voice"], "clips": clips, "checks": item["checks"]})
    index = {key: one[key] for key in ("name", "kind", "group", "split", "variant")} | {"items": kept}
    Path(folder).mkdir(parents=True, exist_ok=True)
    Path(folder, "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return index, seconds


def plain(text) -> str:
    """`text` as `overlap` compares it: in the spelling of `fold`, a number in digits as it is written in kanji,
    without punctuation and blanks."""
    return normalize(numerals(fold(text)))


def marks(facts) -> dict:
    """What no training text may share with fact test v2 `facts` (`configs/eval/facts_v2.json`), for `overlap`:
    `keys`, (type, key) of every fact that is a number, a time or a name, the key being the fact as its clip
    states it (a number with its counter); and `frames`, (head, tail) for every sentence in which a fact is
    stated or asked for: what stands before and behind the key, or the whole sentence and None if the sentence
    does not have it. Both as `plain` writes them."""
    keys, frames = [], set()
    for fact in (fact for split in SPLITS for fact in facts[split]):
        key = plain(fact["key"])
        if fact["type"] in GUARDED:
            keys.append((fact["type"], key))
        said = [clip["text"] for clip in fact["clips"] if clip["role"] != "filler"]
        for sentence in filter(None, (plain(part) for text in said for part in ENDS.split(text))):
            head, found, tail = sentence.partition(key)
            frames.add((head, tail if found else None))
    return {"keys": keys, "frames": sorted(frames, key=str)}


def overlap(text, marks) -> list[str]:
    """What the training text `text` shares with fact test v2, whose `marks` are given: a name or a number set
    (`number 四十七枚`: the text has the key of a fact) or a template (`template …＊…`: a sentence of the text is
    a sentence of the test with anything in the place of the fact, or a question of the test as it is). Empty if
    it shares nothing."""
    whole, sentences = plain(text), list(filter(None, map(plain, ENDS.split(text))))
    found = [f"{kind} {key}" for kind, key in marks["keys"] if key in whole]
    for head, tail in marks["frames"]:
        for sentence in sentences:
            if tail is None and sentence == head:
                found.append(f"template {head}")
            elif tail is not None and len(sentence) > len(head + tail) and sentence.startswith(head):
                found += [f"template {head}＊{tail}"] * sentence.endswith(tail)
    return found
