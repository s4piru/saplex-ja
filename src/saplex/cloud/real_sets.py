"""Evaluation sets of held-out real speech (plan v2, task A1): which clips of Common Voice become conversations of
E11, clips for the character error rate and fact items, and the stored format of a set: a folder with `clips/` and
`index.json` (`name`, `kind`, `group`, `split`, `variant`, and `items` with `id`, `voice`, `clips` and `checks`).

The speaker field of Common Voice groups the clips in memory and is never written, printed or returned: a stored
voice is a counter. The sentences of the clips go to the private data volume with the audio, never to the
repository or to a log.
"""

import io
import json
import re
import shutil
import unicodedata
import wave
from collections import Counter
from hashlib import sha256
from itertools import chain, takewhile, zip_longest
from pathlib import Path

import numpy as np

from saplex.cloud.commonvoice import CLIP_NAME
from saplex.datagen.backchannel import QUIET
from saplex.eval import sets as stored_sets
from saplex.text import segment
from saplex.text.cer import normalize
from saplex.text.kana import DIGITS, count_morae, numerals, to_kana

SEED = "M7-A1"  # of every order that is drawn here
SETS = "sets"  # the folder of the sets below the mount of the private data volume
RATE = 24_000
SHORT_MS, LONG_MS = 1_500, 10_000  # the clips that are taken, by their length in the corpus
MORAE = 10  # morae of the sentence for each second of a clip, at most: more cannot be in it (decision 0017)
TURNS = 5  # clips of a conversation of E11
MOST = 2  # clips of one speaker in a set of single clips
EDGE, GAP = 0.1, 0.4  # seconds around the sound of a stored clip, and between a fact and the question behind it
TAGS = {"common-voice": "cv"}  # the start of a stored voice label
CLOSING = "。．.！!」』）) 　"
REQUESTS = ("ください", "下さい", "なさい", "ちょうだい", "お願いします", "お願いいたします")
UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10**4, "億": 10**8, "兆": 10**12}
WIDE = str.maketrans("0123456789", "０１２３４５６７８９")
KATAKANA = re.compile(r"[ァ-ヶー]{2}")
HIRAGANA = {code: code - 0x60 for code in range(ord("ァ"), ord("ヶ") + 1)}
KINDS = ("number", "time", "name")  # the types of detail a fact item asks back, and of `real_questions`
# The counters that make a number a plain quantity or a date; the others (重 of 四重の非常線, つ of 相四つ) are idioms.
COUNTERS = (
    "人 日 時 分 秒 円 年 月 回 個 本 枚 台 歳 才 度 件 冊 匹 杯 階 週間 か月 ヶ月 ヵ月 カ月 "
    "メートル キロ キロメートル センチ センチメートル グラム キログラム パーセント ドル"
).split()
NAMES = ("名詞,固有名詞,人名", "名詞,固有名詞,地名")  # the parts of speech of a proper name of a person or a place
IDIOMS = ("十分", "二度と", "万", "億", "兆")  # numerals that may be a word of their own: enough, never again, 万年筆
ENDINGS = "県都府道市区町村郡州国島駅港湾山川湖寺城氏君様"  # the kanji that may follow a name and are not of it
KANJI = re.compile("[一-鿿]")
FOREIGN = re.compile(r"[ァ-ヶー]{3}")  # katakana of a word that may be a name the tagger does not know


def is_question(sentence) -> bool:
    """Whether `sentence` asks for an answer: it ends in a question mark, in the final particle か (also かな, かね,
    かしら) or in a request (ください, なさい, お願いします)."""
    text = sentence.rstrip(CLOSING)
    if text.endswith(("？", "?")) or text.rstrip("ねよ").endswith(REQUESTS):
        return True
    spoken = [morph for morph in segment.analyse(text) if morph.reading]
    final = takewhile(lambda morph: morph.pos.startswith("助詞,終助詞"), reversed(spoken))
    return any(morph.surface in ("か", "かしら") for morph in final)


def value(written) -> int | None:
    """The number that the numerals `written` give: digits of either width, kanji with units (千九百四十五, 3万) or
    the four kanji digits of a year (一九四五). None if they are no such number (五六 is five or six) or start with a
    zero."""
    total = part = digits = 0
    text = unicodedata.normalize("NFKC", written)
    if not text or text[0] in "0〇":
        return None
    if len(text) == 4 and all(c in DIGITS for c in text):
        return int("".join(str(DIGITS.index(c)) for c in text))
    for c in text:
        if c.isdecimal():
            digits = 10 * digits + int(c)
        elif c in DIGITS and not digits:
            digits = DIGITS.index(c)
        elif c in UNITS and UNITS[c] < 10**4:
            part, digits = part + (digits or 1) * UNITS[c], 0
        elif c in UNITS:
            total, part, digits = total + (part + digits or 1) * UNITS[c], 0, 0
        else:
            return None
    return total + part + digits


def spellings(written, parts, tail="") -> list[str]:
    """The ways to write a number with its counter, or a time of several (`parts`: number and counter of each;
    `tail` is 半): as `written`, in kanji, in digits and in wide digits. A number with one counter (not a time)
    has its bare numeral in the same three styles after them: the answer 七 to 七日 is right."""
    styles = (lambda n: numerals(str(n)), str, lambda n: str(n).translate(WIDE))
    made = ["".join(style(n) + counter for n, counter in parts) + tail for style in styles]
    bare = [style(parts[0][0]) for style in styles] if len(parts) == 1 and not tail and parts[0][1] != "時" else []
    return list(dict.fromkeys([written, *made, *bare]))


def details(sentence, sure=False) -> list[dict]:
    """The details of `sentence` that a listener can be asked back, each with its `type` and the spellings that an
    `answer` may have: `number` (a number of 2 or more with a counter of COUNTERS: 七個, 2019年; its bare numeral
    is an answer too), `time` (三時, 3時15分, 七時半) and `name` (the names of persons and places that follow one
    another, of two characters or more, also in kana). None at all if the sentence has a number that is none of
    these (no counter or one outside COUNTERS, a decimal, a zero in front): a question for "the number" would
    have two answers. With `sure`, also none if a detail is in doubt: a numeral that may be a word of its own
    (IDIOMS: 十分, 二度と, 万年筆), a name in katakana beside more katakana, a name followed by a kanji that is
    none of ENDINGS (日本 of 日本語, 鈴木詩 of 鈴木詩万), or a single name beside other katakana of three or more
    characters (a second name that the tagger does not know)."""
    words, found, at, doubt = segment.TAGGER(sentence), [], 0, False

    def number(at):
        """The end of the numerals from the word `at` on, their value and the word of their counter."""
        end = at
        while end < len(words) and words[end].pos.startswith("名詞,数詞"):
            end += 1
        counted = end > at and end < len(words) and "助数詞" in words[end].pos
        return end, value("".join(word.surface for word in words[at:end])), words[end].surface if counted else ""

    while at < len(words):
        end, count, counter = number(at)
        if end > at:
            listed = at > 1 and words[at - 1].surface in ".．・、,，" and words[at - 2].pos.startswith("名詞,数詞")
            if counter not in COUNTERS or count is None or count < 2 or listed:
                return []
            doubt = doubt or "".join(word.surface for word in words[at : end + 2]).startswith(IDIOMS)
            parts, tail, end = [(count, counter)], "", end + 1
            if counter == "時":
                after, minutes, unit = number(end)
                if unit == "分" and minutes:
                    parts, end = [*parts, (minutes, unit)], after + 1
                elif end < len(words) and words[end].surface == "半":
                    tail, end = "半", end + 1
            written = "".join(word.surface for word in words[at:end])
            kind = "time" if counter == "時" else "number"
            found.append({"type": kind, "answer": spellings(written, parts, tail)})
        elif words[at].pos.startswith(NAMES):
            while end < len(words) and words[end].pos.startswith(NAMES):
                end += 1
            written = "".join(word.surface for word in words[at:end])
            kana = "".join(word.feature.kana or word.surface for word in words[at:end])
            before, after = words[at - 1].surface[-1:] if at else "", words[end].surface[:1] if end < len(words) else ""
            # A name in katakana beside more katakana is a piece of a word that the dictionary does not have.
            piece = KATAKANA.fullmatch(before + written[0]) or KATAKANA.fullmatch(written[-1] + after)
            follows = words[end].surface if end < len(words) else ""
            doubt = doubt or bool(piece) or bool(KANJI.fullmatch(follows)) and follows not in ENDINGS
            if len(written) > 1 and not piece:
                found.append({"type": "name", "answer": list(dict.fromkeys([written, kana.translate(HIRAGANA), kana]))})
        at = max(end, at + 1)
    if len(found) == 1 and found[0]["type"] == "name" and FOREIGN.search(sentence.replace(found[0]["answer"][0], "")):
        doubt = True
    return [] if sure and doubt else found


def fits(sentence, ms) -> bool:
    """Whether a clip of `ms` milliseconds is taken for `sentence`: SHORT_MS to LONG_MS long, long enough to hold
    the sentence, and the sentence has no bracket (a reading in brackets is not spoken)."""
    held = 0 < count_morae(to_kana(sentence)) * 1000 <= MORAE * ms
    return SHORT_MS <= ms <= LONG_MS and held and not re.search("[（(]", sentence)


def common_voice(validated, dev, test, probe, durations) -> dict[str, list[list[dict]]]:
    """The clips of Common Voice that the sets may take, as `dev` and `sealed`, the clips of one speaker together
    (`clip`, `sentence`, and as `seen` whether a speaker of training says the sentence too): of the rows of
    validated.tsv, those of the speakers of dev.tsv, and those of the speakers of test.tsv who spoke none of the
    clips `probe` (the 200 of M0-12, on which decisions were taken). Training reads no clip of a speaker of the two
    tables (`commonvoice.windows`). A clip `fits` its sentence, which is taken once in a split and is none of the
    probe. The order is drawn with SEED from the names of the clips; of a speaker, the sentences that training has
    not seen come first. The speaker field is read here for this choice and is not in what is returned."""
    tested = {row["client_id"] for row in test}
    probed = {row["client_id"] for row in test if row["path"] in probe}
    sides = {"dev": {row["client_id"] for row in dev} - tested, "sealed": tested - probed}
    held = sides["dev"] | tested
    trained = {normalize(row["sentence"]) for row in validated if row["client_id"] not in held}
    drawn = sorted(validated, key=lambda row: sha256(f"{SEED}:{row['path']}".encode()).hexdigest())
    made = {}
    for split, mine in sides.items():
        said, groups = {normalize(row["sentence"]) for row in validated if row["path"] in probe}, {}
        for row in drawn:
            text, clip = normalize(row["sentence"]), row["path"]
            if row["client_id"] not in mine or text in said or not CLIP_NAME.fullmatch(clip):
                continue
            if fits(row["sentence"], durations.get(clip, 0)):
                said.add(text)
                one = {"clip": clip, "sentence": row["sentence"], "seen": text in trained}
                groups.setdefault(row["client_id"], []).append(one)
        made[split] = [sorted(rows, key=lambda row: row["seen"]) for rows in groups.values()]
    return made


def apart(groups, taken) -> list[list[dict]]:
    """The clips `groups` without those whose sentence one of the rows `taken` has: the two splits share no text."""
    said = {normalize(row["sentence"]) for row in taken}
    return [[row for row in rows if normalize(row["sentence"]) not in said] for rows in groups]


def chosen(groups, talks, facts, clips) -> dict:
    """What the sets of a split take of the clips `groups` (in each the rows of one speaker), every row with the
    number of its group:

    - `e11`: `talks` conversations of TURNS clips of one group, questions and requests before other sentences, the
      groups with the most of them first;
    - `facts`: `facts` rows with exactly one detail, of which `details` is sure, which comes third, the types in
      turn while each has rows;
    - `cer`: `clips` rows.

    No clip is taken twice. `facts` and `cer` have at most MOST rows of a group, the first of every group before
    the second of any, and before any other the rows whose sentence training has not `seen`."""
    asks = {row["clip"]: is_question(row["sentence"]) for rows in groups for row in rows}
    whole = []
    for number, rows in enumerate(groups):
        first = sorted(rows, key=lambda row: not asks[row["clip"]])[:TURNS]
        if len(first) == TURNS:
            whole.append((number, [row for row in rows if row in first]))
    whole.sort(key=lambda talk: -sum(asks[row["clip"]] for row in talk[1]))
    used = {row["clip"] for _, rows in whole[:talks] for row in rows}

    def spread(rows):
        seen, rounds = Counter(), [[] for _ in range(MOST)]
        for one in sorted(rows, key=lambda one: one[1]["seen"]):
            if seen[one[0]] < MOST and one[1]["clip"] not in used:
                rounds[seen[one[0]]].append(one)
                seen[one[0]] += 1
        return [one for turn in rounds for one in turn]

    free = [(number, row) for number, rows in enumerate(groups) for row in rows]
    told = [(number, row, *found) for number, row in free if len(found := details(row["sentence"], True)) == 1]
    kinds = [spread(one for one in told if one[2]["type"] == kind) for kind in KINDS]
    asked, seen = [], Counter()
    for one in chain.from_iterable(zip_longest(*kinds)):
        if one and seen[one[0]] < MOST and len(asked) < facts:
            asked.append(one)
            seen[one[0]] += 1
    used |= {row["clip"] for _, row, _ in asked}
    return {"e11": whole[:talks], "facts": asked, "cer": spread(free)[:clips]}


def taken(picked) -> dict[str, list[dict]]:
    """The rows that each set of `picked` (of `chosen`) takes."""
    talks = [row for _, rows in picked["e11"] for row in rows]
    return {"e11": talks, "facts": [one[1] for one in picked["facts"]], "cer": [one[1] for one in picked["cer"]]}


def sets(picked, waves, asked, questions, group, split) -> dict[str, tuple[dict, dict]]:
    """The three sets of `picked` (of `chosen`) in the stored format, by name: the index of each and the samples of
    its clips by their file. `waves` has the samples of a clip of the corpus by its name, `asked` those of a
    question of `questions` (the `real_questions` of fact test v2, three for each of KINDS) by its text. A voice is
    a counter in the order in which the sets take the groups. The fact items have the distance `same`
    (the clip, GAP of silence and the question as one clip) or `next` (the question as a second clip), as even as
    may be in each type and in all, and the questions of a type take turns."""
    voices, made, turns, given = {}, {}, Counter(), Counter()

    def add(kind, number, clips, checks=()):
        name = f"{kind}-{group}-{split}"
        head = {"name": name, "kind": kind, "group": group, "split": split, "variant": "plain", "items": []}
        index, files = made.setdefault(name, (head, {}))
        item = f"{name}-{len(index['items']):03d}"
        voice = voices.setdefault(number, f"{TAGS[group]}-{split[0]}{len(voices):03d}")
        listed = [
            {"file": f"clips/{item}-{k}.wav", "text": text, "role": role} for k, (text, role, _) in enumerate(clips)
        ]
        files |= {clip["file"]: samples for clip, (_, _, samples) in zip(listed, clips, strict=True)}
        index["items"].append({"id": item, "voice": voice, "clips": listed, "checks": list(checks)})

    for number, rows in picked["e11"]:
        roles = ["question" if is_question(row["sentence"]) else "statement" for row in rows]
        add("e11", number, [(row["sentence"], role, waves[row["clip"]]) for row, role in zip(rows, roles, strict=True)])
    for number, row, detail in picked["facts"]:
        at = turns[detail["type"]]
        turns[detail["type"]] += 1
        # The distance that the type has used less, and of two equal, the one used less in all.
        near = min(("same", "next"), key=lambda far: (given[detail["type"], far], given[far]))
        given[detail["type"], near] += 1
        given[near] += 1
        question = questions[detail["type"]][at % 3]
        check, said = {"type": detail["type"], "answer": detail["answer"]}, waves[row["clip"]]
        if near == "next":
            clips = [(row["sentence"], "fact", said), (question, "question", asked[question])]
            add("facts", number, clips, [{"turn": 1, **check, "distance": "next"}])
        else:
            joined = np.concatenate([said, np.zeros(round(GAP * RATE), np.float32), asked[question]])
            add(
                "facts",
                number,
                [(row["sentence"] + question, "fact", joined)],
                [{"turn": 0, **check, "distance": "same"}],
            )
    for number, row in picked["cer"]:
        add("cer", number, [(row["sentence"], "statement", waves[row["clip"]])])
    return made


def edged(pcm) -> np.ndarray:
    """The samples `pcm` from EDGE before their first sound to EDGE behind their last. A sample sounds above QUIET
    of the level that one sample in a thousand passes: in a recording a click is not the measure."""
    loud = np.flatnonzero(np.abs(pcm) > QUIET * np.quantile(np.abs(pcm), 0.999))
    return pcm[max(0, loud[0] - round(EDGE * RATE)) : loud[-1] + 1 + round(EDGE * RATE)]


def heard(blob) -> np.ndarray:
    """The clip of the file content `blob` as a set stores it: mono at RATE, cut to its sound."""
    import soundfile
    import soxr

    samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    return edged(soxr.resample(samples.mean(axis=1), rate, RATE))


def spoken(text) -> np.ndarray:
    """`text` in the voice of Open JTalk, as a set stores a clip."""
    import pyopenjtalk
    import soxr

    samples, rate = pyopenjtalk.tts(text)
    return edged(soxr.resample(samples.astype(np.float32) / 32768, rate, RATE))


def write(root, made) -> dict:
    """Write the sets `made` (of `sets`) below `root`, each anew as `<name>/index.json` and `<name>/clips/`, the
    clips as mono 16-bit WAV at RATE (`saplex.eval.sets.write`). Returns the numbers of each: items, clips, their
    seconds, voices, clips that ask, and the checks by type and distance."""
    counts = {}
    for name, (index, files) in made.items():
        shutil.rmtree(Path(root, name), ignore_errors=True)
        stored_sets.write(Path(root, name), index, files)
        clips = [clip for item in index["items"] for clip in item["clips"]]
        counts[name] = {
            "items": len(index["items"]),
            "clips": len(clips),
            "seconds": round(sum(map(len, files.values())) / RATE, 1),
            "shortest": round(min(map(len, files.values())) / RATE, 1),
            "longest": round(max(map(len, files.values())) / RATE, 1),
            "voices": len({item["voice"] for item in index["items"]}),
            "questions": sum(clip["role"] == "question" for clip in clips),
            "checks": Counter(
                f"{check['type']} {check['distance']}" for item in index["items"] for check in item["checks"]
            ),
        }
    return counts


def pruned(index, questions) -> dict:
    """The index of a stored fact set without the items whose sentence no longer gives the detail of their check
    for sure (`details`); the others keep their ids. The sentence is the text of the first clip, without the
    question of `questions` (the `real_questions` of fact test v2) at its end for the distance `same`."""
    asked = [question for texts in questions.values() for question in texts]

    def kept(item):
        check, text = item["checks"][0], item["clips"][0]["text"]
        if check["distance"] == "same":
            text = text.removesuffix(next(question for question in asked if text.endswith(question)))
        return details(text, True) == [{"type": check["type"], "answer": check["answer"]}]

    found = index | {"items": [item for item in index["items"] if kept(item)]}
    stored_sets.check(found)
    return found


def stored(folder) -> dict:
    """What the set in `folder` holds, read back for the report: its items, its clips, the clips that are missing
    or are no mono 16-bit WAV at RATE (`wrong`), and the clips that are too short to hold their text (`fast`: more
    than MORAE morae a second)."""
    index = json.loads(Path(folder, "index.json").read_text(encoding="utf-8"))
    stored_sets.check(index)
    clips = [clip for item in index["items"] for clip in item["clips"]]
    wrong = fast = 0
    for clip in clips:
        try:
            with wave.open(str(Path(folder, clip["file"]))) as heard:
                form = (heard.getnchannels(), heard.getsampwidth(), heard.getframerate())
                fast += count_morae(to_kana(clip["text"])) * RATE > MORAE * heard.getnframes()
        except (OSError, wave.Error):
            form = None
        wrong += form != (1, 2, RATE)
    return {"items": len(index["items"]), "clips": len(clips), "wrong": wrong, "fast": fast}
