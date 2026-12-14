"""The stored evaluation sets (docs/spec/06-evaluation.md, "Stored sets"): a folder with `index.json` and the clips
that it names. A set is written once and read by every run, so that two runs have the same items."""

import json
import re
import time
import wave
from pathlib import Path

import numpy as np

from saplex.text import canon

CLIPS = {"e11": (5, 5), "facts": (1, 5), "e4": (2, 2), "e2": (1, 1), "cer": (1, 1), "e1": (1, 1)}  # clips of an item
GROUPS = ("dev-voices", "sealed-voices", "open-jtalk", "common-voice", "reazonspeech", "jchat", "owner")
SPLITS = ("dev", "sealed")
ROLES = ("question", "fact", "filler", "statement", "barge", "monologue")
TYPES = ("topic", "number", "time", "name")
DISTANCES = ("same", "next", "later")
GATES = (4,)  # the gate of the plan at which a sealed set may be read: the release gate (M7-D5)
HOMES = ("/runs/M7-A1/sets", "/voices/sets")  # where a job finds a set by its name: synthetic, then recorded
USED = "/runs/M7-A1/used.jsonl"  # one line for each use of a sealed set, on the volume that every job mounts to write
RATE = 24000
DIGITS = {char: at % 10 for at, char in enumerate("〇一二三四五六七八九")} | {"零": 0}  # kanji numerals
UNITS = {"十": 10, "百": 100, "千": 1000}
HIRAGANA = {code: code - 0x60 for code in range(ord("ァ"), ord("ヶ") + 1)}  # of every katakana


def check(index) -> None:
    """ValueError unless `index` is the index of a stored set: its `name`, `kind`, `group`, `split` and `variant`,
    and `items` with ids of their own, each with a `voice`, the `clips` of its kind (`CLIPS`; the second clip of
    an item of `e4` is the barge-in, the one of `e2` a monologue with the ends of its clauses in seconds, the one
    of `cer` has its text, the one of `e1` its `speech` and the `pause` inside it in seconds) named
    `clips/<id>-<k>.wav`, and `checks`, the facts asked for: one for an item of `facts`, each with the turn it is
    scored behind, its type, its distance and the accepted spellings."""

    def need(right, what):
        if not right:
            raise ValueError(f"set {index.get('name')!r}: {what}")

    kind, items = index.get("kind"), index.get("items")
    need(all(isinstance(index.get(key), str) and index[key] for key in ("name", "variant")), "no name or no variant")
    for key, allowed in (("kind", tuple(CLIPS)), ("group", GROUPS), ("split", SPLITS)):
        need(index.get(key) in allowed, f"{key} is {index.get(key)!r}, not one of {allowed}")
    need(isinstance(items, list) and items, "no items")
    names = [item.get("id") for item in items]
    need(len(set(names)) == len(names), "two items have one id")
    for item in items:
        name, clips, checks = item.get("id"), item.get("clips"), item.get("checks")
        need(isinstance(name, str) and name and isinstance(item.get("voice"), str) and item["voice"], "no id or voice")
        need(isinstance(clips, list) and isinstance(checks, list), f"{name}: no clips or no checks")
        need(CLIPS[kind][0] <= len(clips) <= CLIPS[kind][1], f"{name}: {len(clips)} clips for the kind {kind}")
        for k, clip in enumerate(clips):
            need(clip.get("file") == f"clips/{name}-{k}.wav", f"{name}: clip {k} is the file {clip.get('file')!r}")
            need(isinstance(clip.get("text"), str) and clip.get("role") in ROLES, f"{name}: clip {k}: text or role")
            ends = clip.get("clauses")
            need((ends is not None) == (clip["role"] == "monologue"), f"{name}: clauses are of a monologue alone")
            need(not ends or ends == sorted(ends) and ends[0] > 0, f"{name}: the clause ends are not in order")
        need(kind != "e4" or clips[1]["role"] == "barge", f"{name}: the second clip is no barge-in")
        need(kind != "e2" or clips[0]["role"] == "monologue" and clips[0]["clauses"], f"{name}: no monologue")
        need(kind != "cer" or clips[0]["text"], f"{name}: no reference text")
        if kind == "e1":
            (start, end), (first, last) = clips[0].get("speech", (0, 0)), clips[0].get("pause", (0, 0))
            need(start < first < last < end, f"{name}: no pause inside the speech")
        need(kind != "facts" or len(checks) == 1, f"{name}: {len(checks)} checks for an item of facts")
        for one in checks:
            turn, ways = one.get("turn"), one.get("answer")
            need(isinstance(turn, int) and 0 <= turn < len(clips), f"{name}: a check behind the turn {turn!r}")
            need(one.get("type") in TYPES and one.get("distance") in DISTANCES, f"{name}: type or distance of a check")
            need(
                isinstance(ways, list) and ways and all(isinstance(way, str) and way for way in ways), f"{name}: answer"
            )


def find(name) -> Path:
    """The folder of the set `name` in a job: `name` itself if it is a path from the root, else the first of HOMES
    that has it."""
    if str(name).startswith("/"):
        return Path(name)
    found = [Path(home, name) for home in HOMES if Path(home, name, "index.json").exists()]
    if not found:
        raise FileNotFoundError(f"no set {name!r} below {' or '.join(HOMES)}")
    return found[0]


def read(folder, gate=None, run="") -> dict:
    """The index of the set in `folder` (`check`). A set of the split `sealed` is read only for a gate of GATES,
    named by `gate`: then `USED` gains a line with the set, the gate, the time and `run`, the run that reads it,
    unless it has one of that set, gate and run already, so that every use of a sealed set is on record once.
    PermissionError without such a gate."""
    folder = Path(folder)
    found = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    check(found)
    if found["split"] == "sealed":
        if gate not in GATES:
            raise PermissionError(f"set {found['name']!r} is sealed: it is read at the gate {GATES[0]} alone")
        lines = Path(USED).read_text(encoding="utf-8").splitlines() if Path(USED).exists() else []
        if not any(
            (one["set"], one["gate"], one["run"]) == (found["name"], gate, run) for one in map(json.loads, lines)
        ):
            used = {"set": found["name"], "gate": gate, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            Path(USED).parent.mkdir(parents=True, exist_ok=True)
            with Path(USED).open("a", encoding="utf-8") as file:
                file.write(json.dumps(used | {"run": run}) + "\n")
    return found


def lengths(folder, run, edge) -> tuple[dict, int]:
    """The index of the set in `folder` for the leak check of the training data (`scripts/user_side.py::clean`),
    each clip with `seconds`, the shortest and the longest that its speech may last: its stored `speech` span twice,
    else the length of its file from its header (no sample is read) less `edge` at each end, and less nothing (a
    clip keeps up to `edge` around its sound, less where the recording ends sooner); and how many headers were
    opened. The check is no gate of GATES, which alone may read a sealed set's audio: a sealed set read here gains a
    line in `USED` with the gate "leak" and `run`."""
    folder = Path(folder)
    found = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    check(found)
    if found["split"] == "sealed":
        used = {"set": found["name"], "gate": "leak", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        Path(USED).parent.mkdir(parents=True, exist_ok=True)
        with Path(USED).open("a", encoding="utf-8") as file:
            file.write(json.dumps(used | {"run": run}) + "\n")
    opened = 0
    for clip in (clip for item in found["items"] for clip in item["clips"]):
        if "speech" in clip:
            clip["seconds"] = [clip["speech"][1] - clip["speech"][0]] * 2
        else:
            with wave.open(str(folder / clip["file"])) as file:
                length = file.getnframes() / file.getframerate()
            clip["seconds"] = [length - 2 * edge, length]
            opened += 1
    return found, opened


def load(folder, gate=None, run="") -> dict:
    """The set in `folder`: its `index`, with every clip's `pcm`, its samples as floats. A clip is mono at 24 kHz
    in 16 bits."""
    return filled(folder, read(folder, gate, run))


def filled(folder, found) -> dict:
    """The index `found` of the set in `folder` with every clip's `pcm`."""
    folder = Path(folder)
    for item in found["items"]:
        for clip in item["clips"]:
            with wave.open(str(folder / clip["file"])) as file:
                shape = (file.getnchannels(), file.getsampwidth(), file.getframerate())
                if shape != (1, 2, RATE):
                    raise ValueError(f"{clip['file']}: {shape}, expected mono, 16 bits and {RATE} Hz")
                clip["pcm"] = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768
    return found


def arabic(run) -> str:
    """The number that the run of numerals `run` writes, in digits: 二十 is 20, 三百 300, 一万二千 12000, 100万
    1000000, and a run without a unit, as 二〇二四 or 2024, is read digit by digit."""
    if not any(char in UNITS or char == "万" for char in run):
        return "".join(str(DIGITS.get(char, char)) for char in run)
    total = section = digit = 0
    for char in run:
        if char in UNITS:
            section += (digit or 1) * UNITS[char]
            digit = 0
        elif char == "万":
            total, section, digit = total + (section + digit or 1) * 10000, 0, 0
        elif char in "0123456789":
            digit = 10 * digit + int(char)
        else:
            digit = DIGITS[char]
    return str(total + section + digit)


def numbers(text) -> str:
    """`text` as `saplex.text.canon.fold` spells it, without the commas that group thousands, with every run of
    numerals in digits (`arabic`), so that 五時半, 5時半 and ５時半 are one spelling, and 1,500 and 千五百 too."""
    grouped = re.sub(r"(?<=\d),(?=\d{3})", "", canon.fold(text))
    return re.sub(f"[0-9{''.join(DIGITS)}十百千万]+", lambda found: arabic(found.group()), grouped)


def right(reply, answers) -> bool:
    """Whether `reply` has one of the accepted spellings `answers` of a fact, both as `numbers` spells them, with
    katakana as hiragana. A spelling that starts or ends with a digit is not matched inside a longer number: 二 is
    not in 二十."""
    text = numbers(reply).translate(HIRAGANA)

    def found(way):
        before, after = r"(?<!\d)" * way[:1].isdigit(), r"(?!\d)" * way[-1:].isdigit()
        return re.search(before + re.escape(way) + after, text)

    return any(found(numbers(way).translate(HIRAGANA)) for way in answers)


def write(folder, index, clips) -> None:
    """Write the set index (`check`) to `folder` (a set that is there is written again): `index.json` and every
    clip, whose samples `clips` has by its file, as floats, in 16 bits."""
    check(index)
    folder = Path(folder)
    (folder / "clips").mkdir(parents=True)
    for item in index["items"]:
        for clip in item["clips"]:
            with wave.open(str(folder / clip["file"]), "wb") as file:
                file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                file.writeframes(np.clip(np.rint(clips[clip["file"]] * 32768), -32768, 32767).astype("<i2").tobytes())
    (folder / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
