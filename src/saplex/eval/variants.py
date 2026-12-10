"""Browser-path variants of the stored sets (task M7-A1, docs/spec/06-evaluation.md, "Stored sets"): the same items
and clips as a set, each clip after what a browser does to a user's voice. `opus16` is the round trip through Opus at
16 kbit/s that the call makes, `ns` a clip mixed with a room tone at about -60 dBFS and run through the spectral gate
of `saplex.datagen.augment` as the noise suppression of a browser would meet it. A variant set is the set `<name>`
as `<name>-<variant>` with the field `variant` set; index and ids stay."""

import json
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np

from saplex.datagen import augment
from saplex.datagen.timeline import RATE, SAMPLES, room_tone
from saplex.datagen.user_side import quiet_pauses, spans
from saplex.eval import sets

KBPS = 16  # of the variant `opus16`
TONE_DBFS = -60.0  # level of the room tone of the variant `ns`
GATE_DB = -20.0  # the most by which its gate lowers a bin: the middle of `gate_db` of configs/data/user_side.toml


def ns(wave, file, clip) -> np.ndarray:
    """`wave` with a room tone, the one of the clip `file` (the same on every run), and then the gate."""
    rng = np.random.default_rng(int.from_bytes(sha256(file.encode()).digest()[:8], "big"))
    noisy = wave + room_tone(len(wave), rng, TONE_DBFS, TONE_DBFS)[0]
    return np.clip(augment.gated(noisy, GATE_DB), -1.0, 1.0).astype(np.float32)


def frame(second) -> int:
    """The frame of the time `second`, as the training chain has it: of its sample, not truncated from its float."""
    return round(second * RATE) // SAMPLES


def silence(wave, file, clip) -> np.ndarray | None:
    """The user channel `wave` of the clip `clip` as the step `silence` of the training chain leaves it
    (`augment.silenced` with `user_side.spans` and `user_side.quiet_pauses`, the functions of the chain): digital
    silence outside the speech and inside a quiet pause. The speech and the pause of a clip of an item of `e1` are
    its `speech` and `pause`; a clip with no `speech` (a turn of `e11`) is all speech, with no pause. None where the
    pause sounds: the chain has no step `silence` for such a record, so the item stays as it is."""
    turn = {"type": "user_turn", "start_f": 0, "end_f": len(wave) // SAMPLES}
    if "speech" in clip:
        turn = {"type": "user_turn", "start_f": frame(clip["speech"][0]), "end_f": frame(clip["speech"][1])}
        turn["pause"] = [[frame(second) for second in clip["pause"]]]
    pauses = quiet_pauses([turn], wave)
    if pauses is None:
        return None
    return augment.silenced(wave, spans([turn]), pauses)


VARIANTS = {"opus16": lambda wave, file, clip: augment.opus(wave, KBPS), "ns": ns, "silence": silence}
DEFAULT = ("opus16", "ns")  # what `write` makes unless it is told: `silence` is made for a check of its own


def derive(found, name) -> tuple[dict, dict]:
    """The index and the samples (by file) of the variant `name` of the set `found` (`sets.filled`, with its
    clips): same items, voices, texts and checks, a clip of the same length. The variant `silence` marks each item
    `silenced` or not: an item of which the variant left a clip as it is (see `silence`) is a plain copy."""
    index = {key: found[key] for key in ("kind", "group", "split")} | {"name": f"{found['name']}-{name}"}
    index |= {"variant": name, "items": []}
    clips = {}
    for item in found["items"]:
        bare = [{key: value for key, value in clip.items() if key != "pcm"} for clip in item["clips"]]
        made = [VARIANTS[name](clip["pcm"], f"{found['name']}/{clip['file']}", clip) for clip in item["clips"]]
        whole = all(wave is not None for wave in made)
        index["items"].append(item | {"clips": bare} | ({"silenced": whole} if name == "silence" else {}))
        for clip, wave in zip(item["clips"], made, strict=True):
            clips[clip["file"]] = wave if whole else clip["pcm"]
    return index, clips


def write(folder, names=DEFAULT) -> dict[str, int]:
    """Write the variants `names` of the set in `folder` beside it, as `<folder>-<variant>`; the number of items of
    each, and for `silence` also, as `<name>/silenced`, how many of them it silenced (the others are plain copies).
    A sealed set is read here without a line in `sets.USED`: its clips are processed, not scored; `silence` is for
    the sets of dev alone."""
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    if "silence" in names and index["split"] != "dev":
        raise ValueError(f"set {index['name']!r}: the variant silence is made of a set of dev")
    found = sets.filled(folder, index)
    sets.check(found)
    made = {}
    for name in names:
        index, clips = derive(found, name)
        target = folder.with_name(index["name"])
        shutil.rmtree(target, ignore_errors=True)
        sets.write(target, index, clips)
        made[index["name"]] = len(index["items"])
        if name == "silence":
            made[f"{index['name']}/silenced"] = sum(item["silenced"] for item in index["items"])
    return made


def split(runs, index) -> dict[str, dict]:
    """The rows of the runs `runs` of a plan (`result.json`) of the variant `silence` with the index `index` and of
    its plain set, by run name, each by the variant's mark `silenced`: for the items it silenced and for the plain
    copies, the rows, and of them those with `taken` (E1: the turn was taken in the pause) or with `answered` (E11).
    The paired readout is `silenced` of the variant's run against `silenced` of the plain run: the same items."""
    marks = {item["id"]: item["silenced"] for item in index["items"]}
    found = {}
    for run in (one for one in runs if one["name"] in (index["name"], index["name"].removesuffix("-silence"))):
        counts = found[run["name"]] = {mark: {"rows": 0, "taken": 0, "answered": 0} for mark in ("silenced", "plain")}
        for row in run["rows"]:
            one = counts["silenced" if marks[row["id"]] else "plain"]
            one["rows"] += 1
            one["taken"] += bool(row.get("taken"))
            one["answered"] += bool(row.get("answered"))
    return found
