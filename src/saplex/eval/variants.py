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
from saplex.datagen.timeline import room_tone
from saplex.eval import sets

KBPS = 16  # of the variant `opus16`
TONE_DBFS = -60.0  # level of the room tone of the variant `ns`
GATE_DB = -20.0  # the most by which its gate lowers a bin: the middle of `gate_db` of configs/data/user_side.toml


def ns(wave, file) -> np.ndarray:
    """`wave` with a room tone, the one of the clip `file` (the same on every run), and then the gate."""
    rng = np.random.default_rng(int.from_bytes(sha256(file.encode()).digest()[:8], "big"))
    noisy = wave + room_tone(len(wave), rng, TONE_DBFS, TONE_DBFS)[0]
    return np.clip(augment.gated(noisy, GATE_DB), -1.0, 1.0).astype(np.float32)


VARIANTS = {"opus16": lambda wave, file: augment.opus(wave, KBPS), "ns": ns}


def derive(found, name) -> tuple[dict, dict]:
    """The index and the samples (by file) of the variant `name` of the set `found` (`sets.filled`, with its
    clips): same items, voices, texts and checks, a clip of the same length."""
    index = {key: found[key] for key in ("kind", "group", "split")} | {"name": f"{found['name']}-{name}"}
    index |= {"variant": name, "items": []}
    clips = {}
    for item in found["items"]:
        bare = [{key: value for key, value in clip.items() if key != "pcm"} for clip in item["clips"]]
        index["items"].append(item | {"clips": bare})
        for clip in item["clips"]:
            clips[clip["file"]] = VARIANTS[name](clip["pcm"], f"{found['name']}/{clip['file']}")
    return index, clips


def write(folder) -> dict[str, int]:
    """Write every variant of the set in `folder` beside it, as `<folder>-<variant>`; the clips and the number of
    items of each. A sealed set is read here without a line in `sets.USED`: its clips are processed, not scored."""
    folder = Path(folder)
    found = sets.filled(folder, json.loads((folder / "index.json").read_text(encoding="utf-8")))
    sets.check(found)
    made = {}
    for name in VARIANTS:
        index, clips = derive(found, name)
        target = folder.with_name(index["name"])
        shutil.rmtree(target, ignore_errors=True)
        sets.write(target, index, clips)
        made[index["name"]] = len(index["items"])
    return made
