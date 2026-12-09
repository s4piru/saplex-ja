"""The leak check (docs/spec/03-data-pipeline.md, "Held-out voices"): a voice that an evaluation set is spoken in
never speaks in a record that a model is trained on.

`configs/eval/heldout.json` names the held-out voices: under `qwen3_tts` the designed voices of the splits `dev`
and `sealed` (the numbers of `saplex.datagen.voices.split`), and `open_jtalk`, which is `never` a training voice.
`common_voice`, `reazonspeech` and `jchat` are the places of the rules for recordings, which the tasks that hold
out their speakers and shows fill. `basis` lists the labels (`bs-NN`) of the held-out persons of the real
conversations (`saplex.datagen.basis.held_speakers`).
"""

import json
from functools import cache
from pathlib import Path

# In the repository, and in an image that has the package at /root and the file at /configs/eval.
RULES = Path(__file__).resolve().parents[3] / "configs" / "eval" / "heldout.json"
JTALK = "ojt"  # the voice id of Open JTalk in a stored set


@cache
def load(path=RULES) -> dict:
    """The rules of `path`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(voices, path=RULES):
    """Raise ValueError if one of `voices`, the user voices of the records of the split `train` that a build
    writes or a trainer loads, is held out by the rules of `path`. A build that cannot read the rules fails too."""
    rules = load(path)
    held = {name for names in rules["qwen3_tts"].values() for name in names}
    held |= {JTALK} if rules["open_jtalk"] == "never" else set()
    held |= set(rules.get("basis") or [])
    if leaked := sorted(held.intersection(voices)):
        raise ValueError(f"held-out voices in training data: {', '.join(leaked)} ({path})")


def check_parts(kind, names, path=RULES):
    """Raise ValueError if one of the parts `names` of the recordings `kind` ("jchat") is held out by the rules of
    `path`: they list the names of the parts of each evaluation split."""
    held = {name for split in load(path)[kind].values() for name in split}
    if leaked := sorted(held.intersection(names)):
        raise ValueError(f"held-out parts in training data: {', '.join(leaked)} ({path})")
