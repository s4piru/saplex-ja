"""The designed voices (task M1-04): the registry, the descriptions that VoiceDesign gets, what a reference clip
says, the backchannels of the bank, and the text that the engine is given for an utterance.

Every voice is made from a description and cloned from its reference clip. A preset speaker of the engine has a
name and no description, so it cannot be registered: the rights in such a voice are not clear (design-plan 5.3).
"""

import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from saplex.datagen.readings import SPOKEN, hiragana
from saplex.datagen.schema import Record

ID = re.compile(r"[au]\d{3}")  # `a` for the agent, `u` for a user, and the number of the voice
# What the reference clip of a voice says: 20 and 27 morae, 3 to 5 s of speech. No name is in it: the recognizer
# writes サプ in Latin letters, which would count as an error of every agent voice.
REFERENCE = {
    "a": "こんにちは。今日もゆっくりお話ししましょう。",
    "u": "すみません、ちょっと聞きたいことがあるんですけど、いいですか。",
}
AGENT = "三十代の女性。落ち着いた明るい声で、丁寧にはっきりと、ややゆっくり話す。"  # decision 0029
# A user voice is one choice of each. The descriptions are Japanese (docs/reports/M1-03-tts.md).
AGES = ("十代後半", "二十代", "三十代", "四十代", "五十代", "六十代", "七十代")
GENDERS = ("女性", "男性")
TONES = ("高めの明るい声", "低めの落ち着いた声", "やわらかい声", "はっきりした声", "少しかすれた声")
TEMPOS = ("早口で", "やや早口で", "普通の速さで", "ゆっくりと")
STEP = 111  # no common factor with the 280 descriptions: a few voices already have every choice among them
# The bank (design-plan 5.3): 20 items for the agent, 15 for a user.
# The first user voice of each split. The registry numbers its 200 voices up to u228: 157 are train, 10 dev and
# 33 sealed (docs/decisions/0039-splits-as-built.md).
DEV, SEALED = 180, 190


def split(name) -> str:
    """The split of the records in which the user voice `name` speaks (spec 03: splits are by group)."""
    number = int(name[1:])
    return "sealed" if number >= SEALED else "dev" if number >= DEV else "train"


BACKCHANNELS = {
    "a": "はい ええ うん うんうん はいはい そうですね そうですか そうなんですね なるほど たしかに "
    "へえ ああ おお わかります いいですね そうでしたか ほんとうですね ええええ そうそう ふむふむ".split(),
    "u": "はい うん ええ うんうん そうそう なるほど へえ ああ "
    "そうなんだ そうですね たしかに ほんと わかる そっか ふうん".split(),
}


@dataclass
class Voice(Record):  # one line of the registry
    id: str
    description: str  # what VoiceDesign was asked for
    seed: int  # the seed of that call
    text: str  # what the reference clip says
    clip: str  # the reference clip, a path on the volume of the runs

    def __post_init__(self):
        super().__post_init__()
        self._require("id", bool(ID.fullmatch(self.id)), "expected the id of a designed voice, like a000 or u017")
        self._require("description", bool(self.description), "expected the description that the voice was made from")
        self._require("clip", bool(self.clip), "expected a reference clip")


def save(path, voices):
    """Write the registry: one `Voice` a line. ValueError if two voices have one id."""
    if len({voice.id for voice in voices}) != len(voices):
        raise ValueError("two voices of the registry have one id")
    Path(path).write_text("".join(voice.to_json() + "\n" for voice in voices), encoding="utf-8")


def load(path) -> dict[str, Voice]:
    """The voices of the registry by their id."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {voice.id: voice for voice in map(Voice.from_json, lines)}


def descriptions(count) -> list[str]:
    """The descriptions of the first `count` user voices, no two the same."""
    every = [
        f"{age}の{gender}。{tone}で、{tempo}話す。"
        for age, gender, tone, tempo in product(AGES, GENDERS, TONES, TEMPOS)
    ]
    if count > len(every):
        raise ValueError(f"{count} voices, but only {len(every)} descriptions")
    return [every[STEP * number % len(every)] for number in range(count)]


def spoken(display, fixed) -> str:
    """The text that the engine is given for `display`: every span of `fixed`, (span, reading) in their order, is
    written in hiragana unless it is kana as it stands (decision 0029)."""
    out, at = [], 0
    for span, reading in fixed:
        start = display.index(span, at)
        out.append(display[at:start] + (span if SPOKEN.issuperset(span) else hiragana(reading)))
        at = start + len(span)
    return "".join(out) + display[at:]
