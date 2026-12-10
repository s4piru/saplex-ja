"""The records that the stages of the data pipeline write and read (docs/spec/03-data-pipeline.md, "Records").

A record holds text, token IDs, times, counts and ids, never audio. It is checked when it is made and again when it
is written, so `from_json` accepts only records that `to_json` can write.
"""

import json
import math
from dataclasses import dataclass, fields
from types import UnionType
from typing import get_args, get_origin

ROLES = ("user", "agent")
KINDS = ("question", "statement", "trailing", "short", "backchannel", "stop_phrase", "monologue")
SPLITS = ("train", "dev", "sealed")  # the sets of docs/spec/06-evaluation.md
EVENTS = ("user_turn", "agent_turn", "barge_in", "user_aizuchi", "agent_backchannel", "script")

_JSON = str | int | float | bool | None | list | dict  # what a list or a dict holds if its type names no item type


def _fits(value, hint) -> bool:
    """Whether `value` is what `json.loads` gives for a value of the type `hint`.

    Types are exact: a bool is no int, an int is no float, a tuple is no list. A float is finite and a key is a str.
    """
    if isinstance(hint, UnionType):
        return any(_fits(value, option) for option in get_args(hint))
    kind, items = get_origin(hint) or hint, get_args(hint)
    if kind is list:
        return type(value) is list and all(_fits(item, items[0] if items else _JSON) for item in value)
    if kind is dict:
        item_hint = items[1] if items else _JSON
        return type(value) is dict and all(type(key) is str and _fits(item, item_hint) for key, item in value.items())
    if kind is float:
        return type(value) is float and math.isfinite(value)
    return type(value) is kind


class Record:
    """What the records share: the check of their fields and their JSON form, one line per record."""

    def __post_init__(self):
        for field in fields(self):
            expected = field.type if get_args(field.type) else field.type.__name__
            self._require(field.name, _fits(getattr(self, field.name), field.type), f"expected {expected}")

    def _require(self, name, holds, rule):
        """Raise ValueError with the class, the field `name` and the start of its value unless `holds`."""
        if not holds:
            raise ValueError(f"{type(self).__name__}.{name}: {rule}, got {getattr(self, name)!r:.60}")

    def to_json(self) -> str:
        """One line of ASCII JSON with the fields in their order; ValueError if a field no longer holds what it may
        or the record has an attribute that is no field.
        """
        self.__post_init__()  # a list or a dict of the record can have changed since it was made
        names = [field.name for field in fields(self)]
        unknown = sorted(vars(self).keys() - set(names))
        if unknown:  # a misspelled assignment: the line would be one that `from_json` refuses
            raise ValueError(f"{type(self).__name__}: unknown fields {unknown}")
        return json.dumps({name: getattr(self, name) for name in names})

    @classmethod
    def from_json(cls, text: str):
        """The record that `to_json` wrote as `text`; ValueError naming the class and the field for anything else."""
        try:
            data = json.loads(text)
        except ValueError as error:
            raise ValueError(f"{cls.__name__}: no JSON ({error}), got {text:.60}") from None
        if type(data) is not dict:
            raise ValueError(f"{cls.__name__}: expected one JSON object, got {text:.60}")
        names = {field.name for field in fields(cls)}
        if data.keys() != names:
            unknown, missing = sorted(data.keys() - names), sorted(names - data.keys())
            raise ValueError(f"{cls.__name__}: unknown fields {unknown}, missing fields {missing}")
        return cls(**data)


@dataclass
class Utterance(Record):
    role: str  # "user" | "agent"
    display: str  # text as written
    reading: str  # kana reading, fixed at script time for numbers, counters, dates, names
    token_ids: list[int] | None  # agent only: IDs saved when the frozen thinker generated the reply
    kind: str  # question | statement | trailing | short | backchannel | stop_phrase | monologue
    voice: str  # voice id (designed voices only)

    def __post_init__(self):
        super().__post_init__()
        self._require("role", self.role in ROLES, f"expected one of {ROLES}")
        self._require("kind", self.kind in KINDS, f"expected one of {KINDS}")
        for_agent = (self.token_ids is None) == (self.role == "user")
        self._require("token_ids", for_agent, "expected a list for the agent and None for the user")


@dataclass
class TokenTiming(Record):  # agent utterances
    onset_s: list[float]  # audio onset per token (tokens that cannot be separated share an onset)
    bunsetsu_starts: list[int]  # token indices, tier 1 candidates
    morph_starts: list[int]  # token indices, tier 2 candidates
    pauses: list[int]  # token indices with a silence of 0.6 s or more before them
    confidence: float

    def __post_init__(self):
        super().__post_init__()
        tokens = len(self.onset_s)
        in_order = self.onset_s == sorted(self.onset_s) and min(self.onset_s, default=0) >= 0
        self._require("onset_s", in_order, "expected seconds from 0 that never go back")
        for name in ("bunsetsu_starts", "morph_starts", "pauses"):
            starts = getattr(self, name)
            rising = starts == sorted(set(starts)) and all(0 < start < tokens for start in starts)
            self._require(name, rising, f"expected rising indices from 1 to below the {tokens} tokens of onset_s")
        both = set(self.bunsetsu_starts) & set(self.morph_starts)
        self._require("morph_starts", not both, f"the tokens {sorted(both)} are tier 1 candidates already")
        self._require("confidence", 0 <= self.confidence <= 1, "expected 0 to 1")


@dataclass
class DialogueMeta(Record):  # meta.json of one shard record
    id: str
    split: str  # train | dev | sealed
    stage: list[str]
    seed: int
    frames: int
    persona: str
    agent_voice: str
    user_voice: str
    noise_dbfs: float
    events: list[dict]  # user_turn, agent_turn, barge_in, user_aizuchi, agent_backchannel, script
    heard_tokens: dict[str, list[int]]  # per cut agent turn: fed count, heard count
    gen: dict[str, str]  # model, TTS, aligner and code revisions
    rights_id: str

    def __post_init__(self):
        super().__post_init__()
        self._require("split", self.split in SPLITS, f"expected one of {SPLITS}")
        names = [event.get("type") for event in self.events]
        self._require("events", all(name in EVENTS for name in names), f"expected a type of {EVENTS} in each")
        turns = {str(index) for index, name in enumerate(names) if name == "agent_turn"}
        counts = self.heard_tokens.values()
        self._require(
            "heard_tokens",
            self.heard_tokens.keys() <= turns and all(len(c) == 2 and 0 <= c[1] <= c[0] for c in counts),
            'expected {"<index of an agent_turn in events>": [fed, heard]} with heard <= fed',
        )
