"""The manifest of a dataset, its split check and the rights register (docs/spec/03-data-pipeline.md, "Manifest
and rights register").
"""

from collections.abc import Iterable
from dataclasses import dataclass

from saplex.datagen.schema import SPLITS, Record


@dataclass
class Rights(Record):  # one row of the rights register: one asset
    id: str  # what `DialogueMeta.rights_id` names
    source: str  # where the asset comes from: a corpus and its release, or the models that generated it
    license: str
    terms: str  # what the distributor asks beyond the license; empty if nothing
    training: bool  # may it be used to train a model
    hosted_inference: bool  # may a model trained on it answer on a server
    public_playback: bool  # may its audio be played to the public
    weight_release: bool  # may the weights of a model trained on it be published
    talker: bool  # may the voice model (the talker) be trained on its agent channel: no for a real person's voice


@dataclass
class Entry(Record):  # one row of the manifest: one record of a shard
    id: str  # `DialogueMeta.id`
    split: str  # train | dev | sealed
    speaker: str  # the user side: the id of a designed voice or the speaker of a recording
    family: str  # script family: the scripts that share written text
    parent: str | None  # the id of the dialogue that this record is a variant of; None if it is no variant

    def __post_init__(self):
        super().__post_init__()
        self._require("split", self.split in SPLITS, f"expected one of {SPLITS}")


def check_splits(manifest: Iterable[Entry]) -> list[str]:
    """One line for every speaker, script family or parent whose records lie in more than one split, and for every
    parent that is a variant itself (its own parent would not be compared); empty means no leak.

    A line of a leak names the splits and the first record of the group in each.
    """
    manifest = list(manifest)  # walked three times, and an iterator gives its entries once
    variants = {entry.id for entry in manifest if entry.parent is not None}
    problems = [f"parent {e.parent}: is a variant itself, named by {e.id}" for e in manifest if e.parent in variants]
    found = {}  # (key, group) -> {split: the first record of the group in it}
    for entry in manifest:
        parent = entry.id if entry.parent is None else entry.parent
        for group in (("speaker", entry.speaker), ("family", entry.family), ("parent", parent)):
            found.setdefault(group, {}).setdefault(entry.split, entry.id)
    return problems + [
        f"{key} {name}: in " + ", ".join(f"{split} ({first})" for split, first in sorted(records.items()))
        for (key, name), records in found.items()
        if len(records) > 1
    ]
