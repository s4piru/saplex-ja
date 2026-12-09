"""The rights register (`configs/rights.jsonl`, docs/spec/03-data-pipeline.md, "Manifest and rights register"): what
a build or a trainer may do with the records of each source."""

from pathlib import Path

from saplex.datagen.manifest import Rights

REGISTER = Path(__file__).resolve().parents[3] / "configs" / "rights.jsonl"


def no_talker(path=REGISTER) -> list[str]:
    """The ids of the rows of `path` whose agent channel the talker may not be trained on."""
    rows = [Rights.from_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row.id for row in rows if not row.talker]


def check_talker(records, forbidden):
    """Raise ValueError if one of `records` (rows of a shard) has a `rights_id` of `forbidden`: the data of the
    talker never holds the voice of a real person."""
    if bad := sorted({one["meta"].rights_id for one in records} & set(forbidden)):
        raise ValueError(f"records of {', '.join(bad)} must not train the talker (rights register)")
