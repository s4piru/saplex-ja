import pytest

from saplex.eval import sets


@pytest.fixture(autouse=True)
def used(tmp_path, monkeypatch):
    """The record of the uses of sealed sets, in a file of the test."""
    monkeypatch.setattr(sets, "USED", str(tmp_path / "used" / "used.jsonl"))
    return tmp_path / "used" / "used.jsonl"
