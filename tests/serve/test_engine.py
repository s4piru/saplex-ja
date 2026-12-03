"""Tests of the engine interface (docs/spec/07-serving.md). Deterministic, CPU only."""

from pathlib import Path

from saplex.serve.engines import base

SPEC_07 = Path(__file__).resolve().parents[2] / "docs" / "spec" / "07-serving.md"


def test_base_declares_the_interface_exactly_as_spec_07_writes_it():
    block = SPEC_07.read_text(encoding="utf-8").split("## Engine interface\n\n```python\n")[1].split("```")[0]
    after_the_imports = Path(base.__file__).read_text(encoding="utf-8").partition("\n\n\n")[2]
    assert after_the_imports == block
