"""Tests of the inputs of scripts/probe_japanese.py: the persona and the user messages written for M0-12."""

from pathlib import Path

import pytest

from saplex.text.charset import is_allowed_text

ROOT = Path(__file__).resolve().parents[1]


def test_persona_is_the_draft_of_the_design_plan():
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8")
    plan = (ROOT / "docs" / "spec" / "design-plan.md").read_text(encoding="utf-8")
    assert f"```\n<|im_start|>system\n{persona}<|im_end|>\n```" in plan  # Appendix A


@pytest.mark.parametrize(("name", "count"), [("probe_ja_messages.txt", 200), ("probe_ja_questions.txt", 50)])
def test_user_messages_are_distinct_and_have_no_character_to_copy(name, count):
    lines = (ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(set(lines)) == count
    # A user speaks: the text has no letter, digit or symbol that a reply could copy.
    assert all(line and is_allowed_text(line) for line in lines)
