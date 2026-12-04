"""Tests of the inputs of scripts/probe_japanese.py: the persona, the user messages written for M0-12 and the
manifest of the clips."""

import json
import re
from pathlib import Path

import pytest

from saplex.text.charset import char_class, disallowed_chars, is_allowed_text

ROOT = Path(__file__).resolve().parents[1]


def test_persona_is_the_draft_of_the_design_plan():
    persona = (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8")
    plan = (ROOT / "docs" / "spec" / "design-plan.md").read_text(encoding="utf-8")
    assert f"```\n<|im_start|>system\n{persona}<|im_end|>\n```" in plan  # Appendix A
    # It writes no letter or digit that its own rule forbids (docs/decisions/0016-persona-writes-ai-in-katakana.md).
    assert not {char_class(c) for c in disallowed_chars(persona)} & {"latin", "digit"}


@pytest.mark.parametrize(("name", "count"), [("probe_ja_messages.txt", 200), ("probe_ja_questions.txt", 50)])
def test_user_messages_are_distinct_and_have_no_character_to_copy(name, count):
    lines = (ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(set(lines)) == count
    # A user speaks: the text has no letter, digit or symbol that a reply could copy.
    assert all(line and is_allowed_text(line) for line in lines)


def test_the_excluded_clips_are_the_seven_of_decision_0017():
    manifest = json.loads((ROOT / "docs" / "reports" / "M0-12-clips.json").read_text(encoding="utf-8"))
    record = (ROOT / "docs" / "decisions" / "0017-clips-too-short-for-their-sentence.md").read_text(encoding="utf-8")
    excluded = manifest["excluded"]
    named = re.findall(r"\d{8}", record.split("seven clips:")[1].split("\n\n")[0])
    assert len(manifest["clips"]) == 200 and len(set(named)) == 7  # 193 in the reference set
    assert excluded["clips"] == [f"common_voice_ja_{number}.mp3" for number in named]
    assert set(excluded["clips"]) <= set(manifest["clips"])
    assert "more than 10 morae" in excluded["rule"] and "more than 10 morae" in record
