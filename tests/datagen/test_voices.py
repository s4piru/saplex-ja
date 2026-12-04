"""The registry of the designed voices, their descriptions, the backchannels and the text given to the engine."""

import pytest

from saplex.datagen import voices
from saplex.datagen.readings import SPOKEN, hiragana
from saplex.datagen.voices import Voice

AGENT = Voice("a003", voices.AGENT, 3, voices.REFERENCE["a"], "M1-04/run/reference/a003/reference.wav")
USER = Voice(
    "u017",
    "二十代の女性。やわらかい声で、早口で話す。",
    17,
    voices.REFERENCE["u"],
    "M1-04/run/reference/u017/reference.wav",
)


def test_the_registry_comes_back_as_it_was_written(tmp_path):
    voices.save(tmp_path / "voices.jsonl", [AGENT, USER])
    assert voices.load(tmp_path / "voices.jsonl") == {"a003": AGENT, "u017": USER}
    assert (tmp_path / "voices.jsonl").read_text(encoding="utf-8").count("\n") == 2


# Ono_Anna, Vivian and Ryan are preset speakers of the engine's CustomVoice checkpoints; af1 is a candidate of the
# bake-off, not a voice of the registry.
@pytest.mark.parametrize("name", ["Ono_Anna", "Vivian", "ryan", "af1", "a03", "u0017", "x001", "", "u017 "])
def test_no_preset_voice_can_be_registered(name, tmp_path):
    with pytest.raises(ValueError, match="Voice.id: expected the id of a designed voice"):
        Voice(name, USER.description, 1, USER.text, USER.clip)
    line = USER.to_json().replace('"u017"', f'"{name}"')
    (tmp_path / "voices.jsonl").write_text(AGENT.to_json() + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Voice.id"):
        voices.load(tmp_path / "voices.jsonl")


def test_a_voice_has_a_description_and_a_reference_clip_and_its_own_id(tmp_path):
    with pytest.raises(ValueError, match="Voice.description"):
        Voice("u001", "", 1, USER.text, USER.clip)
    with pytest.raises(ValueError, match="Voice.clip"):
        Voice("u001", USER.description, 1, USER.text, "")
    with pytest.raises(ValueError, match="one id"):
        voices.save(tmp_path / "voices.jsonl", [USER, AGENT, USER])
    assert not (tmp_path / "voices.jsonl").exists()


def test_descriptions_are_all_different_and_the_first_voices_have_every_choice():
    found = voices.descriptions(230)
    assert len(set(found)) == 230 and found == voices.descriptions(280)[:230]
    assert found[:2] == [
        "十代後半の女性。高めの明るい声で、早口で話す。",
        "三十代の男性。やわらかい声で、ゆっくりと話す。",
    ]
    choices = (*voices.AGES, *voices.GENDERS, *voices.TONES, *voices.TEMPOS)
    assert all(any(choice in text for text in found[:20]) for choice in choices)
    with pytest.raises(ValueError, match="281 voices, but only 280 descriptions"):
        voices.descriptions(281)


def test_the_bank_has_twenty_backchannels_for_the_agent_and_fifteen_for_a_user():
    assert {role: len(set(items)) for role, items in voices.BACKCHANNELS.items()} == {"a": 20, "u": 15}
    assert all(SPOKEN.issuperset(item) for items in voices.BACKCHANNELS.values() for item in items)


def test_spoken_writes_the_fixed_readings_in_hiragana():
    assert hiragana("サンボン、ヴー") == "さんぼん、ゔー"
    fixed = [("三本", "サンボン"), ("サプさん", "サプサン"), ("三本", "サンホン"), ("富士山", "フジサン")]
    said = voices.spoken("三本ください。サプさん、三本と富士山です。", fixed)
    assert said == "さんぼんください。サプさん、さんほんとふじさんです。"  # each span once, in its order; kana stays
    assert voices.spoken("こんにちは。", []) == "こんにちは。"
    with pytest.raises(ValueError):
        voices.spoken("富士山です。", [("三本", "サンボン")])
