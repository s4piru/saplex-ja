"""The leak check: the held-out voices of `configs/eval/heldout.json` and the builds that they stop."""

import json
from pathlib import Path

import pytest

from saplex.datagen import heldout, voices

REGISTRY = voices.load(Path(__file__).resolve().parents[2] / "configs" / "voices.jsonl")


def test_the_rules_name_the_dev_and_sealed_voices_of_the_registry_and_never_open_jtalk():
    rules = heldout.load()
    users = [name for name in REGISTRY if name[0] == "u"]
    for split, count in (("dev", 10), ("sealed", 33)):
        assert rules["qwen3_tts"][split] == [name for name in users if voices.split(name) == split]
        assert len(rules["qwen3_tts"][split]) == count
    assert rules["open_jtalk"] == "never"
    assert {"common_voice", "reazonspeech", "jchat"} < set(rules)  # the rules for recordings have their place


def test_check_raises_for_a_held_out_voice_and_passes_the_training_voices(tmp_path):
    heldout.check(name for name in REGISTRY if voices.split(name) == "train")
    with pytest.raises(ValueError, match="held-out voices in training data: u183, u228"):
        heldout.check(["u000", "u228", "u183", "u183"])
    with pytest.raises(ValueError, match="held-out voices in training data: ojt"):
        heldout.check(["ojt"])
    rules = {"qwen3_tts": {"dev": ["u001"], "sealed": []}, "open_jtalk": "never"}
    (tmp_path / "heldout.json").write_text(json.dumps(rules), encoding="utf-8")
    heldout.check(["u183"], tmp_path / "heldout.json")
    with pytest.raises(ValueError, match="u001"):
        heldout.check(["u001"], tmp_path / "heldout.json")
    with pytest.raises(FileNotFoundError):  # a build that cannot read the rules fails
        heldout.check(["u000"], tmp_path / "none.json")


def test_check_refuses_exactly_the_held_voices(tmp_path):
    rules = {"qwen3_tts": {"dev": ["u001"], "sealed": ["u002"]}, "open_jtalk": "never", "basis": ["bs-07"]}
    (tmp_path / "heldout.json").write_text(json.dumps(rules), encoding="utf-8")
    held = heldout.voices(tmp_path / "heldout.json")
    assert held == {"u001", "u002", "ojt", "bs-07"}
    for name in held:
        with pytest.raises(ValueError, match=name):
            heldout.check([name], tmp_path / "heldout.json")
    heldout.check(["u003", "bs-08"], tmp_path / "heldout.json")
    (tmp_path / "trained.json").write_text(json.dumps(rules | {"open_jtalk": "train"}), encoding="utf-8")
    assert heldout.voices(tmp_path / "trained.json") == {"u001", "u002", "bs-07"}  # the rules are read once a file
    assert {"u183", "u228", "ojt"} < heldout.voices()  # D5's sealed voices among them


def test_the_held_out_persons_of_basis_are_refused_by_label(tmp_path):
    assert "basis" in heldout.load()
    rules = {"qwen3_tts": {"dev": [], "sealed": []}, "open_jtalk": "never", "basis": ["bs-07"]}
    (tmp_path / "heldout.json").write_text(json.dumps(rules), encoding="utf-8")
    heldout.check(["bs-08"], tmp_path / "heldout.json")
    with pytest.raises(ValueError, match="bs-07"):
        heldout.check(["bs-07"], tmp_path / "heldout.json")


def test_a_held_out_part_of_jchat_is_refused_by_name():
    heldout.check_parts("jchat", ["podcast-00001", "youtube-00002"])
    with pytest.raises(ValueError, match="held-out parts in training data: podcast-00018, youtube-00024"):
        heldout.check_parts("jchat", ["podcast-00018", "youtube-00024", "podcast-00001"])
    for name in ("podcast-04175", "youtube-00664"):  # cut by the build of 1,000 h
        with pytest.raises(ValueError, match=name):
            heldout.check_parts("jchat", [name])
