"""Tests of the browser-path variants of stored sets on made-up clips: same items and lengths, the field `variant`,
a set that passes `sets.check`, and no line in the record of the uses of a sealed set."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from saplex.eval import sets, variants

RATE = sets.RATE


def has_opus():
    if not shutil.which("ffmpeg"):
        return False
    return "libopus" in subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True).stdout


needs_opus = pytest.mark.skipif(not has_opus(), reason="needs ffmpeg with libopus")


def made_up(folder, split="sealed"):
    rng = np.random.default_rng(1)
    head = {"name": "facts-x", "kind": "facts", "group": "open-jtalk", "split": split, "variant": "plain"}
    items, clips = [], {}
    for k, seconds in enumerate((1.0, 1.5)):
        wave = (0.3 * np.sin(2 * np.pi * 200 * np.arange(round(seconds * RATE)) / RATE)).astype(np.float32)
        wave += 0.01 * rng.standard_normal(len(wave)).astype(np.float32)
        file = f"clips/facts-x-{k:03d}-0.wav"
        clip = {"file": file, "text": "七個です。", "role": "fact"}
        check = {"turn": 0, "type": "number", "answer": ["七個"], "distance": "same"}
        items.append({"id": f"facts-x-{k:03d}", "voice": "ojt", "clips": [clip], "checks": [check]})
        clips[file] = wave
    sets.write(folder, head | {"items": items}, clips)


def bare(item):
    return item | {"clips": [{key: value for key, value in clip.items() if key != "pcm"} for clip in item["clips"]]}


@needs_opus
@pytest.mark.parametrize("split", ["dev", "sealed"])
def test_a_variant_has_the_items_and_lengths_of_its_set_and_passes_the_check(tmp_path, monkeypatch, split):
    monkeypatch.setattr(sets, "USED", str(tmp_path / "used.jsonl"))
    made_up(tmp_path / "facts-x", split)
    made = variants.write(tmp_path / "facts-x")
    assert made == {"facts-x-opus16": 2, "facts-x-ns": 2}
    plain = sets.load(tmp_path / "facts-x", gate=4)
    for name in made:
        found = sets.load(tmp_path / name, gate=4)
        assert found["variant"] == name.rpartition("-")[2] and found["name"] == name
        assert [bare(item) for item in found["items"]] == [bare(item) for item in plain["items"]]
        for one, other in zip(found["items"], plain["items"], strict=True):
            assert [len(c["pcm"]) for c in one["clips"]] == [len(c["pcm"]) for c in other["clips"]]
        sets.check(json.loads((tmp_path / name / "index.json").read_text(encoding="utf-8")))
    # `write` read the sealed set without a line of use: the three loads above left the only three.
    used = tmp_path / "used.jsonl"
    assert len(used.read_text().splitlines() if used.exists() else []) == (3 if split == "sealed" else 0)


def test_the_noise_variant_adds_a_room_tone_that_is_the_same_on_every_run():
    wave = np.zeros(RATE, np.float32)
    once, again = variants.ns(wave, "a/clip.wav"), variants.ns(wave, "a/clip.wav")
    assert np.array_equal(once, again) and len(once) == len(wave)
    assert not np.array_equal(once, variants.ns(wave, "a/other.wav"))
