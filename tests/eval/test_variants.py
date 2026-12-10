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
    once, again = variants.ns(wave, "a/clip.wav", None), variants.ns(wave, "a/clip.wav", None)
    assert np.array_equal(once, again) and len(once) == len(wave)
    assert not np.array_equal(once, variants.ns(wave, "a/other.wav", None))


def e1_set(folder, pause_level, split="dev"):
    """Two items of `e1`: speech from 0.2 to 3.0 s with a pause from 1.2 to 2.0 s that holds noise at `pause_level`
    (0 for none) and a tone of 0.3 around it; the second has a pause that sounds."""
    rng, items, clips = np.random.default_rng(2), [], {}
    for k, level in enumerate((pause_level, 0.2)):
        wave = 0.3 * np.sin(2 * np.pi * 200 * np.arange(round(3.2 * RATE)) / RATE).astype(np.float32)
        wave[: round(0.2 * RATE)] = 0
        wave[round(1.2 * RATE) : round(2.0 * RATE)] = level * rng.standard_normal(round(0.8 * RATE))
        file = f"clips/e1j-{k:03d}-0.wav"
        clip = {"file": file, "text": "x", "role": "statement", "speech": [0.2, 3.0], "pause": [1.2, 2.0]}
        items.append({"id": f"e1j-{k:03d}", "voice": f"e1j-{k:03d}", "clips": [clip], "checks": []})
        clips[file] = wave
    head = {"name": "e1-x", "kind": "e1", "group": "jchat", "split": split, "variant": "plain"}
    sets.write(folder, head | {"items": items}, clips)


def test_the_silence_variant_zeroes_a_quiet_pause_between_its_margins_and_leaves_a_sounding_one_plain(tmp_path):
    e1_set(tmp_path / "e1-x", 0.0001)
    made = variants.write(tmp_path / "e1-x", ("silence",))
    assert made == {"e1-x-silence": 2, "e1-x-silence/silenced": 1}
    plain, found = sets.load(tmp_path / "e1-x"), sets.load(tmp_path / "e1-x-silence")
    assert found["variant"] == "silence" and [item["silenced"] for item in found["items"]] == [True, False]
    first, second = (item["clips"][0]["pcm"] for item in found["items"])
    before = [item["clips"][0]["pcm"] for item in plain["items"]]
    inside = slice(round(1.4 * RATE), round(1.8 * RATE))  # the pause less the margin of 0.1 s inside either edge
    assert not first[inside].any() and before[0][inside].any()
    assert np.array_equal(
        first[: round(1.1 * RATE)][round(0.5 * RATE) :], before[0][: round(1.1 * RATE)][round(0.5 * RATE) :]
    )
    assert np.array_equal(second, before[1]) and len(first) == len(before[0])  # a sounding pause: a plain copy
    sets.check(json.loads((tmp_path / "e1-x-silence" / "index.json").read_text(encoding="utf-8")))


def test_the_silence_variant_of_a_conversation_keeps_every_item_and_the_other_variants_do_not_mark(tmp_path):
    made_up(tmp_path / "facts-x", "dev")
    kinds = variants.write(tmp_path / "facts-x", ("silence", "ns"))
    assert kinds == {"facts-x-silence": 2, "facts-x-silence/silenced": 2, "facts-x-ns": 2}
    plain, found = sets.load(tmp_path / "facts-x"), sets.load(tmp_path / "facts-x-silence")
    assert [len(item["clips"][0]["pcm"]) for item in found["items"]] == [
        len(i["clips"][0]["pcm"]) for i in plain["items"]
    ]
    assert "silenced" not in sets.load(tmp_path / "facts-x-ns")["items"][0]
    assert variants.DEFAULT == ("opus16", "ns")


def test_the_silence_variant_is_made_of_sets_of_dev_alone(tmp_path):
    e1_set(tmp_path / "e1-x", 0.0001, "sealed")
    with pytest.raises(ValueError, match="dev"):
        variants.write(tmp_path / "e1-x", ("silence",))


def test_split_counts_the_rows_of_the_silenced_items_apart_from_the_plain_copies():
    index = {"items": [{"id": "a", "silenced": True}, {"id": "b", "silenced": False}]}
    rows = [
        {"id": "a", "taken": True},
        {"id": "b", "taken": True},
        {"id": "b", "taken": False},
        {"id": "a", "answered": True},
    ]
    assert variants.split(rows, index) == {
        "silenced": {"rows": 2, "taken": 1, "answered": 1},
        "plain": {"rows": 2, "taken": 1, "answered": 0},
    }
