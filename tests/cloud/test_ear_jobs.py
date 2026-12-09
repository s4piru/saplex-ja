"""Tests of `saplex.cloud.ear` that need no torch: the windows a run trains on, the watched ones, two ears compared."""

import json

import numpy as np
import pytest

from saplex.cloud import ear, jchat


def part(folder, lengths, shows=("show",)):
    """A stored part of J-CHAT with windows of `lengths` frames."""
    folder.mkdir(parents=True)
    np.savez(folder / "train.npz", codes=np.zeros((sum(lengths), 8), np.int16), ends=np.cumsum(lengths))
    (folder / "meta.json").write_text(json.dumps({"shows": list(shows)}), encoding="utf-8")


def test_the_windows_of_a_run_are_drawn_over_the_training_parts_up_to_the_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path))
    part(tmp_path / "windows" / "podcast-00000", [100, 200, 300])
    part(tmp_path / "windows" / "youtube-00000", [400, 50])
    names = ["podcast-00000", "youtube-00000"]
    found = ear.windows(names, 1.0, 0)
    one, two = str(tmp_path / "windows" / "podcast-00000" / "audio.flac"), str(tmp_path / "windows" / "youtube-00000")
    assert sorted(found) == [
        (one, 0, 128000),
        (one, 128000, 384000),
        (one, 384000, 768000),
        (two + "/audio.flac", 0, 512000),
        (two + "/audio.flac", 512000, 576000),
    ]
    assert ear.windows(names, 1.0, 0) == found and ear.windows(names, 1.0, 1) != found  # an order of the seed
    few = ear.windows(names, 40 / 3600, 0)  # 40 s: windows until they are reached
    seconds = [(last - first) / 16000 for _, first, last in few]
    assert few == found[: len(few)] and sum(seconds) >= 40 > sum(seconds[:-1])


def test_a_held_out_part_or_show_ends_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path))
    part(tmp_path / "windows" / "podcast-00018", [100])  # a part of the split dev in configs/eval/heldout.json
    sealed = next(name for name in map(str, range(1000)) if jchat.held(name) == "sealed")
    part(tmp_path / "windows" / "podcast-00001", [100], shows=["show", sealed])
    part(tmp_path / "heldout" / "dev" / "youtube-00009", [100])
    with pytest.raises(ValueError, match="held-out parts in training data: podcast-00018"):
        ear.windows(["podcast-00018"], 1.0, 0)
    with pytest.raises(ValueError, match="the part podcast-00001 has 1 held-out shows"):
        ear.windows(["podcast-00001"], 1.0, 0)
    with pytest.raises(ValueError, match="held-out J-CHAT parts named for training: youtube-00009"):
        ear.windows(["youtube-00009"], 1.0, 0)


def test_the_watched_windows_are_spread_over_the_held_out_parts_of_dev(tmp_path):
    part(tmp_path / "heldout" / "dev" / "podcast-00018", [10] * 40)
    part(tmp_path / "heldout" / "dev" / "youtube-00341", [20] * 53)
    part(tmp_path / "heldout" / "sealed" / "podcast-00736", [10] * 40)
    part(tmp_path / "windows" / "podcast-00000", [10] * 40)
    found = ear.watched(tmp_path)
    assert len(found) == ear.WATCHED and len(set(found)) == ear.WATCHED
    assert {file.split("/")[-3:-1] == ["dev", name] for file, _, _ in found for name in [file.split("/")[-2]]} == {True}
    assert found[0] == (str(tmp_path / "heldout/dev/podcast-00018/audio.flac"), 0, 12800)
    assert found[-1] == (str(tmp_path / "heldout/dev/youtube-00341/audio.flac"), 52 * 25600, 53 * 25600)


def test_the_gap_of_two_ears_is_over_the_clips_that_both_heard():
    first = [{"id": f"c{k}", "errors": 5, "reference_chars": 10} for k in range(40)]
    second = [{"id": f"c{k}", "errors": k % 3, "reference_chars": 10} for k in range(30)]
    found = ear.gap(first, second)
    assert found["clips"] == 30 and found["first"] == 0.5 and found["second"] == pytest.approx(0.1)
    low, high = found["interval"]
    assert -0.45 < low < -0.4 < high < -0.35  # the second less the first
    assert ear.gap(first, first)["interval"] == (0.0, 0.0)
