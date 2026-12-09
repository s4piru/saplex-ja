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


def spoken(folder, lengths):
    """A part of read speech (`saplex.cloud.read_windows`) with a clip in each window of `lengths` frames."""
    folder.mkdir(parents=True)
    np.savez(folder / "train.npz", ends=np.cumsum(lengths))
    clips = [[f"{folder.name}-{k}"] for k in range(len(lengths))]
    (folder / "meta.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")


def test_the_windows_of_a_run_are_drawn_over_the_training_parts_up_to_the_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path))
    part(tmp_path / "windows" / "podcast-00000", [100, 200, 300])
    part(tmp_path / "windows" / "youtube-00000", [400, 50])
    names = ["podcast-00000", "youtube-00000"]
    found = ear.windows([(1.0, ear.conversation(names))], 1.0, 0)
    one, two = str(tmp_path / "windows" / "podcast-00000" / "audio.flac"), str(tmp_path / "windows" / "youtube-00000")
    assert sorted(found) == [
        (one, 0, 128000),
        (one, 128000, 384000),
        (one, 384000, 768000),
        (two + "/audio.flac", 0, 512000),
        (two + "/audio.flac", 512000, 576000),
    ]
    every = ear.conversation(names)
    assert ear.drawn(every, 1.0, 0) == found and ear.drawn(every, 1.0, 1) != found  # an order of the seed
    few = ear.windows([(1.0, every)], 40 / 3600, 0)  # 40 s: windows until they are reached
    seconds = [(last - first) / 16000 for _, first, last in few]
    assert few == found[: len(few)] and sum(seconds) >= 40 > sum(seconds[:-1])


def test_a_held_out_part_or_show_ends_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path))
    part(tmp_path / "windows" / "podcast-00018", [100])  # a part of the split dev in configs/eval/heldout.json
    sealed = next(name for name in map(str, range(1000)) if jchat.held(name) == "sealed")
    part(tmp_path / "windows" / "podcast-00001", [100], shows=["show", sealed])
    part(tmp_path / "heldout" / "dev" / "youtube-00009", [100])
    with pytest.raises(ValueError, match="held-out parts in training data: podcast-00018"):
        ear.conversation(["podcast-00018"])
    with pytest.raises(ValueError, match="the part podcast-00001 has 1 held-out shows"):
        ear.conversation(["podcast-00001"])
    with pytest.raises(ValueError, match="held-out J-CHAT parts named for training: youtube-00009"):
        ear.conversation(["youtube-00009"])


def test_the_sources_of_a_run_have_their_shares_of_the_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path))
    part(tmp_path / "windows" / "podcast-00000", [50] * 400)  # 1,600 s
    read = tmp_path / "read" / "reazonspeech"
    spoken(read / "archive-001", [25] * 300)  # 600 s
    spoken(read / "archive-002", [25] * 300)
    (read / "held.json").write_text("[]", encoding="utf-8")

    def hours(found, folder):
        return sum(last - first for file, first, last in found if folder in file) / 16000 / 3600

    sources = [(0.25, ear.conversation(["podcast-00000"])), (0.75, ear.read(read))]
    found = ear.windows(sources, 10.0, 0)  # the read speech has the fewest hours for its share: all of it
    assert hours(found, "archive-") == 1200 / 3600 and 400 / 3600 <= hours(found, "podcast-") < 404 / 3600  # 4 s
    found = ear.windows(sources, 0.2, 0)  # fewer hours asked than the sources have: up to a window more
    assert 0.15 <= hours(found, "archive-") <= 0.15 + 2 / 3600 and 0.05 <= hours(found, "podcast-") <= 0.05 + 4 / 3600
    assert len({file for file, _, _ in ear.read(read)}) == 2


def test_a_held_out_clip_of_read_speech_ends_the_run(tmp_path):
    root = tmp_path / "reazonspeech"
    spoken(root / "archive-001", [25, 25])
    with pytest.raises(FileNotFoundError):  # no list of the held clips: the check could not be complete
        ear.read(root)
    (root / "held.json").write_text(json.dumps(["archive-001-1"]), encoding="utf-8")
    with pytest.raises(ValueError, match="1 held-out clips in training windows"):
        ear.read(root)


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


TEXT = "あいうえおかきくけこ"


def measured(tmp_path):
    """A set index of 30 clips, and a measure run that heard it through three ears, as `native.heard` keeps them."""
    index = {"items": [{"id": f"c{k}", "clips": [{"file": f"clips/c{k}-0.wav", "text": TEXT}]} for k in range(30)]}
    wrong = {"offline": lambda k: 0, "before": lambda k: 5, "after": lambda k: k % 3}
    for name, count in wrong.items():
        rows = [
            {"id": f"c{k}", "errors": count(k), "reference_chars": 10, "heard": TEXT[count(k) :]} for k in range(30)
        ]
        (tmp_path / name).mkdir()
        (tmp_path / name / "cer-a.json").write_text(json.dumps({"cer": 0.0, "rows": rows}), encoding="utf-8")
    return index, rows


def test_the_gap_of_an_ear_is_paired_with_the_clips_of_another_ear_or_of_an_arm(tmp_path):
    index, rows = measured(tmp_path)
    offline = json.loads((tmp_path / "offline" / "cer-a.json").read_text(encoding="utf-8"))["rows"]
    found = ear.gap(index, rows, offline)
    assert found["first"] == 0 and found["second"] == found["diff"] == pytest.approx(0.1)
    assert 0.05 < found["low"] < 0.1 < found["high"] < 0.15
    arm = {"ids": {"cer-a": [f"c{k}-0" for k in range(30)]}, "rows": {"cer-a": [[TEXT, TEXT[5:]]] * 30}}
    found = ear.gap(index, rows, arm["rows"]["cer-a"], arm["ids"]["cer-a"])  # as `measure_ear.py` writes an arm
    assert found["first"] == 0.5 and found["second"] == pytest.approx(0.1)
    assert -0.45 < found["low"] < -0.4 < found["high"] < -0.35  # the ear less the arm
    with pytest.raises(ValueError, match="rows are not those of the items"):
        ear.gap(index, rows[::-1], offline)
    with pytest.raises(ValueError, match="rows are not those of the items"):
        ear.gap(index, rows, offline[1:])
    with pytest.raises(ValueError, match="rows are not those of the items"):
        ear.gap(index, rows[:-1], arm["rows"]["cer-a"], arm["ids"]["cer-a"])
    with pytest.raises(ValueError, match="arm is not measured on the clips"):
        ear.gap(index, rows, arm["rows"]["cer-a"], arm["ids"]["cer-a"][::-1])
    table = ear.table(tmp_path, {"cer-a": index, "cer-b": index}, arm)  # no ear heard cer-b
    assert list(table) == ["cer-a: after less offline", "cer-a: after less the arm"] + [
        "cer-a: before less offline",
        "cer-a: before less the arm",
    ]
    assert table["cer-a: after less the arm"] == found and table["cer-a: before less the arm"]["diff"] == 0
    assert list(ear.table(tmp_path, {"cer-a": index})) == ["cer-a: after less offline", "cer-a: before less offline"]


def test_the_gap_takes_the_texts_and_the_dialogues_of_the_index_and_leaves_out_what_it_no_longer_scores(tmp_path):
    index, rows = measured(tmp_path)
    offline = json.loads((tmp_path / "offline" / "cer-a.json").read_text(encoding="utf-8"))["rows"]
    arm = {"ids": {"cer-a": [f"c{k}-0" for k in range(30)]}, "rows": {"cer-a": [["another text", TEXT]] * 30}}
    alone = ear.gap(index, rows, offline)
    assert ear.gap(index, rows, arm["rows"]["cer-a"], arm["ids"]["cer-a"]) == alone  # the arm's own text is not read
    # Dialogues of three windows, which err alike in every dialogue: the draws of whole dialogues all agree.
    talks = {"items": [item | {"dialogue": f"p/{k // 3}"} for k, item in enumerate(index["items"])]}
    found = ear.gap(talks, rows, offline)
    assert found["diff"] == alone["diff"] and found["low"] == found["high"] == pytest.approx(0.1)
    # The set was written again: other texts, and two windows without a text that are no items any more.
    again = {"unscored": ["c1", "c2"], "items": [item | {"clips": [{"text": TEXT[1:]}]} for item in index["items"]]}
    again["items"] = again["items"][:1] + again["items"][3:]
    found = ear.gap(again, rows, offline)
    # 28 references of 9 characters; `offline` wrote one more in each, `after` in 10 clips, and one less in 9
    assert found["first"] == pytest.approx(1 / 9) and found["second"] == pytest.approx(19 / (28 * 9))
    assert ear.gap(again, rows, arm["rows"]["cer-a"], arm["ids"]["cer-a"])["first"] == found["first"]
    with pytest.raises(ValueError, match="rows are not those of the items"):
        ear.gap(again | {"unscored": ["c1"]}, rows, offline)  # c2 is heard and is neither an item nor left out
    (tmp_path / "arm.json").write_text(json.dumps(arm), encoding="utf-8")
    assert ear.shift(tmp_path, {"cer-a": again}, "after", "offline") == {"cer-a": found}
    assert ear.shift(tmp_path, {"cer-a": again}, "after", "arm.json") == {"cer-a": found}


def test_the_gap_is_also_given_with_the_errors_of_a_clip_capped_at_the_length_of_its_reference(tmp_path):
    index, rows = measured(tmp_path)
    offline = json.loads((tmp_path / "offline" / "cer-a.json").read_text(encoding="utf-8"))["rows"]
    found = ear.gap(index, rows, offline)
    assert found.pop("capped") == found  # no clip has more errors than its reference has characters
    on = [rows[0] | {"heard": TEXT + "ん" * 40}] + rows[1:]  # c0 was heard right: now 40 characters follow it
    found = ear.gap(index, on, offline)
    assert found["second"] == pytest.approx(70 / 300) and found["capped"]["second"] == pytest.approx(40 / 300)
    assert found["capped"]["first"] == 0 and found["capped"]["high"] < found["high"]
    assert ear.shift(tmp_path, {"cer-a": index}, "after", "offline")["cer-a"]["capped"]["diff"] == pytest.approx(0.1)
