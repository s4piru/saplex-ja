"""The guards of stage 1b (docs/spec/04-thinker-training.md, "Guards of stage 1b"): the stopping rule, what the
replies to the dev questions show, and what of a pack is worse than at step 0."""

import pytest

from saplex.train import guards

BOX = {"type": "number", "surface": "17箱", "forms": ["十七箱", "17箱"]}
CUP = {"type": "number", "surface": "4杯", "forms": ["四杯", "4杯"]}
OTA = {"type": "name", "surface": "太田", "forms": ["太田", "おおた", "オオタ"]}


def test_the_run_stops_after_two_checkpoints_without_a_gain_and_keeps_the_first_best():
    assert guards.PATIENCE == 2
    assert not guards.stalled([90]) and not guards.stalled([90, 88]) and guards.stalled([90, 88, 89])
    assert not guards.stalled([90, 88, 91]) and not guards.stalled([90, 95, 95])  # an equal count is no gain
    assert guards.stalled([90, 95, 95, 95]) and guards.best([90, 95, 95, 95]) == 1
    assert not guards.stalled([90, 95, 94, 96, 96]) and guards.best([90, 95, 94, 96, 96]) == 3
    found = {"facts": {"designed": {"right": 70, "rows": []}, "recorded": {"right": 21, "rows": []}}}
    assert guards.score(found) == 91  # over the sets of both kinds of voices


def test_the_replies_show_the_details_the_swap_test_and_the_pairs_with_both_right():
    pair = {"id": "p000004", "role": "a", "changed": 0}
    rows = [
        {"text": "十七箱を送ります。", "details": [BOX], "pair": pair, "frame": "send"},
        {"text": "四杯を送ります。", "details": [CUP], "pair": pair | {"role": "b"}, "frame": "send"},
        {"text": "太田さんに十七箱です。", "details": [BOX, OTA], "pair": None, "frame": "to"},
        # Its partner is not in dev; a recorded turn has no frame.
        {"text": "太田さんです。", "details": [OTA], "pair": pair | {"id": "p000009"}, "frame": None},
    ]
    seen = [
        {"details": [CUP], "frame": "send"},  # of the frame of the first, with other details; the second says them
        {"details": [OTA], "frame": "to"},  # the third says them itself: its right reply would repeat them
        {"details": [], "frame": "to"},  # nothing to repeat
        {"details": [CUP], "frame": None},  # a recorded turn shares no frame
        {"details": [CUP], "frame": "ask"},  # no dev question of this frame
    ]
    replies = ["17箱ですね。", "四杯ですね。", "太田さんに十七箱ですね。", "はい。"]
    found = guards.answered(replies, rows, seen)
    assert found["right"] == [True, True, True, False] and found["pairs"] == [True]
    # The swap test, for the one question with a training question of its frame and other details: what it heard.
    assert found["swap"] == [False]
    # A model that gives the answer it learned for the frame, whatever the audio says.
    learned = guards.answered(["四杯ですね。"] * 4, rows, seen)
    assert learned["swap"] == [True] and learned["right"] == [False, True, False, False]
    assert guards.answered(replies, rows, [])["swap"] == []  # no training question of a frame: nothing to test
    wrong = guards.answered(["17箱ですね。", "17箱ですね。", "", ""], rows, seen)
    assert wrong["right"] == [True, False, False, False] and wrong["pairs"] == [False]  # one member is not a pair
    with pytest.raises(ValueError):
        guards.answered(replies[:3], rows, seen)


def measure(swap, dev, train, low):
    hear = {"cer-common-voice-dev": {"clip": {"cer": 0.2, "shift": {"low": low}}}}
    return {"dev": {"swap": swap, "right": swap, "pairs": [True, False]}, "loss": {"dev": dev, "train": train}} | {
        "hear": hear,
        "facts": {"designed": {"right": 3, "rows": [{}] * 5}},
    }


def test_a_pack_is_worse_than_step_0_by_the_interval_of_its_hearing_its_swap_test_or_its_gap():
    first = measure([False] * 40, [1.0 + 0.01 * k for k in range(40)], [1.0 + 0.01 * k for k in range(40)], -0.01)
    same = measure([False] * 40, [0.5 + 0.01 * k for k in range(40)], [0.5 + 0.01 * k for k in range(40)], -0.01)
    assert guards.worse(first, same, "cer-common-voice-dev") == []  # both losses fell alike: no gap
    assert guards.gap(first, same)["diff"] == pytest.approx(0) and guards.gap(first, same)["low"] <= 0
    apart = measure([False] * 40, first["loss"]["dev"], [0.2] * 40, 0.01)  # the seen questions alone got better
    found = guards.gap(first, apart)
    assert found["diff"] == pytest.approx(1.195 - 0.2) and 0 < found["low"] < found["diff"] < found["high"]
    assert guards.worse(first, apart, "cer-common-voice-dev") == ["hear", "gap"]
    swapped = measure([True] * 20 + [False] * 20, first["loss"]["dev"], first["loss"]["train"], -0.01)
    assert guards.worse(first, swapped, "cer-common-voice-dev") == ["swap"]
    assert (
        guards.worse(first, measure([True] + [False] * 39, [1.0] * 40, [1.0] * 40, 0.0), "cer-common-voice-dev") == []
    )
    bare = measure([], first["loss"]["dev"], first["loss"]["train"], -0.01)  # no question has a swap test
    assert guards.worse(bare, bare, "cer-common-voice-dev") == [] and guards.numbers(bare)["swap"] is None


def test_the_numbers_of_a_measure_have_no_rows():
    found = guards.numbers(measure([True, False, False, False], [1.0, 2.0], [0.5, 0.5], 0.01))
    assert found["facts"] == {"designed": [3, 5]} and found["swap"] == found["right"] == 0.25
    assert found["pairs"] == [1, 2] and found["loss"] == {"dev": 1.5, "train": 0.5}
    assert found["hear"]["cer-common-voice-dev"]["clip"]["cer"] == 0.2
