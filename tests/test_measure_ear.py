"""The measurement of a Mimi ear (`scripts/measure_ear.py`): the ids of its rows and the table."""

import pytest

from saplex.eval import tasks

script = pytest.importorskip("measure_ear")


def answers(*texts):
    return [{"id": f"d3b-{tasks.FACT + k:06d}", "text": text} for k, text in enumerate(texts)]


def test_the_table_has_the_cer_of_each_set_the_facts_and_each_pair_with_its_interval():
    probe = {"facts": [{"answer": ["三時", "3時"]}, {"answer": ["京都"]}]}
    ids = {"cv": ["c-0", "c-1", "c-2", "c-3"]}
    measured = {
        "A": {"ids": ids, "rows": {"cv": [["あいうえお", "あいうえ"]] * 4}, "answers": answers("三時です", "大阪")},
        "B": {"ids": ids, "rows": {"cv": [["あいうえお", "あいうえお"]] * 4}, "answers": answers("3時", "京都です")},
    }
    found = script.compared(measured, [("A", "B")], probe)
    assert found["models"] == {"A": {"cv": 0.2, "facts": [1, 2]}, "B": {"cv": 0.0, "facts": [2, 2]}}
    pair = found["pairs"]["A:B"]
    assert pair["facts"] == 1 and pair["cv"]["diff"] == -0.2
    assert pair["cv"]["low"] == pair["cv"]["high"] == pytest.approx(-0.2)  # every clip differs alike


def test_a_pair_measured_on_other_clips_or_in_another_order_is_refused():
    rows = {"cv": [["あい", "あい"]] * 2}
    measured = {
        "A": {"ids": {"cv": ["c-0", "c-1"]}, "rows": rows, "answers": answers("三時")},
        "B": {"ids": {"cv": ["c-1", "c-0"]}, "rows": rows, "answers": answers("三時")},
    }
    with pytest.raises(ValueError, match="same clips"):
        script.compared(measured, [("A", "B")], {"facts": [{"answer": ["三時"]}]})


def test_the_rows_of_a_measurement_are_named_by_the_clips_of_the_set_in_its_order():
    items = [
        {"clips": [{"file": "clips/jc-001-0.wav", "text": "b"}]},
        {"clips": [{"file": "clips/jc-000-0.wav", "text": "a"}]},
    ]
    assert script.clip_ids({"name": "cer-a", "items": items}, ["b", "a"]) == ["jc-001-0", "jc-000-0"]


def test_codes_kept_of_a_set_as_it_was_before_end_a_measurement():
    index = {"name": "cer-a", "items": [{"clips": [{"file": "clips/jc-001-0.wav", "text": "b"}]}]}
    for kept in (["b", "a"], ["b."], []):  # of a clip that is no item any more, of another text, of no clip
        with pytest.raises(ValueError, match="codes kept of the set cer-a"):
            script.clip_ids(index, kept)
