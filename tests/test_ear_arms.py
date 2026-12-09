"""The comparison of the four ears (`scripts/ear_arms.py`): the settings of the arms, the hash of the first
examples, the table."""

import pytest

from saplex.eval import tasks

script = pytest.importorskip("ear_arms")


def test_the_arms_differ_in_the_distillation_and_the_layers_alone():
    made = {arm: script.settings(arm, 600, 375, "jchat=0.75", 150) for arm in script.ARMS}
    assert made["A"] == script.T.chosen("1a", 600, longest=375, shares="jchat=0.75", every=150)  # the trainer as it is
    assert made["A"]["steps"] == 600 and "distill" not in made["A"] and "layers" not in made["A"]
    assert made["B"] == made["A"] | {"distill": script.DISTILL}
    rates = made["A"]["rates"] | {"layers": script.T.LAYERS}
    assert made["C"] == made["A"] | {"layers": script.LAYERS, "rates": rates}
    assert made["D"] == made["C"] | {"distill": script.DISTILL}


def test_the_table_has_the_cer_of_each_set_the_facts_and_each_pair_with_its_interval():
    probe = {"facts": [{"answer": ["三時", "3時"]}, {"answer": ["京都"]}]}

    def answers(*texts):
        return [{"id": f"d3b-{tasks.FACT + k:06d}", "text": text} for k, text in enumerate(texts)]

    measured = {
        "A": {"rows": {"cv": [["あいうえお", "あいうえ"]] * 4}, "answers": answers("三時です", "大阪")},
        "B": {"rows": {"cv": [["あいうえお", "あいうえお"]] * 4}, "answers": answers("3時", "京都です")},
    }
    found = script.compared(measured, [("A", "B")], probe)
    assert found["models"] == {"A": {"cv": 0.2, "facts": [1, 2]}, "B": {"cv": 0.0, "facts": [2, 2]}}
    pair = found["pairs"]["A:B"]
    assert pair["facts"] == 1 and pair["cv"]["diff"] == -0.2
    assert pair["cv"]["low"] == pair["cv"]["high"] == pytest.approx(-0.2)  # every clip differs alike


def test_the_rows_of_a_measurement_are_named_by_the_clips_of_the_set_in_its_order():
    items = [{"clips": [{"file": "clips/jc-001-0.wav"}]}, {"clips": [{"file": "clips/jc-000-0.wav"}]}]
    assert script.clip_ids({"items": items}) == ["jc-001-0", "jc-000-0"]


@pytest.mark.torch
def test_a_run_notes_a_hash_of_its_first_examples_before_it_trains(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from saplex.train import thinker_train

    monkeypatch.setattr(thinker_train, "run", lambda *asked: asked[-1])
    asked = []

    def example(index):
        asked.append(index)
        return {name: np.full(3, index) for name in ("ids", "codes", "audio", "targets")}

    first, settings = [], {"batch": 2, "accumulate": 2}
    run = script.noted(first)
    assert run("out", "model", "1a", settings, 50, example, 0, 7, "manifest", "hook") == "hook"
    assert asked == [i for step in range(script.FIRST) for i in thinker_train.picks(50, 4, 7, step)]
    run("out", "model", "1a", settings | {"distill": 1.0}, 50, example, 0, 7, "manifest", "hook")
    run("out", "model", "1a", settings, 50, example, 0, 8, "manifest", "hook")
    assert first[0] == first[1] != first[2] and len(first[0]) == 64  # the arms read the same; another seed does not
