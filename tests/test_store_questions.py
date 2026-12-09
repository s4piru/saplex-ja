"""Tests of `scripts/store_questions.py` that need no provider: the set of the conversations of a folder."""

import numpy as np
import pytest

from saplex.eval import sets

store_questions = pytest.importorskip("store_questions")  # needs the extra `cloud`, which make setup does not install


def test_the_conversations_of_a_folder_become_a_set_of_e11_without_texts(tmp_path):
    clips = [np.full(4800, 0.1 * (k + 1), np.float32) for k in range(10)]
    items = [
        {"ids": [f"q{k:02d}.wav" for k in range(5 * n, 5 * n + 5)], "clips": clips[5 * n : 5 * n + 5]} for n in (0, 1)
    ]
    index, files = store_questions.conversations("e11-ojt-m6", "open-jtalk", "ojt", items)
    assert {key: index[key] for key in ("name", "kind", "group", "split", "variant")} == {
        "name": "e11-ojt-m6",
        "kind": "e11",
        "group": "open-jtalk",
        "split": "dev",
        "variant": "plain",
    }
    assert [item["id"] for item in index["items"]] == ["e11-ojt-m6-00", "e11-ojt-m6-01"]
    assert index["items"][1]["clips"][4] == {"file": "clips/e11-ojt-m6-01-4.wav", "text": "", "role": "question"}
    assert all(item["voice"] == "ojt" and item["checks"] == [] for item in index["items"])
    assert files["clips/e11-ojt-m6-01-4.wav"] is clips[9] and len(files) == 10
    sets.write(tmp_path / "set", index, files)  # the format of a stored set
    read = sets.load(tmp_path / "set")
    assert np.abs(read["items"][0]["clips"][2]["pcm"] - 0.3).max() < 1 / 32768
