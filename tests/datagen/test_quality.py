"""The quality gates: every gate with a clip, a record or a set that passes it and one that does not."""

import dataclasses

import numpy as np
import pytest
from test_schema import META

from saplex.datagen import quality
from saplex.datagen.manifest import Entry
from saplex.stream import IGNORE, Spec
from saplex.text.kana import numerals

SPEC = Spec.from_first_id()
# A clip of an agent's voice that passes: 2.4 s, one of its 13 kana heard otherwise.
CLIP = {"voice": "a000", "seconds": 2.4, "capped": False, "short": False, "kana": (1, 13), "ends": True, "word": False}
CLIP |= {"level": -22.0, "before": -70.0}
WORD = CLIP | {"voice": "u003", "seconds": 0.6, "kana": (1, 2), "ends": False, "word": True}  # はい heard as はーい
TOKENS = {1: "は".encode(), 2: "い".encode()[:2], 3: "い".encode()[2:]}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"kana": (2, 13)}, "kana CER above the gate"),  # 0.154 above the 0.10 of the agent
        ({"ends": False}, "its end is not heard"),
        ({"capped": True}, "the synthesis ran to its cap"),
        ({"short": True}, "under 0.1 s a mora"),
        ({"before": -30.0}, "sound before its first word"),
    ],
)
def test_a_clip_passes_its_gates_and_fails_each_of_them(change, problem):
    assert quality.check_clip(CLIP) == [] and quality.check_clip(CLIP | {"before": None}) == []
    assert quality.check_clip(CLIP | change) == [problem]


def test_a_user_may_be_heard_worse_than_the_agent():
    assert quality.check_clip(CLIP | {"voice": "u003", "kana": (2, 13)}) == []  # 0.154 under 0.20
    assert quality.check_clip(CLIP | {"voice": "u003", "kana": (3, 13)}) == ["kana CER above the gate"]


def test_a_clip_of_a_user_under_one_second_is_judged_by_its_word_not_by_its_cer():
    assert quality.check_clip(WORD) == []  # a CER of 0.5 and no end heard
    assert quality.check_clip(WORD | {"word": False}) == ["not its word"]
    assert quality.check_clip(WORD | {"level": -47.0}) == ["too quiet"]
    assert quality.check_clip(WORD | {"short": True}) == ["under 0.1 s a mora"]
    assert quality.check_clip(WORD | {"seconds": 1.0}) == ["kana CER above the gate", "its end is not heard"]
    assert quality.check_clip(WORD | {"voice": "a000"}) == ["kana CER above the gate", "its end is not heard"]


def test_words_are_compared_without_their_long_vowels_and_digits_as_numbers():
    assert quality.plain("ああ") == quality.plain("あ") == "ア" and quality.plain("ホントウ") == quality.plain("ほんと")
    assert quality.plain("ふうん") == "フン" != quality.plain("うん")
    assert numerals("約1万2000年前、3776メートル") == "約一万二千年前、三千七百七十六メートル"
    assert numerals("１２,０００円と10個と110番") == "一万二千円と十個と百十番" and numerals("090の1") == "〇九〇の一"


def test_levels_of_a_clip_and_of_what_comes_before_its_first_word():
    pcm = np.concatenate([np.zeros(12000, np.float32), np.full(12000, 0.1, np.float32)])
    found = quality.levels(pcm, [["はい", 0.5, 1.0]], 24000)
    assert found["level"] == pytest.approx(-23.01, abs=0.01) and found["before"] == -120.0
    early = quality.levels(pcm[6000:], [["はい", 0.5, 1.0]], 24000)  # the word sounds 0.25 s before its time
    assert early["before"] == pytest.approx(-23.93, abs=0.01)  # 0.17 s of it, after 0.25 s of nothing
    assert quality.levels(pcm, [["はい", 0.05, 1.0]], 24000)["before"] is None  # inside the margin of the word
    assert quality.levels(pcm, [], 24000)["before"] is None and quality.dbfs(pcm[:0]) is None


def record(label, fed, frames=None, codes=None):
    frames = len(label) if frames is None else frames
    codes = np.zeros((frames if codes is None else codes, 8), "int16")
    meta = dataclasses.replace(META, frames=frames)
    return {"meta": meta, "label": np.array(label), "fed": np.array(fed), "user_codes": codes, "agent_codes": codes}


def test_a_record_passes_its_gates_and_fails_each_of_them():
    pad, ss, se = SPEC.pad, SPEC.ss, SPEC.se
    label, fed = [IGNORE, pad, se, IGNORE, 1, 2, 3, ss, pad], [ss, pad, se, SPEC.epad, 1, 2, 3, ss, pad]
    assert quality.check_record(record(label, fed), SPEC, TOKENS) == []
    assert quality.check_record(record(label, fed, codes=7), SPEC, TOKENS) == []  # two frames fewer
    wrong = quality.check_record(record(label, [ss, pad, se, SPEC.epad, 1, 2, 2, ss, pad]), SPEC, TOKENS)
    assert len(wrong) == 1 and wrong[0].startswith("grammar: frame 6, ")
    assert quality.check_record(record(label, fed, codes=6), SPEC, TOKENS) == [
        "codes of [6, 6] frames and a label of 9 for 9 frames"
    ]
    assert quality.check_record(record(label, fed, frames=8, codes=8), SPEC, TOKENS)[0].startswith("codes of [8, 8]")
    cut = [IGNORE, pad, se, IGNORE, 1, 2, ss, pad], [ss, pad, se, SPEC.epad, 1, 2, ss, pad]  # half of い
    assert quality.check_record(record(*cut), SPEC, TOKENS) == ["its tokens do not spell UTF-8"]


def meta(*turns):
    events = [{"type": "user_turn"}] + [
        {"type": "agent_turn", "tokens": tokens, "late": late} for tokens, late in turns
    ]
    return dataclasses.replace(META, events=events)


ITEMS = [("statement", "a000", False)] * 60 + [("question", "u000", False)] * 19 + [("short", "u000", True)]


def test_a_set_passes_its_gates_and_fails_each_of_them():
    manifest = [Entry("d1", "train", "u000", "f1", None), Entry("d2", "train", "u001", "f2", None)]
    assert quality.late([meta((40, 0), (60, 1)), meta((100, 1))]) == (2, 200)
    assert (
        quality.check_set(quality.late([meta((40, 0), (60, 1)), meta((100, 1))]), manifest, ITEMS) == []
    )  # 1% late, 1.25% lost
    assert quality.check_set(quality.late([meta((40, 0), (59, 1))]), manifest, ITEMS) == [
        "1 of 99 tokens are more than one frame late"
    ]
    leak = quality.check_set((0, 0), [*manifest, Entry("d3", "dev", "u000", "f3", None)], ITEMS)
    assert len(leak) == 1 and leak[0].startswith("speaker u000: ")
    lost = [("short", f"u{number:03d}", True) for number in range(1, 5)]  # four voices, one utterance each
    assert quality.check_set((0, 0), manifest, ITEMS + lost) == ["5 of 84 utterances rejected (all), above 5%"]
    assert quality.check_set((0, 0), manifest, ITEMS + [("question", "u000", True)] * 2) == [
        "3 of 22 utterances rejected (u000), above 10%"
    ]
    few = [*ITEMS, ("backchannel", "u001", True), ("stop_phrase", "u001", False)]  # one of two: too few to judge
    assert quality.check_set((0, 0), manifest, few) == []
    assert quality.rates(few) == {
        "all": [2, 82],
        "ordinary": [1, 80],
        "a000": [0, 60],
        "u000": [1, 20],
        "backchannel": [1, 1],
        "u001": [1, 2],
        "stop phrase": [0, 1],
    }
