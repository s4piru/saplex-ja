"""The measures of what a talker says (docs/spec/05-talker.md, "Evaluation")."""

import numpy as np

from saplex.stream import Spec
from saplex.train import talker_eval
from saplex.train.talker_data import SAMPLES

SPEC = Spec.from_first_id(30)
TOKENS = {1: "今日は".encode(), 2: "三".encode(), 3: "日です。".encode(), 4: "はい".encode()}
PAD, SE, SS = SPEC.pad, SPEC.se, SPEC.ss
FED = [PAD, 4, PAD, SE, SPEC.epad, 1, 2, 3, PAD, SS, PAD, SE, SS, PAD, SE, 4, SS, PAD]


def test_turns_are_cut_at_every_se_and_hold_what_their_word_pieces_spell():
    assert talker_eval.turns(FED, SPEC, TOKENS) == [
        {"start": 0, "end": 3, "first": 1, "text": "はい"},  # words before the first SE
        {"start": 3, "end": 11, "first": 5, "text": "今日は三日です。"},
        {"start": 14, "end": 18, "first": 15, "text": "はい"},  # the turn without a word between them is no turn
    ]


def test_the_numbers_of_a_turn_read_digits_and_kanji_as_kana_and_find_the_first_sound():
    turn = talker_eval.turns(FED, SPEC, TOKENS)[1]
    pcm = np.zeros(18 * SAMPLES, np.float32)
    pcm[SAMPLES : 2 * SAMPLES] = 0.1  # the turn before
    pcm[8 * SAMPLES : 10 * SAMPLES] = 0.1  # from frame 8 on: three frames behind the first word piece
    assert talker_eval.numbers(turn, pcm, "今日は3日です") == {"kana": (0, 9), "delay": 3}  # キョーワミッカデス
    assert talker_eval.numbers(turn, pcm, "今日は三日") == {"kana": (2, 9), "delay": 3}
    assert talker_eval.numbers(turn, pcm[: 8 * SAMPLES], "") == {"kana": (9, 9), "delay": None}
    quiet = talker_eval.numbers(turn, 0.001 * np.ones(18 * SAMPLES, np.float32), "")  # -60 dBFS is no sound
    assert quiet["delay"] is None


def test_the_summary_counts_every_set_by_the_names_of_its_records():
    rows = [
        {"record": "d3b-000001", "kana": (1, 10), "delay": 3},
        {"record": "d3b-000002", "kana": (3, 10), "delay": 5},
        {"record": "d3b-000002", "kana": (10, 10), "delay": None},
        {"record": "d1b-000001", "kana": (0, 20), "delay": 4},
    ]
    assert talker_eval.summary(rows) == {
        "all": {"turns": 4, "cer": 14 / 50, "silent": 0.25, "delay": 4},
        "dialogues": {"turns": 3, "cer": 14 / 30, "silent": 1 / 3, "delay": 4.0},
        "single turns": {"turns": 1, "cer": 0.0, "silent": 0.0, "delay": 4},
    }
