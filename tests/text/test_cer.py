"""Tests of the normalization and the character error rate on fixed strings. Deterministic, CPU only."""

import pytest

from saplex.text.cer import cer, edit_distance, normalize


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("今日は、いい天気ですね。", "今日はいい天気ですね"),
        ("ＡＢＣは１２３ではない？", "abcは123ではない"),  # full-width letters and digits, then lower case
        ("ｶﾞｲﾄﾞ", "ガイド"),  # half-width katakana and their voicing marks
        ("は い　そう\tです\n", "はいそうです"),  # every kind of blank
        ("「コーヒー」と人々…", "コーヒーと人々"),  # the long-vowel mark and the repetition mark are letters
        ("が", "が"),  # a combining voicing mark is composed, not dropped
        ("a​b﻿", "ab"),  # format characters: a zero-width space, a byte order mark
        ("3月〜5月（約2か月）", "3月5月約2か月"),
        ("髙橋", "髙橋"),  # no folding of kanji variants
        ("葛\U000e0100飾", "葛飾"),  # a mark that NFKC does not compose: a variation selector
        ("１０００円＋税～♪", "1000円税"),  # symbols, the full-width tilde among them (NFKC gives ~)
        ("", ""),
    ],
)
def test_normalize(text, normalized):
    assert normalize(text) == normalized


@pytest.mark.parametrize(
    ("ref", "hyp", "distance"),
    [
        ("kitten", "sitting", 3),
        ("がぎぐ", "かきく", 3),
        ("コーヒーを二杯ください", "コーヒーを2杯ください", 1),
        ("下さい", "ください", 2),
        ("髙橋", "高橋", 1),
        ("", "あい", 2),
        ("あい", "", 2),
        ("あいう", "あいう", 0),
        ("あいう", "いう", 1),
        ("あいう", "あう", 1),  # a character left out in the middle, and at the end
        ("あいう", "あい", 1),
        ("あいう", "あえいう", 1),
    ],
)
def test_edit_distance(ref, hyp, distance):
    assert edit_distance(ref, hyp) == distance


def test_cer_is_micro_averaged_over_normalized_texts():
    pairs = [
        ("今日は、いい天気ですね。", "今日はいい天気ですね"),  # 0 of 10
        ("コーヒーを二杯ください", "コーヒーを2杯ください。"),  # 1 of 11
        ("下さい", ""),  # 3 of 3
        ("はい", "はい、ＡＢＣは１２３です"),  # 9 of 2: a rate above one is possible
    ]
    assert cer(pairs) == {"cer": 13 / 26, "distance": 13, "reference_chars": 26, "empty": 1, "with_digits": 2}
    assert cer(pairs[:1])["cer"] == 0
    assert cer([("あ", "。")]) == {"cer": 1.0, "distance": 1, "reference_chars": 1, "empty": 1, "with_digits": 0}
