"""Tests of the allowed character set (design-plan 4.4). Deterministic, CPU only."""

import sys

import pytest

from saplex.text.charset import disallowed_chars, is_allowed_text


def test_the_allowed_set_is_jis_x_0208_kanji_and_kana_plus_eleven_marks():
    allowed = {c for c in map(chr, range(sys.maxunicode + 1)) if is_allowed_text(c)}
    kanji = {c for c in allowed if "一" <= c <= "鿿"}  # the block of CJK unified ideographs
    hiragana = {c for c in allowed if "ぁ" <= c <= "ゖ"}
    katakana = {c for c in allowed if "ァ" <= c <= "ヺ"}
    assert len(kanji) == 2965 + 3390  # JIS X 0208 level 1 and level 2
    assert (len(hiragana), len(katakana)) == (83, 86)  # rows 4 and 5: ぁ to ん, ァ to ヶ
    assert allowed - kanji - hiragana - katakana == set("ー々、。！？・…〜「」")


@pytest.mark.parametrize(
    "text",
    [
        "京都なら、五月の下旬がおすすめです。",
        "コーヒーとヴァイオリン",
        "人々は時々そう言います",
        "「えっ！？」…そう・です〜",
        "痩せると腎臓に",  # kanji that the tokenizer splits into two tokens (design-plan 4.4)
        "的是",  # Chinese written with characters shared with Japanese is not caught
        "",
    ],
)
def test_text_in_the_allowed_set(text):
    assert is_allowed_text(text)
    assert disallowed_chars(text) == []


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("Wi-Fiは3月に", ["W", "i", "-", "F", "i", "3"]),  # one entry per occurrence, in text order
        ("ＪＲの１番線", ["Ｊ", "Ｒ", "１"]),  # full-width letters and digits
        ("ｶﾞｲﾄﾞ", ["ｶ", "ﾞ", "ｲ", "ﾄ", "ﾞ"]),  # half-width katakana
        ("你们好", ["你", "们"]),  # simplified Chinese; 好 is shared with Japanese
        ("髙島屋と𠮷野家", ["髙", "𠮷"]),  # kanji outside JIS X 0208, one of them a four-byte character
        ("한글もАБВも", ["한", "글", "А", "Б", "В"]),  # other scripts
        ("（はい）、『いいえ』", ["（", "）", "『", "』"]),  # punctuation outside the list
        ("はい そう\u3000です\n", [" ", "\u3000", "\n"]),  # blanks
        ("いいね😀", ["😀"]),
    ],
)
def test_characters_outside_the_allowed_set_are_listed(text, bad):
    assert disallowed_chars(text) == bad
    assert not is_allowed_text(text)
