"""Tests of the allowed character set (design-plan 4.4). Deterministic, CPU only."""

import sys

import pytest

from saplex.text.charset import (
    CLASSES,
    char_class,
    content_mask_default,
    disallowed_chars,
    is_allowed_text,
    reply_classes,
    reply_stats,
)


def test_the_allowed_set_is_jis_x_0208_kanji_and_kana_plus_twelve_marks():
    allowed = {c for c in map(chr, range(sys.maxunicode + 1)) if is_allowed_text(c)}
    kanji = {c for c in allowed if "一" <= c <= "鿿"}  # the block of CJK unified ideographs
    hiragana = {c for c in allowed if "ぁ" <= c <= "ゖ"}
    katakana = {c for c in allowed if "ァ" <= c <= "ヺ"}
    assert len(kanji) == 2965 + 3390  # JIS X 0208 level 1 and level 2
    assert (len(hiragana), len(katakana)) == (83, 86)  # rows 4 and 5: ぁ to ん, ァ to ヶ
    assert allowed - kanji - hiragana - katakana == set("ー々〇、。！？・…〜「」")


@pytest.mark.parametrize(
    "text",
    [
        "京都なら、五月の下旬がおすすめです。",
        "コーヒーとヴァイオリン",
        "人々は時々そう言います",
        "警察は一一〇番、二〇二六年",  # the zero of a number written digit by digit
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


def test_every_disallowed_character_has_one_class():
    classes = {c: char_class(c) for c in "\n\u3000 3３٣WＪé髙你𠮷㐂﨑-（😀ｶ한ゔ\U000f0000"}
    assert classes == {
        **dict.fromkeys("\n\u3000 ", "space"),
        **dict.fromkeys("3３٣", "digit"),
        **dict.fromkeys("WＪé", "latin"),
        **dict.fromkeys("髙你𠮷㐂﨑", "han"),  # with extension A and the compatibility block
        **dict.fromkeys("-（😀ｶ한ゔ\U000f0000", "other"),  # the last one is a private-use character
    }


REPLIES = {
    "はい、そうですね。": set(),
    "": set(),
    "Wi-Fiは3月に使えます。": {"latin", "digit", "other"},
    "はい そうです\n": {"space"},
    "いいね😀": {"other"},
    "髙島屋に行きます。": {"han"},  # a kanji outside JIS X 0208 in a Japanese reply counts as Chinese text
    "你们好": {"han", "kanji_only"},
    "我是人工智能。": {"kanji_only"},  # Chinese in characters that Japanese shares: no character is disallowed
    "了解。": {"kanji_only"},  # the price of that signal: a Japanese reply without kana
}


def test_classes_of_a_reply():
    assert {reply: reply_classes(reply) for reply in REPLIES} == REPLIES
    assert all(classes <= set(CLASSES) for classes in REPLIES.values())


def test_statistics_of_replies_on_fixed_strings():
    assert reply_stats(list(REPLIES)) == {
        "replies": 9,
        "disallowed": 5,
        "chinese": 4,
        "space": 1,
        "digit": 1,
        "latin": 1,
        "han": 2,
        "other": 2,
        "kanji_only": 3,
        # by count, then in the order of their first occurrence
        "characters": [("i", 2), ("W", 1), ("-", 1), ("F", 1), ("3", 1), (" ", 1), ("\n", 1), ("😀", 1), ("髙", 1)]
        + [("你", 1), ("们", 1)],
    }
    assert reply_stats([])["replies"] == 0
    assert len(reply_stats(["abcdefghijklmnopqrstuvwxyz"])["characters"]) == 20


def test_content_mask_is_off_up_to_two_percent():
    assert [content_mask_default(n, 250) for n in (0, 5, 6, 250)] == ["off", "off", "on", "on"]
    assert [content_mask_default(n, 200) for n in (4, 5)] == ["off", "on"]
    assert content_mask_default(1, 32) == "on"  # a smoke run of 32 replies: one reply is 3%
