"""Tests of kana readings and mora counts. Deterministic, CPU only."""

import pytest

from saplex.text.kana import count_morae, to_kana


@pytest.mark.parametrize(
    ("kana", "morae"),
    [
        ("さくら", 3),
        ("しんぶん", 4),  # ん is a mora
        ("がっこう", 4),  # so is the geminate っ
        ("きって", 3),
        ("ロケット", 4),
        ("きょう", 2),  # a small kana belongs to the kana before it
        ("しゃしん", 3),
        ("ちょっと", 3),
        ("ジュース", 3),  # the long-vowel mark is a mora
        ("コーヒー", 4),
        ("おかあさん", 5),
        ("ファイル", 3),
        ("パーティー", 4),
        ("チェック", 3),
        ("コンピューター", 6),
    ],
)
def test_count_morae(kana, morae):
    assert count_morae(kana) == morae


def test_small_kana_add_no_mora():
    assert [count_morae("キ" + small) for small in "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"] == [1] * 18


def test_count_morae_counts_letters_only():
    assert count_morae("そう、です。") == 4
    assert count_morae("") == 0


def test_to_kana_gives_the_pronunciation_in_katakana():
    assert to_kana("今日は東京へ行きます。") == "キョーワトーキョーエイキマス"
    assert to_kana("Qwenです") == "Qwenデス"  # a word the dictionary does not know stays as written


def test_to_kana_reads_the_zero_only_as_a_digit():
    assert to_kana("一一〇番") == "イチイチレーバン"
    assert to_kana("それは〇です") == "ソレワデス"  # taken for a symbol: no reading


def test_morae_of_the_groups_in_the_plan_example():
    # design-plan 4.3.2: "Kyoto nara" has 5 morae and "gogatsu no" has 4.
    assert count_morae(to_kana("京都なら")) == 5
    assert count_morae(to_kana("五月の")) == 4
