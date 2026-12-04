"""Tests of morphemes, bunsetsu starts and group candidates (design-plan 4.3.2, spec 02). Deterministic, CPU only."""

from itertools import accumulate
from pathlib import Path

import pytest

from saplex.text.segment import Morph, analyse, bunsetsu_starts, candidates

FIXTURE = Path(__file__).parent / "fixtures" / "bunsetsu.tsv"

# UniDic parts of speech as the tagger writes them.
NOUN, PRONOUN, VERB, ADJECTIVE = "名詞,普通名詞,一般,*", "代名詞,*,*,*", "動詞,一般,*,*", "形容詞,一般,*,*"
ADJECTIVAL_NOUN, ADVERB, ADNOMINAL = "形状詞,一般,*,*", "副詞,*,*,*", "連体詞,*,*,*"
CONJUNCTION, INTERJECTION, PREFIX = "接続詞,*,*,*", "感動詞,一般,*,*", "接頭辞,*,*,*"
PARTICLE, AUXILIARY, SUFFIX = "助詞,格助詞,*,*", "助動詞,*,*,*", "接尾辞,名詞的,一般,*"
COMMA, SYMBOL, BLANK = "補助記号,読点,*,*", "記号,一般,*,*", "空白,*,*,*"
DEPENDENT_VERB, DEPENDENT_ADJECTIVE = "動詞,非自立可能,*,*", "形容詞,非自立可能,*,*"
CONJUNCTIVE = "助詞,接続助詞,*,*"
TE, DE, TO, CASE_DE = ("て", CONJUNCTIVE), ("で", CONJUNCTIVE), ("と", CONJUNCTIVE), ("で", PARTICLE)

# 京都なら、五月の下旬が
KYOTO = [
    Morph("京都", 0, 2, "名詞,固有名詞,地名,一般", "キョート"),
    Morph("なら", 2, 4, AUXILIARY, "ナラ"),
    Morph("、", 4, 5, COMMA, ""),
    Morph("五月", 5, 7, NOUN, "ゴガツ"),
    Morph("の", 7, 8, PARTICLE, "ノ"),
    Morph("下旬", 8, 10, NOUN, "ゲジュン"),
    Morph("が", 10, 11, PARTICLE, "ガ"),
]


def row(*words):
    """One-character morphemes: a word is a part of speech (written x) or a pair of surface and part of speech."""
    pairs = [word if isinstance(word, tuple) else ("x", word) for word in words]
    return [Morph(surface, i, i + 1, pos, "x") for i, (surface, pos) in enumerate(pairs)]


def test_analyse_gives_surface_offsets_part_of_speech_and_reading():
    assert analyse("今日は晴れ。") == [
        Morph("今日", 0, 2, "名詞,普通名詞,副詞可能,*", "キョー"),
        Morph("は", 2, 3, "助詞,係助詞,*,*", "ワ"),
        Morph("晴れ", 3, 5, NOUN, "ハレ"),
        Morph("。", 5, 6, "補助記号,句点,*,*", ""),
    ]


def test_analyse_keeps_offsets_across_blanks_and_repeated_words():
    morphs = analyse(" はい、 はい\u3000そうです")
    assert [(m.surface, m.start, m.end) for m in morphs] == [
        ("はい", 1, 3),
        ("、", 3, 4),
        ("はい", 5, 7),
        ("\u3000", 7, 8),  # the tagger reports a full-width blank and skips a half-width one
        ("そう", 8, 10),
        ("です", 10, 12),
    ]
    assert [m.reading for m in morphs] == ["ハイ", "", "ハイ", "", "ソー", "デス"]
    assert bunsetsu_starts(morphs) == {1, 5, 8}
    # Adjacent repeats, and an inflected word keeps its surface: the search starts exactly where the last one ended.
    assert [(m.surface, m.start, m.end) for m in analyse("見てて")] == [("見", 0, 1), ("て", 1, 2), ("て", 2, 3)]


def test_a_word_the_dictionary_does_not_know_is_read_as_written():
    assert analyse("Qwenです") == [Morph("Qwen", 0, 4, NOUN, "Qwen"), Morph("です", 4, 6, AUXILIARY, "デス")]
    assert [m.reading for m in analyse("Wi-Fi")] == ["Wi", "", "Fi"]  # but a symbol it does not know is unspoken


@pytest.mark.parametrize(
    "pos",
    [NOUN, PRONOUN, VERB, ADJECTIVE, ADJECTIVAL_NOUN, ADVERB, ADNOMINAL, CONJUNCTION, INTERJECTION, PREFIX],
)
def test_a_content_word_or_a_prefix_starts_a_bunsetsu(pos):
    assert bunsetsu_starts(row(NOUN, PARTICLE, pos)) == {0, 2}


@pytest.mark.parametrize("pos", [PARTICLE, AUXILIARY, SUFFIX, COMMA, SYMBOL, BLANK])
def test_particles_auxiliaries_suffixes_and_punctuation_attach_to_the_unit_before(pos):
    assert bunsetsu_starts(row(NOUN, pos)) == {0}
    assert bunsetsu_starts(row(pos, NOUN)) == {0, 1}  # the first morpheme starts a unit whatever it is


@pytest.mark.parametrize(
    ("pos", "starts"),
    [
        ((PREFIX, NOUN, PARTICLE), {0}),  # お 仕事 は: a word right after a prefix
        ((PREFIX, VERB, AUXILIARY), {0}),  # お 待ち です
        ((NOUN, PREFIX, NOUN), {0, 1}),  # 東京 新 大阪: the prefix starts a unit even after a noun
        ((NOUN, NOUN, PARTICLE), {0}),  # 天気 予報 に: consecutive nouns
        ((NOUN, VERB), {0, 1}),  # 雨 降る
        ((VERB, NOUN), {0, 1}),  # 降る 雨
        ((PRONOUN, NOUN), {0, 1}),  # 私 自身: a pronoun is not a noun here
        ((ADVERB, ADVERB), {0, 1}),  # もう 少し: only nouns form compounds
        ((VERB, TE, DEPENDENT_VERB, AUXILIARY), {0}),  # 晴れ て い ます: a dependent verb after て
        ((VERB, DE, DEPENDENT_VERB), {0}),  # 読ん で いる: or after で
        ((VERB, TE, DEPENDENT_ADJECTIVE), {0}),  # 見 て ほしい
        ((VERB, DEPENDENT_VERB), {0}),  # 飲み すぎる: or right after a verb
        ((VERB, DEPENDENT_ADJECTIVE), {0}),  # 住み よい
        ((ADJECTIVE, DEPENDENT_VERB), {0}),  # 暗く する: or right after an adjective
        ((NOUN, AUXILIARY, DEPENDENT_VERB), {0}),  # 楽 に なる: or right after an auxiliary
        ((VERB, TE, VERB), {0, 2}),  # 歩い て 帰る: a verb that is not dependent
        ((NOUN, PARTICLE, DEPENDENT_VERB), {0, 2}),  # 習慣 に する: after any other particle it is the predicate
        ((VERB, PARTICLE, DEPENDENT_VERB), {0, 2}),  # 見 に 行く
        ((VERB, TO, DEPENDENT_ADJECTIVE), {0, 2}),  # 洗う と いい: a conjunctive particle other than て and で
        ((NOUN, CASE_DE, DEPENDENT_VERB), {0, 2}),  # 駅 で 見る: で as a case particle
        # 行っ て も いい: not right after て, so it is cut. This follows option B as worded and goes against the
        # label convention (うかがってもよろしい is one bunsetsu).
        ((VERB, TE, PARTICLE, DEPENDENT_ADJECTIVE), {0, 3}),
        ((NOUN, DEPENDENT_VERB), {0, 1}),  # 確認 する: never after a noun
        ((ADVERB, DEPENDENT_ADJECTIVE), {0, 1}),  # とても いい
        ((NOUN, COMMA, NOUN), {0, 2}),  # 肉 、 魚: nothing attaches across punctuation
        ((VERB, TE, COMMA, DEPENDENT_VERB), {0, 3}),  # 歩い て 、 見る
    ],
)
def test_exceptions_that_attach_to_the_unit_before(pos, starts):
    assert bunsetsu_starts(row(*pos)) == starts


@pytest.mark.parametrize(
    "label",
    [
        "映画を|見に|行く",  # the four examples of issue #28: after a case particle the word is the predicate
        "習慣に|する",
        "三十分も|あれば",
        "寒くなって",  # but なる right after an adjective still attaches, against the hand label 寒く|なって
        "晴れています",
        "読んでいる",
        "東京で|見る",
    ],
)
def test_a_dependent_verb_attaches_only_after_te_or_an_inflected_word(label):
    units = label.split("|")
    assert bunsetsu_starts(analyse("".join(units))) == {0, *accumulate(len(u) for u in units[:-1])}


def test_bunsetsu_starts_are_char_offsets():
    assert bunsetsu_starts(KYOTO) == {0, 5, 8}
    assert bunsetsu_starts([]) == set()


def test_boundary_f1_on_the_hand_labelled_sentences():
    labels = [x.split("\t")[0] for x in FIXTURE.read_text(encoding="utf-8").splitlines() if not x.startswith("#")]
    assert len(labels) == 20
    hit = extra = missed = 0
    for label in labels:
        units = label.split("|")
        gold = set(accumulate(len(u) for u in units[:-1]))  # every start but the first, which is no boundary
        found = bunsetsu_starts(analyse("".join(units))) - {0}
        hit, extra, missed = hit + len(found & gold), extra + len(found - gold), missed + len(gold - found)
    assert 2 * hit / (2 * hit + extra + missed) >= 0.95


def test_candidates_are_tier_1_at_a_bunsetsu_start_and_tier_2_at_another_morpheme():
    spans = [(m.start, m.end) for m in KYOTO]  # one token per morpheme
    # Token 0 opens the first group and the comma is not spoken: neither is a candidate.
    assert candidates(spans, KYOTO) == {1: 2, 3: 1, 4: 2, 5: 1, 6: 2}
    # 天気 予報 に: the second noun of a compound starts a morpheme, not a bunsetsu.
    assert candidates([(0, 1), (1, 2), (2, 3)], row(NOUN, NOUN, PARTICLE)) == {1: 2, 2: 2}


def test_candidates_drop_a_boundary_that_falls_inside_a_token():
    # 京都 / なら / 、 / 五月 / の下 / 旬 / が: the token の下 swallows the bunsetsu start at 下旬.
    spans = [(0, 2), (2, 4), (4, 5), (5, 7), (7, 9), (9, 10), (10, 11)]
    assert candidates(spans, KYOTO) == {1: 2, 3: 1, 4: 2, 6: 2}
    # 京都なら / 、五月 / の / 下旬が: the morpheme starts at なら and が and the bunsetsu start at 五月 are inside.
    assert candidates([(0, 4), (4, 7), (7, 8), (8, 11)], KYOTO) == {2: 2, 3: 1}


def test_candidates_keep_the_byte_tokens_of_one_character_together():
    # The tokenizer gives every byte token of a split character the span of that character: here 京, 五 and 下.
    spans = [(0, 1), (0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (5, 6), (5, 6), (6, 7), (7, 8), (8, 9), (8, 9), (9, 11)]
    assert candidates(spans, KYOTO) == {3: 2, 5: 1, 9: 2, 10: 1}
    # A token can also end with the first bytes of the next character: here の with the head of 下, then the rest of 下.
    spans = [(0, 2), (2, 4), (4, 5), (5, 7), (7, 9), (8, 9), (9, 10), (10, 11)]
    assert candidates(spans, KYOTO) == {1: 2, 3: 1, 4: 2, 7: 2}
