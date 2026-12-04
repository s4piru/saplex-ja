import pytest

from saplex.align.mapping import FRAME, agreement, char_spans, phrased, pieces, token_onsets, units
from saplex.datagen.schema import TokenTiming


def spans_of(*tokens):
    """The character spans of `tokens`, the pieces of a text in their order."""
    ends = [sum(map(len, tokens[: k + 1])) for k in range(len(tokens))]
    return [(end - len(token), end) for token, end in zip(tokens, ends, strict=True)]


def test_char_spans_give_a_split_character_to_each_of_its_tokens():
    assert char_spans(["あ", "あ�", "あ�", "あい", "あいう。"]) == [(0, 1), (1, 2), (1, 2), (1, 2), (2, 4)]


@pytest.mark.parametrize(
    ("surface", "reading", "parts"),
    [
        ("食べる", "タベル", [(0, 1, 1), (1, 2, 1), (2, 3, 1)]),
        ("一人", "ヒトリ", [(0, 2, 3)]),
        ("は", "ワ", [(0, 1, 1)]),
        ("行こう", "イコー", [(0, 3, 3)]),
        ("ちゃっ", "チャッ", [(0, 2, 1), (2, 3, 1)]),
        ("こんにちは", "コンニチワ", [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)]),
        ("お父さん", "オトーサン", [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 4, 1)]),
    ],
)
def test_pieces_are_the_kana_that_the_reading_spells_and_the_rest_as_one(surface, reading, parts):
    assert pieces(surface, reading) == parts


def test_a_word_whose_reading_cannot_be_divided_gives_its_tokens_one_onset():
    words = [("一人", 0.16, 0.64), ("で", 0.64, 0.8), ("行く", 0.8, 1.2)]
    timing = token_onsets("一人で行く。", "ヒトリデイク", spans_of("一", "人", "で", "行", "く", "。"), words)
    assert timing.onset_s == [0.16, 0.16, 0.64, 0.8, 1.0, 1.2]  # く after one of the two morae; 。 at the end
    assert (timing.bunsetsu_starts, timing.morph_starts, timing.confidence) == ([3], [2], 1.0)


def test_a_span_with_a_fixed_reading_is_one_piece_with_the_morae_of_that_reading():
    assert units("20日に行く", "ハツカニイク")[:2] == [(0, 3, 0, 3), (3, 4, 3, 4)]
    words = [("20", 0.0, 0.3), ("日", 0.3, 0.45), ("に", 0.45, 0.6), ("行く", 0.6, 1.0)]
    timing = token_onsets("20日に行く", "ハツカニイク", spans_of("20", "日", "に", "行く"), words)
    assert timing.onset_s == [0.0, 0.0, 0.45, 0.6]
    # A reading of another text: the span keeps what the dictionary has, カ and nothing for 20.
    assert units("20日に行く", "ニジューニチニイッタ")[0] == (0, 3, 0, 1)


def test_the_tokens_of_one_character_share_its_onset():
    words = [("猫", 0.2, 0.6), ("が", 0.6, 0.7)]
    timing = token_onsets("猫が", "ネコガ", [(0, 1), (0, 1), (1, 2)], words)
    assert timing.onset_s == [0.2, 0.2, 0.6]
    assert (timing.bunsetsu_starts, timing.morph_starts) == ([], [2])


def test_the_tokens_of_a_katakana_word_start_with_their_morae():
    spans = spans_of("コ", "ン", "ピュ", "ー", "ター", "を")
    timing = token_onsets(
        "コンピューターを", "コンピューターオ", spans, [("コンピューター", 1.0, 1.6), ("を", 1.6, 1.7)]
    )
    assert timing.onset_s == [1.0, 1.1, 1.2, 1.3, 1.4, 1.6]
    late = token_onsets(
        "コンピューター", "コンピューター", spans_of("コンピ", "ューター"), [("コンピューター", 1.0, 1.6)]
    )
    assert late.onset_s == [1.0, 1.2]  # a token that starts with a small kana starts with the kana before it


def test_punctuation_starts_where_the_word_before_it_ends():
    words = [("はい", 0.5, 0.9), ("そう", 1.4, 1.7), ("です", 1.7, 2.0)]
    timing = token_onsets(
        "「はい、そうです。」", "ハイソーデス", spans_of("「", "はい", "、", "そう", "です", "。」"), words
    )
    assert timing.onset_s == [0.0, 0.5, 0.9, 1.4, 1.7, 2.0]
    joined = token_onsets("はい、そうです", "ハイソーデス", spans_of("はい", "、そう", "です"), words)
    assert joined.onset_s == [0.5, 1.4, 1.7]  # a token with a spoken character starts with that character
    assert timing.pauses == [] and joined.pauses == []  # 0.5 s without a word
    late = [("はい", 0.5, 0.9), ("そう", 1.5, 1.7), ("です", 2.4, 2.6)]
    assert token_onsets("はい、そうです", "ハイソーデス", spans_of("はい", "、", "そ", "う", "です"), late).pauses == [
        2,
        4,
    ]


def test_the_words_of_the_reading_give_the_same_onsets_as_the_words_of_the_text():
    text, reading = "一人で東京に行く。", "ヒトリデトーキョーニイク"
    spans = spans_of("一人", "で", "東京", "に", "行", "く", "。")
    words = [("一人", 0.0, 0.6), ("で", 0.6, 0.8), ("東京", 0.8, 1.6), ("に", 1.6, 1.8), ("行く", 1.8, 2.2)]
    kana = [("ひとり", 0.0, 0.6), ("で", 0.6, 0.8), ("とー", 0.8, 1.2), ("きょー", 1.2, 1.6), ("にい", 1.6, 2.0)]
    kana.append(("く", 2.0, 2.2))
    a, b = token_onsets(text, reading, spans, words), token_onsets(text, reading, spans, kana, kana=True)
    assert a == b
    assert a.onset_s == [0.0, 0.6, 0.8, 1.6, 1.8, 2.0, 2.2]


def test_phrased_puts_a_comma_before_every_bunsetsu_of_the_reading():
    assert phrased("一人で東京に行く。", "ヒトリデトーキョーニイク") == "ヒトリデ、トーキョーニ、イク"
    assert phrased("二十日にお茶を飲んじゃった", "ハツカニオチャオノンジャッタ") == "ハツカニ、オチャオ、ノンジャッタ"
    assert phrased("はい", "ハイ") == "ハイ" and phrased("。", "") == ""


def test_a_word_that_the_text_does_not_have_lowers_the_confidence():
    spans = spans_of("一人", "で", "行く")
    words = [("一人", 0.0, 0.6), ("て", 0.6, 0.8), ("行く", 0.8, 1.2)]
    timing = token_onsets("一人で行く", "ヒトリデイク", spans, words)
    assert timing.confidence == pytest.approx(5 / 6)
    assert timing.onset_s == [0.0, 0.8, 0.8]  # で has no word: it starts with the next one
    assert token_onsets("一人で行く", "ヒトリデイク", spans, []).confidence == 0.0
    assert (
        token_onsets("一人で行く", "ヒトリデイク", spans, [("行く", 0.8, 1.2), ("一人", 0.0, 0.6)]).confidence == 1 / 3
    )


def test_onsets_never_go_back_when_the_words_do():
    words = [("一人", 0.5, 0.9), ("で", 0.4, 0.6), ("行く", 0.9, 1.2)]
    assert token_onsets("一人で行く", "ヒトリデイク", spans_of("一人", "で", "行く"), words).onset_s == [0.5, 0.5, 0.9]


def test_agreement_counts_the_heads_of_groups_within_one_frame():
    a = TokenTiming([0.0, 0.5, 1.0, 1.5], [2, 3], [1], [], 1.0)
    b = TokenTiming([FRAME, 0.9, 1.0 + 2 * FRAME, 1.5], [2, 3], [1], [], 1.0)
    assert agreement([(a, b)]) == pytest.approx(2 / 3)  # the heads are the tokens 0, 2 and 3
    assert agreement([(a, b), (a, a)]) == pytest.approx(5 / 6)
