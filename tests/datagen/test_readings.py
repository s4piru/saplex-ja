"""Tests of the readings that are fixed at script time, on fixed sentences. They need the dictionary of the extra
`text` and no model: the answers of the generator are typed here."""

import pytest

from saplex.datagen import readings
from saplex.text.kana import count_morae

SENTENCE = "二〇二六年十二月三日の九時四分に、羽生さんと日本橋で三本買いました。"
ANSWER = (
    "二〇二六年十二月三日：ニセンニジューロクネンジューニガツミッカ\n"
    "九時四分:くじよんぷん\n\n"  # a colon of either width, hiragana and an empty line are read
    " 羽生さん ： ハニュー サン \n"
    "日本橋：ニホンバシ\n"
    "三本：サンボン\n"
)
FIXED = {
    (0, 10): "ニセンニジューロクネンジューニガツミッカ",
    (11, 15): "クジヨンプン",
    (17, 21): "ハニューサン",
    (22, 25): "ニホンバシ",
    (26, 28): "サンボン",
}


def found(display):
    return [(display[start:end], reading) for start, end, reading in readings.spans(display)]


@pytest.mark.parametrize(
    ("display", "spans"),
    [
        # Dates, times and counters: a run of numerals with the counter after each. The dictionary misreads them.
        (
            SENTENCE[:15],
            [("二〇二六年十二月三日", "ニレーニロクネンジューニガツミッカ"), ("九時四分", "キュージシフン")],
        ),
        ("三十分後に二人で行きます。", [("三十分後", "サンジューフンゴ")]),  # 二人 is one noun for the dictionary
        ("一一〇番に電話してください。", [("一一〇番", "イチイチレーバン")]),
        # Names, with the nouns and suffixes that follow them directly.
        (
            "富士山の高さは三千七百七十六メートルです。",
            [("富士山", "フジヤマ"), ("三千七百七十六メートル", "サンゼンナナヒャクナナジューロクメートル")],
        ),
        ("山田太郎さんは二十歳です。", [("山田太郎さん", "ヤマダタローサン"), ("二十歳", "ニジューサイ")]),
        ("大阪の日本橋で会いましょう。", [("大阪", "オーサカ"), ("日本橋", "ニホンバシ")]),
        ("えーと、ちょっと聞きたいんですけど…", []),
        # A noun that can count is no numeral: without one before it, the dictionary reads it.
        ("時間がなくて困っています。", []),
        ("飛行機に乗ります。", []),
    ],
)
def test_spans_are_the_numbers_with_their_counters_and_the_names(display, spans):
    assert found(display) == spans


def test_answer_gives_one_reading_per_span_in_katakana():
    assert readings.parse(SENTENCE, ANSWER) == (FIXED, [])
    assert readings.parse("ありがとうございます。", "") == ({}, [])  # no span, so nothing to ask


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("\n".join(ANSWER.splitlines()[:-1]), "4 lines for 5 spans"),
        (ANSWER + "以上です。", "6 lines for 5 spans"),
        (ANSWER.replace("日本橋：", "日本橋 "), "a line that is not a span, a colon and a reading"),
        (ANSWER.replace("三本：", "三本：読み："), "a line that is not a span, a colon and a reading"),
        (ANSWER.replace("日本橋：", "日本："), "'日本' is not the span '日本橋'"),
        (ANSWER.replace("サンボン", "三本"), "'三本' is not kana"),
        (ANSWER.replace("サンボン", "sanbon"), "'sanbon' is not kana"),
        (ANSWER.replace("サンボン", ""), "'' is not kana"),
        (ANSWER.replace("ニホンバシ", "ニ"), "'ニ' is too short or too long for '日本橋'"),
        (ANSWER.replace("サンボン", "サンボン" * 3), "is too short or too long for '三本'"),
    ],
)
def test_answer_that_is_not_one_kana_reading_per_span_is_reported(answer, problem):
    problems = readings.parse(SENTENCE, answer)[1]
    assert len(problems) == 1 and problem in problems[0]


def test_zero_that_the_dictionary_takes_for_a_symbol_is_reported():
    # Decision 0015: 〇 is a digit in 一一〇番 and has no sound of its own as a symbol.
    assert readings.parse("答えは〇です。", "") == ({}, ["a 〇 that the dictionary takes for a symbol has no reading"])
    assert readings.parse("一一〇番です。", "一一〇番：ヒャクトーバン") == ({(0, 4): "ヒャクトーバン"}, [])
    # The dictionary reads every 〇 as レー, so the right reading of a round number is much shorter than its own.
    assert readings.parse("一〇〇〇円です。", "一〇〇〇円：センエン") == ({(0, 5): "センエン"}, [])
    assert readings.parse("一〇〇個です。", "一〇〇個：ヒャッコ") == ({(0, 4): "ヒャッコ"}, [])
    assert "too short" in readings.parse("一〇〇〇円です。", "一〇〇〇円：セ")[1][0]


def test_reading_is_the_dictionary_s_with_the_fixed_readings_in_their_places():
    kana = readings.reading(SENTENCE, FIXED)
    assert (
        kana == "ニセンニジューロクネンジューニガツミッカノクジヨンプンニハニューサントニホンバシデサンボンカイマシタ"
    )
    assert count_morae(kana) == 47 and readings.SPOKEN.issuperset(kana)
    assert readings.reading("ありがとうございます。", {}) == "アリガトーゴザイマス"  # は as ワ, long vowels as ー
    assert readings.reading("…", {}) == ""
    # A word that the dictionary does not know stays as written: kana becomes katakana, anything else shows.
    assert readings.reading("ググってみます。", {}) == "ググッテミマス"
    assert not readings.SPOKEN.issuperset(readings.reading("ワイファイはWiFiです。", {}))


@pytest.mark.parametrize(
    ("kana", "folded"),
    [
        ("ジュウ", "ジュー"),
        ("とうきょう", "トーキョー"),
        ("オカアサン", "オカーサン"),
        ("とけい", "トケー"),
        ("キョー", "キョー"),
    ],
)
def test_fold_writes_a_long_vowel_as_its_mark(kana, folded):
    assert readings.fold(kana) == folded
