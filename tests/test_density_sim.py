"""Tests of scripts/density_sim.py with fake tokenizers. Deterministic, CPU only, nothing is downloaded."""

import json
import random
from collections import Counter
from pathlib import Path

import pytest
from density_sim import HEADER, char_onsets, density, load_tokenizer, mora_count, report, simulate, table_row

from saplex.text.segment import analyse

SENTENCES = (Path(__file__).parent / "fixtures" / "sentences_ja.txt").read_text(encoding="utf-8").splitlines()


def per_char(text):
    """Fake tokenizer: every char is a token."""
    return [(i, i + 1) for i in range(len(text))]


def three_chars(text):
    """Fake tokenizer: every three chars are a token, whatever the words are."""
    return [(i, min(i + 3, len(text))) for i in range(0, len(text), 3)]


def per_morpheme(text):
    """Fake tokenizer: every morpheme is a token."""
    return [(m.start, m.end) for m in analyse(text)]


def split_third_char(text):
    """Fake tokenizer: every char is a token, but the third char is two tokens with the same span."""
    return [(i, i + 1) for i in range(len(text)) for _ in range(2 if i == 2 else 1)]


class Mid:
    """In place of random.Random: every draw is the middle of its range. A mora lasts exactly 1 / rate seconds,
    a comma 0.25 s and a full stop 0.475 s."""

    @staticmethod
    def uniform(low, high):
        return (low + high) / 2


def counts(seconds, tokens, groups, **other):
    """What simulate returns when nothing is late, early, dropped, split or rejected, except for `other`."""
    return {
        "rejected": 0,
        "seconds": pytest.approx(seconds),
        "tokens": tokens,
        "groups": groups,
        "late": Counter({0: tokens}),
        "advance": {"p50": 0, "p90": 0, "p99": 0, "max": 0},
        "tier1": 0,
        "tier1_dropped": 0,
        "tier2_used": 0,
        "pauses": Counter(),
        "ss_se": 0,
        "chained": 0,
    } | other


def test_the_fixture_holds_the_91_sentences_of_appendix_d():
    assert len(SENTENCES) == 91
    assert density(per_char, SENTENCES) == (2964, 3165, 2964)


def test_density_counts_tokens_morae_and_chars():
    assert density(per_morpheme, ["今日は、晴れ。", "はい", "3時"]) == (8, 9, 11)


def test_a_spoken_morpheme_has_at_least_one_mora_and_punctuation_none():
    # The dictionary has no reading for the digit, so its reading is "3", which holds no kana.
    assert [mora_count(m) for m in analyse("3時、今日")] == [1, 1, 0, 2]


@pytest.mark.parametrize(
    ("text", "onsets"),
    [
        # At 12.5 morae per second a mora lasts 0.08 s. 今日 has 2 morae on 2 chars, 晴れ too.
        ("今日は、晴れ。", [0, 0.08, 0.16, 0.24, 0.49, 0.57, 0.65, 1.125]),
        ("はい,はい?", [0, 0.08, 0.16, 0.41, 0.49, 0.57, 1.045]),  # the half-width marks last as long
        ("えっ…", [0, 0.08, 0.16, 0.16]),  # other punctuation takes no time
        ("はい　はい", [0, 0.08, 0.16, 0.16, 0.24, 0.32]),  # nor does a blank
        ("はい はい", [0, 0.08, 0.16, 0.16, 0.24, 0.32]),  # the tagger drops a half-width blank: no morpheme holds it
        ("3時", [0, 0.08, 0.16]),  # a spoken morpheme without kana in its reading lasts one mora
    ],
)
def test_char_onsets_spreads_a_morpheme_over_its_chars(text, onsets):
    assert char_onsets(text, analyse(text), 12.5, Mid()) == pytest.approx(onsets)


# Wanted frames below are round(onset / 0.08 s) + 10. With Mid a mora lasts 1 frame at 12.5 morae per second and
# 2 frames at 6.25, a comma 3.125 frames and a full stop 5.9375.
@pytest.mark.parametrize(
    ("token_spans", "lines", "rate", "expected"),
    [
        # Chars want 10 11 12 13 | 16 17 18. The group of 晴れ。 starts on its frame after a gap of 2 frames.
        (per_char, ["今日は、晴れ。"], 12.5, counts(1.125, 7, 2, tier1=1, pauses=Counter({1: 1}))),
        # Chars want 10 to 14, a frame each: a second group at たべる would start 1 frame late, so the two bunsetsu
        # stay one group.
        (per_char, ["すしたべる"], 12.5, counts(0.4, 5, 1, tier1=1, tier1_dropped=1)),
        # オーストラリア (7 morae) wants 10 and を 24. In one group を would be 13 frames early, which costs more than
        # the cut at a morpheme: gap 24 - 11 = 13 frames, pause_12.
        (per_morpheme, ["オーストラリアを"], 6.25, counts(1.28, 2, 2, tier2_used=1, pauses=Counter({12: 1}))),
        # Tokens want 10 12 14 14 16 18. Only the first token of た is a candidate; a group there would put the
        # second one 1 frame late (8), so the bunsetsu boundary is dropped (2) and the tokens are 0 1 2 1 2 3 early.
        (
            split_third_char,
            ["すしたべる"],
            6.25,
            counts(0.8, 6, 1, tier1=1, tier1_dropped=1, advance={"p50": 1, "p90": 3, "p99": 3, "max": 3}),
        ),
        # Wanted 10, 24 (the full stop, 13 frames early in the first group) and 30. Gap 30 - 12 = 18 frames after
        # punctuation: an SS ... SE event.
        (
            per_morpheme,
            ["オーストラリア。オーストラリア"],
            6.25,
            counts(
                2.715,
                3,
                2,
                tier1=1,
                advance={"p50": 0, "p90": 13, "p99": 13, "max": 13},
                pauses=Counter({13: 1}),
                ss_se=1,
            ),
        ),
        # At 3.125 morae per second 見る wants 38: gap 38 - 11 = 27 frames with no punctuation, chained pauses.
        (per_morpheme, ["オーストラリア見る"], 3.125, counts(2.88, 2, 2, tier1=1, pauses=Counter({13: 1}), chained=1)),
        # At 31.25 morae per second a mora lasts 0.4 frames. The ten chars of the first line want 10 10 11 11 12
        # 12 12 13 13 14: the sixth would be 3 frames late, rejected. はい wants 10 10: its second char is late.
        (
            per_char,
            ["ありがとうございます", "はい"],
            31.25,
            counts(0.064, 2, 1, rejected=1, late=Counter({0: 1, 1: 1})),
        ),
        # Two lines in one pool. The second wants 10 14 16 | 19 23 and is 0 3 4 | 0 3 frames early, the first
        # 0 13 | 0: eight tokens, sorted 0 0 0 0 3 3 4 13. Its gap is 19 - 13 = 6 frames.
        (
            per_morpheme,
            ["オーストラリア。オーストラリア", "今日は、晴れ。"],
            6.25,
            counts(
                4.24,
                8,
                4,
                tier1=2,
                advance={"p50": 0, "p90": 13, "p99": 13, "max": 13},
                pauses=Counter({13: 1, 5: 1}),
                ss_se=1,
            ),
        ),
    ],
)
def test_simulate_counts_what_the_planner_did(token_spans, lines, rate, expected):
    assert simulate(token_spans, lines, rate, Mid()) == expected


# The numbers that reference/density/density_sim.py gave for the same fake tokenizers, rates and seed before this
# script replaced it (docs/logs/M0-07.md), except the groups, the tier-1 and tier-2 counts and the pauses: the rule
# for dependent verbs changed after it (issue #28, docs/logs/M0-06.md), which adds 41 bunsetsu starts.
@pytest.mark.parametrize(
    ("token_spans", "rate", "expected"),
    [
        (
            three_chars,
            7.5,
            {
                "rejected": 3,
                "seconds": pytest.approx(484.1397057),
                "tokens": 978,
                "groups": 451,
                "late": Counter({0: 978}),
                "advance": {"p50": 4, "p90": 10, "p99": 19, "max": 23},
                "tier1": 157,
                "tier1_dropped": 0,
                "tier2_used": 206,
                "pauses": Counter(
                    {2: 5, 3: 37, 4: 20, 5: 32, 6: 17, 7: 39, 8: 26, 9: 26, 10: 26, 11: 25, 12: 21, 13: 89}
                ),
                "ss_se": 13,
                "chained": 76,
            },
        ),
        (
            per_char,
            14.0,
            {
                "rejected": 3,
                "seconds": pytest.approx(297.4693601),
                "tokens": 2840,
                "groups": 266,
                "late": Counter({0: 2632, 1: 162, 2: 46}),
                "advance": {"p50": 0, "p90": 3, "p99": 5, "max": 6},
                "tier1": 534,
                "tier1_dropped": 357,
                "tier2_used": 1,
                "pauses": Counter({0: 93, 1: 35, 2: 20, 3: 9, 4: 9, 5: 7, 6: 3, 7: 2}),
                "ss_se": 0,
                "chained": 0,
            },
        ),
    ],
)
def test_simulate_on_the_91_sentences(token_spans, rate, expected):
    assert simulate(token_spans, SENTENCES, rate, random.Random(0)) == expected


def test_table_row_formats_every_count():
    stats = {
        "rejected": 3,
        "seconds": 400.0,
        "tokens": 1600,
        "groups": 500,
        "late": Counter({0: 1580, 1: 16, 2: 4}),
        "advance": {"p50": 1, "p90": 5, "p99": 8, "max": 12},
        "tier1": 400,
        "tier1_dropped": 14,
        "tier2_used": 52,
        "pauses": Counter({1: 81, 2: 106, 3: 68, 4: 61, 5: 51, 7: 28, 13: 7}),  # 402 gaps; the five most common: 1 to 5
        "ss_se": 5,
        "chained": 2,
    }
    assert table_row(9.5, stats, 91) == (
        "| 9.5 | 1.25 | 3.20 | 98.75% / 1.00% / 0.25% | 1 / 5 / 8 / 12 | 3.5% (14/400) | 52 | 5 / 2 (of 402) | 3/91 "
        "| 1 to 5 |"
    )


def test_report_has_the_density_line_and_a_row_for_each_rate():
    lines = report(three_chars, SENTENCES).splitlines()
    assert lines[0] == (
        "91 sentences, 1016 tokens, 3165 morae, 2964 characters: 0.321 tokens per mora, 0.343 tokens per character"
    )
    assert lines[1:4] == ["", *HEADER.splitlines()]
    assert [row.split(" | ")[0] for row in lines[4:]] == ["| 6.5", "| 7.5", "| 8.5", "| 9.5"]
    assert lines[5] == (
        "| 7.5 | 0.93 | 2.17 | 100.00% / 0.00% / 0.00% | 4 / 10 / 19 / 23 | 0.0% (0/157) | 206 | 13 / 76 (of 363) "
        "| 3/91 | 3 to 13 |"
    )


def test_load_tokenizer_merges_bytes_and_gives_char_spans(tmp_path):
    pytest.importorskip("tokenizers")  # the `tokenizer` extra, which make setup does not install
    # あ is the bytes E3 81 82, written ã ģ Ĥ in a byte-level vocabulary. い (E3 81 84) has no entry for its last byte.
    (tmp_path / "vocab.json").write_text(json.dumps({"ã": 0, "ģ": 1, "Ĥ": 2, "ãģ": 3, "ãģĤ": 4}), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("ã ģ\nãģ Ĥ\n", encoding="utf-8")
    encoding = load_tokenizer(tmp_path).encode("ああい")
    assert (encoding.ids, encoding.offsets) == ([4, 4, 3], [(0, 1), (1, 2), (2, 3)])
