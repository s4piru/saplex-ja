"""Kana readings of utterances, fixed when the script is written (docs/spec/03-data-pipeline.md, "Text generation").

The dictionary misreads numbers, counters, dates and names (二〇二六年 as ニレーニロクネン, 九時四分 as キュージシフン,
一本 as イチポン), so it only finds these spans and reads the rest of a sentence. The reading of a span is asked of
the generator, and this module checks of the answer what a program can check: its form, and that no span is left out.
"""

import re

from saplex.text import charset
from saplex.text.kana import count_morae
from saplex.text.segment import analyse

SPOKEN = charset.KANA | {"ー"}  # what a reading is written with
# The vowel of each katakana, for writing a long vowel as ー (ジュウ and ジュー are one reading).
ROWS = {
    "ア": "アカサタナハマヤラワガザダバパァャヮ",
    "イ": "イキシチニヒミリギジヂビピィ",
    "ウ": "ウクスツヌフムユルグズヅブプゥュヴ",
    "エ": "エケセテネヘメレゲゼデベペェ",
    "オ": "オコソトノホモヨロヲゴゾドボポォョ",
}
VOWEL = {kana: vowel for vowel, row in ROWS.items() for kana in row}
LONG = {("ア", "ア"), ("イ", "イ"), ("ウ", "ウ"), ("エ", "エ"), ("エ", "イ"), ("オ", "オ"), ("オ", "ウ")}
# What continues a span: 二〇二六 年 十二 月, 三十 分 後, 山田 太郎 さん, 富士 山.
JOINS = {("number", "number"), ("number", "counter"), ("counter", "number"), ("counter", "counter")}
JOINS |= {("name", "name"), ("name", "tail"), ("tail", "tail"), ("tail", "name")}


def katakana(kana) -> str:
    """`kana` with its hiragana written as katakana."""
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in kana)


def hiragana(kana) -> str:
    """`kana` with its katakana written as hiragana."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in kana)


def fold(kana) -> str:
    """`kana` in katakana, with a vowel that lengthens the kana before it written as ー. For comparing two readings
    only: it also joins two vowels that meet at the border of two words."""
    out = []
    for c in katakana(kana):
        long = out and c in "アイウエオ" and (VOWEL.get(out[-1]), c) in LONG
        out.append("ー" if long else c)
    return "".join(out)


def spans(display) -> list[tuple[int, int, str]]:
    """The parts of `display` whose reading is fixed by the generator, as (start, end, reading of the dictionary):
    the runs of numerals with the counter or suffix after each (so also dates and times), and the proper names
    with the nouns and suffixes that follow them directly (富士山, 羽生さん)."""
    found, before = [], None
    for m in analyse(display):
        if m.pos.startswith("名詞,数詞"):  # not 助数詞可能, a noun that can count: 時間, 月, 機
            kind = "number"
        elif "固有名詞" in m.pos:
            kind = "name"
        elif before == "number" and (m.pos.startswith("接尾辞") or "助数詞" in m.pos):
            kind = "counter"
        elif before == "counter" and m.pos.startswith("接尾辞"):  # 三十分 後, 一つ 目
            kind = "counter"
        elif before in ("name", "tail") and m.pos.startswith(("名詞", "接尾辞")):
            kind = "tail"
        else:
            kind = None
        if kind and found and found[-1][1] == m.start and (before, kind) in JOINS:
            found[-1] = (found[-1][0], m.end, found[-1][2] + m.reading)
        elif kind:
            found.append((m.start, m.end, m.reading))
        before = kind
    return found


def parse(display, answer) -> tuple[dict, list[str]]:
    """The readings that `answer` gives for the spans of `display`, in katakana by (start, end), and what is wrong
    with the answer (nothing: an empty list).

    An answer has one line per span, in their order: the span, a colon, its reading in kana. A reading has between
    half and twice (plus two) the morae of the dictionary's, which stops a reading that was cut or runs on. The
    lower bound leaves out the two morae of レー that the dictionary gives each 〇: 一〇〇〇円 is センエン.
    A zero outside every span is wrong whatever the answer: the dictionary gives it no sound (それは〇です).
    """
    wanted = spans(display)
    if any(c == "〇" and not any(start <= at < end for start, end, _ in wanted) for at, c in enumerate(display)):
        return {}, ["a 〇 that the dictionary takes for a symbol has no reading"]
    lines = [re.split("[：:]", line.strip()) for line in answer.splitlines() if line.strip()]
    if len(lines) != len(wanted) or any(len(line) != 2 for line in lines):
        return {}, [f"{len(lines)} lines for {len(wanted)} spans, or a line that is not a span, a colon and a reading"]
    fixed, problems = {}, []
    for (start, end, reference), (surface, kana) in zip(wanted, lines, strict=True):
        kana, morae = katakana("".join(kana.split())), count_morae(reference)
        low = (morae - 2 * display[start:end].count("〇")) / 2
        if surface.strip() != display[start:end]:
            problems.append(f"{surface!r} is not the span {display[start:end]!r}")
        elif not kana or not SPOKEN.issuperset(kana):
            problems.append(f"{kana!r} is not kana")
        elif not low <= count_morae(kana) <= 2 * morae + 2:
            problems.append(f"{kana!r} is too short or too long for {surface!r}")
        fixed[(start, end)] = kana
    return fixed, problems


def reading(display, fixed) -> str:
    """The reading of `display` in katakana: the dictionary's, with the reading of `fixed` for each of its spans.
    A word that the dictionary does not know stays as written, so the result is kana only if every word has a
    reading."""
    out, written = [], set()
    for m in analyse(display):
        span = next((s for s in fixed if s[0] <= m.start and m.end <= s[1]), None)
        if span is None:
            out.append(m.reading)
        elif span not in written:
            written.add(span)
            out.append(fixed[span])
    return katakana("".join(out))
