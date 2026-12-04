"""Kana readings and mora counts."""

import re

from saplex.text.segment import analyse

DIGITS = "〇一二三四五六七八九"
SMALL = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")  # they change the kana before them and add no mora


def to_kana(text) -> str:
    """`text` as it is pronounced, in katakana (は as ワ, long vowels as ー). Punctuation is dropped; a word the
    dictionary does not know stays as written."""
    return "".join(m.reading for m in analyse(text))


def numerals(text) -> str:
    """`text` with every run of digits as a script writes the number, in kanji: 12,000 as 一万二千 (no 一 before 千,
    百 and 十), a run that starts with 0 digit by digit. A recognizer writes digits where the script has kanji."""

    def written(match):
        run = match.group()
        if run[0] == "0" or len(run) > 16:
            return "".join(DIGITS[int(c)] for c in run)
        out = ""
        for power, big in ((12, "兆"), (8, "億"), (4, "万"), (0, "")):
            part = [int(c) for c in f"{int(run) // 10**power % 10**4:04d}"]
            units = zip(part, ("千", "百", "十", ""), strict=True)
            small = [(DIGITS[d] if d > 1 or not unit else "") + unit for d, unit in units if d]
            out += "".join(small) + big if small else ""
        return out

    return re.sub(r"\d+", written, re.sub(r"(?<=\d),(?=\d{3})", "", text))


def count_morae(kana) -> int:
    """Morae of a kana string: one per kana, with ー, っ and ん counted and the small kana of SMALL not."""
    return sum(c.isalpha() and c not in SMALL for c in kana)
