"""Kana readings and mora counts."""

from saplex.text.segment import analyse

SMALL = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")  # they change the kana before them and add no mora


def to_kana(text) -> str:
    """`text` as it is pronounced, in katakana (は as ワ, long vowels as ー). Punctuation is dropped; a word the
    dictionary does not know stays as written."""
    return "".join(m.reading for m in analyse(text))


def count_morae(kana) -> int:
    """Morae of a kana string: one per kana, with ー, っ and ん counted and the small kana of SMALL not."""
    return sum(c.isalpha() and c not in SMALL for c in kana)
