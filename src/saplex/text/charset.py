"""The characters the agent may write: JIS X 0208 kanji, kana and Japanese punctuation (design-plan 4.4)."""


def _rows(first, last):
    """The characters of JIS X 0208 rows first..last. EUC-JP encodes a character as (row + 0xA0, cell + 0xA0)."""
    codes = (bytes([0xA0 + row, 0xA0 + cell]) for row in range(first, last + 1) for cell in range(1, 95))
    return "".join(code.decode("euc_jp", errors="ignore") for code in codes)  # an unassigned cell decodes to nothing


# Row 4 is hiragana, row 5 katakana, rows 16 to 84 the 6,355 kanji. The long-vowel mark and the repetition mark
# are not in those rows but belong to kana and kanji spellings (コーヒー, 人々).
ALLOWED = frozenset(_rows(4, 5) + _rows(16, 84) + "ー々" + "、。！？・…〜「」")


def disallowed_chars(s) -> list[str]:
    """The characters of `s` outside the allowed set, in order, one entry per occurrence."""
    return [c for c in s if c not in ALLOWED]


def is_allowed_text(s) -> bool:
    return not disallowed_chars(s)
