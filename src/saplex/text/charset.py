"""The characters the agent may write: JIS X 0208 kanji, kana and Japanese punctuation (design-plan 4.4)."""

import unicodedata
from collections import Counter


def _rows(first, last):
    """The characters of JIS X 0208 rows first..last. EUC-JP encodes a character as (row + 0xA0, cell + 0xA0)."""
    codes = (bytes([0xA0 + row, 0xA0 + cell]) for row in range(first, last + 1) for cell in range(1, 95))
    return "".join(code.decode("euc_jp", errors="ignore") for code in codes)  # an unassigned cell decodes to nothing


# Row 4 is hiragana, row 5 katakana, rows 16 to 84 the 6,355 kanji. The long-vowel mark, the repetition mark and
# the zero are not in those rows but belong to kana and kanji spellings (コーヒー, 人々) and to numbers written
# digit by digit (一一〇番; docs/decisions/0015-zero-in-charset.md).
KANA = frozenset(_rows(4, 5))
LEVEL1, KANJI = frozenset(_rows(16, 47)), frozenset(_rows(16, 84))  # the 2,965 kanji of the first level, and all
PUNCTUATION = frozenset("、。！？・…〜「」")
ALLOWED = KANA | KANJI | frozenset("ー々〇") | PUNCTUATION
# What can be wrong with a reply: a disallowed character of one of five classes, or kanji without any kana.
CLASSES = ("space", "digit", "latin", "han", "other", "kanji_only")


def disallowed_chars(s) -> list[str]:
    """The characters of `s` outside the allowed set, in order, one entry per occurrence."""
    return [c for c in s if c not in ALLOWED]


def is_allowed_text(s) -> bool:
    return not disallowed_chars(s)


# The blocks of ideographs: extension A, the unified block, the compatibility block, planes 2 and 3.
HAN = (("\u3400", "\u4dbf"), ("\u4e00", "\u9fff"), ("\uf900", "\ufaff"), ("\U00020000", "\U0003ffff"))


def _is_han(c):
    return any(first <= c <= last for first, last in HAN)


def char_class(c) -> str:
    """The class of a disallowed character: `space`, `digit`, `latin`, `han` (not in JIS X 0208) or `other`."""
    if c.isspace():
        return "space"
    if c.isdecimal():
        return "digit"
    if "LATIN" in unicodedata.name(c, ""):
        return "latin"
    return "han" if _is_han(c) else "other"


def reply_classes(reply) -> set[str]:
    """What is wrong with one reply: the classes of its disallowed characters, and `kanji_only` if it has kanji
    but no kana (Chinese written with characters that Japanese shares; also a reply such as 了解。)."""
    classes = {char_class(c) for c in disallowed_chars(reply)}
    if any(map(_is_han, reply)) and not KANA.intersection(reply):
        classes.add("kanji_only")
    return classes


def reply_stats(replies) -> dict:
    """Counts of replies: all, with a disallowed character, with Chinese text (`han` or `kanji_only`), one count
    for each class, and the twenty most frequent disallowed characters."""
    found = [reply_classes(reply) for reply in replies]
    return {
        "replies": len(found),
        "disallowed": sum(1 for classes in found if classes - {"kanji_only"}),
        "chinese": sum(1 for classes in found if classes & {"han", "kanji_only"}),
        **{name: sum(name in classes for classes in found) for name in CLASSES},
        "characters": Counter(c for reply in replies for c in disallowed_chars(reply)).most_common(20),
    }


def content_mask_default(disallowed, replies) -> str:
    """The default of `content_mask` by the rule of design-plan 4.4: `off` if at most 2% of the replies generated
    without the mask have a disallowed character, otherwise `on`."""
    return "on" if 100 * disallowed > 2 * replies else "off"
