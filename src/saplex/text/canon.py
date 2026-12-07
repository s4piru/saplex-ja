"""The canonicalizer table of the talker (docs/spec/05-talker.md, "Canonicalizer"): a token of the thinker that the
talker never read in training is mapped to a token that it read and that is the same sign, or to PAD.

Plain Python. The table has the format of the authors' engine (`duplexaudio.inference.talker.canon_table`, mode
`c1`): `{"c1": {id: [kind, new id]}, "space": {}, "punct": []}`. Of its kinds this builder writes "curly" (another
form of the same sign) and "PAD" (brackets and quotation marks, which have no sound); the English rules of the
blanks (`space`, `punct`) stay empty.
"""

import re
import unicodedata

WIDTHS = ("<wide>", "<narrow>")  # the compatibility forms that are the same character in another width
DOTS = re.compile(r"\.{3,}|…+|‥+|・{3,}")  # the ways to write an ellipsis
SILENT = ("Ps", "Pe", "Pi", "Pf")  # the categories of brackets and of quotation marks
QUOTES = "\"'"


def fold(text) -> str:
    """The spelling that the forms of one sign share: the full-width and half-width forms as the ordinary
    character, a compatibility ideograph as the ideograph it doubles (NFC), one wave dash for its variants, one
    ellipsis for a row of dots. No other character changes, so two texts with the same fold are the same word
    with the same sound."""
    plain = []
    for char in text:
        form = unicodedata.decomposition(char).split()
        plain.append(chr(int(form[1], 16)) if form and form[0] in WIDTHS else char)
    return DOTS.sub("…", unicodedata.normalize("NFC", "".join(plain)).replace("~", "〜"))


def silent(text) -> bool:
    """Whether `text` is brackets and quotation marks alone."""
    return bool(text) and all(unicodedata.category(char) in SILENT or char in QUOTES for char in fold(text))


def checked(table, tokens, pad) -> dict:
    """`table`, or ValueError if one of its mappings changes the word or its sound: a token may become PAD if it
    is `silent`, and another token if the two have the same `fold`. `tokens` are the bytes of the thinker's tokens
    by id and `pad` is the id of PAD."""
    for old, (kind, new) in table["c1"].items():
        text = tokens[int(old)].decode()
        fine = (
            (new == pad and silent(text))
            if kind == "PAD"
            else kind == "curly" and fold(tokens[new].decode()) == fold(text)
        )
        if not fine:
            raise ValueError(f"token {old} ({text!r}) may not become {new} as {kind}: another word or another sound")
    return table


def build(tokens, counts, pad) -> dict:
    """The table for the thinker's tokens `tokens` (their bytes by id) from `counts`, how often the talker read
    each id in its training data. A token that it never read becomes PAD if it is `silent`, or else the token it
    read most often among those with the same `fold`; a token without such a twin, or whose bytes are not a text
    of their own, stays as it is."""
    texts = {}
    for number, raw in tokens.items():
        try:
            texts[number] = raw.decode()
        except UnicodeDecodeError:
            continue
    read = {}
    for number in sorted(texts, key=lambda number: (-counts.get(number, 0), number)):
        if counts.get(number, 0):
            read.setdefault(fold(texts[number]), number)
    c1 = {}
    for number, text in sorted(texts.items()):
        if counts.get(number, 0) or not text:
            continue
        if silent(text):
            c1[number] = ["PAD", pad]
        elif fold(text) in read:
            c1[number] = ["curly", read[fold(text)]]
    return checked({"c1": c1, "space": {}, "punct": []}, tokens, pad)


def rows(table, count) -> list[int]:
    """The hook `canon` of `saplex.model.talker`: for each of the `count` rows of the embedding table the id that
    the talker reads in its place."""
    c1 = {int(old): new for old, (_, new) in table["c1"].items()}
    return [c1.get(number, number) for number in range(count)]
