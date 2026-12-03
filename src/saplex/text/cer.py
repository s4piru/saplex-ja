"""Character error rate of transcripts against their reference sentences."""

import unicodedata


def normalize(text) -> str:
    """`text` as it is compared: NFKC, lower case, then without marks, symbols, punctuation, separators (every
    kind of blank), control characters and format characters."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if (cat := unicodedata.category(c))[0] not in "MSPZ" and cat not in ("Cc", "Cf"))


def edit_distance(ref, hyp) -> int:
    """The fewest insertions, deletions and substitutions of characters that turn `ref` into `hyp`."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        above, row = row, [i]
        for j, h in enumerate(hyp, 1):
            row.append(min(above[j] + 1, row[j - 1] + 1, above[j - 1] + (r != h)))
    return row[-1]


def cer(pairs) -> dict:
    """The character error rate over (reference, hypothesis) pairs, micro-averaged: the edit distances of the
    normalized texts summed, over the summed length of the normalized references.

    Returns both sums with the rate, and two counts over the hypotheses: empty after normalization, and with a
    digit (a number that the reference spells out in kanji or kana counts as an error).
    """
    texts = [(normalize(ref), normalize(hyp)) for ref, hyp in pairs]
    distance = sum(edit_distance(ref, hyp) for ref, hyp in texts)
    reference = sum(len(ref) for ref, _ in texts)
    return {
        "cer": distance / reference,
        "distance": distance,
        "reference_chars": reference,
        "empty": sum(not hyp for _, hyp in texts),
        "with_digits": sum(any(c.isdecimal() for c in hyp) for _, hyp in texts),
    }
