"""The onset of every token of an utterance, from the times of its words.

The text and its sound meet on one axis, the morae of the reading. `units` cuts the text into the pieces that have
a place of their own on it; a word of the aligner lies on it by the characters it spells (of the text, or of the
reading if the aligner was given the reading); a token starts where its piece starts. Inside a word the time runs
evenly over its morae.
"""

import re
from itertools import accumulate

from saplex.datagen.readings import katakana, spans
from saplex.datagen.schema import TokenTiming
from saplex.text.kana import count_morae
from saplex.text.segment import analyse, bunsetsu_starts, candidates

FRAME = 0.08  # s
PAUSE = 0.6  # s without a word: a real silence for the planner (docs/spec/02-stream-format.md, "Group planning")


def char_spans(prefixes) -> list[tuple[int, int]]:
    """The (start, end) characters of every token of a text. `prefixes[k]` is what the tokens up to token k decode
    to: a token that ends inside a character leaves U+FFFD at the end, and that character belongs to it and to
    every token up to the one that completes it."""
    found, before = [], ""
    for prefix in prefixes:
        whole = prefix.rstrip("�")
        found.append((len(before), len(whole) + (whole != prefix)))
        before = whole
    return found


def pieces(surface, reading) -> list[tuple[int, int, int]]:
    """(start, end, morae) of the parts of a morpheme that have an onset of their own: each kana at its two ends
    that the reading spells out (a small kana stays with the kana before it), and what is between them as one
    part (食 of 食べる, は read ワ, 一人 read ヒトリ)."""
    same = [katakana(c) for c in surface]
    head = 0
    while head < min(len(same), len(reading)) and same[head] == reading[head]:
        head += 1
    tail = 0
    while tail < min(len(same), len(reading)) - head and same[-1 - tail] == reading[-1 - tail]:
        tail += 1
    middle = len(surface) - head - tail
    parts = [(k, k + 1, count_morae(same[k])) for k in range(head)]
    if middle or len(reading) > head + tail:
        parts.append((head, head + middle, count_morae(reading[head : len(reading) - tail])))
    parts += [(k, k + 1, count_morae(same[k])) for k in range(head + middle, len(surface))]
    joined = []
    for start, end, morae in parts:
        if joined and not morae:
            joined[-1] = (joined[-1][0], end, joined[-1][2])
        else:
            joined.append((start, end, morae))
    return joined


def units(display, reading) -> list[tuple[int, int, int, int]]:
    """The pieces of `display` that have an onset of their own, as (start, end, first mora, mora after the last).

    A span whose reading the script fixed (a number with its counter, a name) is one piece with the morae that
    `reading` gives it; if `reading` is not the dictionary's outside these spans, they keep the dictionary's.
    """
    morphs = [m for m in analyse(display) if m.reading]
    fixed = spans(display)

    def span_of(m):
        return next((span for span in fixed if span[0] <= m.start and m.end <= span[1]), None)

    pattern, seen = "", set()
    for m in morphs:
        span = span_of(m)
        if span is None:
            pattern += re.escape(katakana(m.reading))
        elif span not in seen:
            seen.add(span)
            pattern += "(.+?)"
    match = re.fullmatch(pattern, katakana(reading))
    said = dict(zip(sorted(seen), match.groups() if match else [span[2] for span in sorted(seen)], strict=True))
    found = []
    for m in morphs:
        span = span_of(m)
        if span is None:
            found += [(m.start + start, m.start + end, morae) for start, end, morae in pieces(m.surface, m.reading)]
        elif span in said:
            found.append((span[0], span[1], count_morae(said.pop(span))))
    ends = list(accumulate(morae for _, _, morae in found))
    return [(start, end, last - morae, last) for (start, end, morae), last in zip(found, ends, strict=True)]


def phrased(display, reading) -> str:
    """`reading` with a comma before every bunsetsu of `display` but the first: the text of the second hearing.
    The aligner cuts kana without a break into words that run from one bunsetsu into the next."""
    parts, heads = units(display, reading), bunsetsu_starts(analyse(display))
    first = [at for at, kana in enumerate(reading) if count_morae(kana)]  # where each mora starts
    cuts = {first[mora] for start, _, mora, _ in parts[1:] if start in heads and mora < len(first)}
    return "".join("、" * (at in cuts) + kana for at, kana in enumerate(reading))


def place(display, reading, parts, words, kana) -> list[tuple[float, float, float, float]]:
    """(first mora, mora after the last, start_s, end_s) of the words that the text goes on with, in their order.
    The words spell `display`, or `reading` if `kana`. A word that is not found is left out."""
    text, cursor, placed = katakana(reading) if kana else display, 0, []
    for word, start, end in words:
        at = text.find(katakana(word) if kana else word, cursor)
        if at < 0:
            continue
        cursor = at + len(word)
        first, last = (
            (count_morae(text[:at]), count_morae(text[:cursor]))
            if kana
            else (mora_at(parts, at), mora_at(parts, cursor))
        )
        placed.append((first, last, start, end))
    return placed


def mora_at(parts, char) -> float:
    """The place on the axis of the morae of the character offset `char` of the text: inside a piece the
    characters share its morae evenly, an unspoken character is where the next piece starts."""
    for start, end, first, last in parts:
        if char < end:
            return first + max(0, char - start) / (end - start) * (last - first)
    return parts[-1][3] if parts else 0


def clock(placed, mora, ended=False) -> float:
    """The time of the place `mora`: inside a word the time runs evenly over its morae, between two words it is
    the start of the next one, or the end of the one before if `ended`."""
    before = 0.0
    for first, last, start, end in placed:
        if mora < last:
            if mora > first:
                return start + (mora - first) / (last - first) * (end - start)
            return before if ended else start
        before = end
    return before


def token_onsets(display, reading, token_spans, words, kana=False) -> TokenTiming:
    """The onset of every token of an utterance and the candidates for the start of a group.

    `token_spans` are the (start, end) characters of the tokens in `display`, `words` the `(word, start_s, end_s)`
    of an aligner for `display`, or for `reading` in kana if `kana`. A token starts with the piece of `units` in
    which its first character lies, so the tokens of one character, and of a word whose reading cannot be
    divided, share one onset. A token without a spoken character starts where the word before it ends. `pauses`
    are the tokens that start a word PAUSE or more after the end of the word before.
    `confidence` is the share of the morae of the utterance that lie in a word that was found.
    """
    parts = units(display, reading)
    placed = place(display, reading, parts, words, kana)
    morae = parts[-1][3] if parts else 0
    onsets, pauses = [], []
    for k, (start, end) in enumerate(token_spans):
        part = next((part for part in parts if start < part[1]), None)
        mora = part[2] if part else morae
        spoken = part is not None and end > part[0]
        onsets.append(clock(placed, mora, ended=not spoken))
        if k and spoken and onsets[-1] - clock(placed, mora, ended=True) >= PAUSE - 1e-6:
            pauses.append(k)
    found = candidates(token_spans, analyse(display))
    return TokenTiming(
        [round(onset, 4) for onset in accumulate(onsets, max)],
        [k for k, tier in found.items() if tier == 1],
        [k for k, tier in found.items() if tier == 2],
        pauses,
        sum(last - first for first, last, _, _ in placed) / morae if morae else 0.0,
    )


def agreement(pairs) -> float:
    """The share of the heads of groups (the first token and every bunsetsu start) whose onsets in the two
    timings of a pair are at most one frame apart; `pairs` are the two timings of each utterance."""
    close = [abs(a.onset_s[k] - b.onset_s[k]) <= FRAME + 1e-6 for a, b in pairs for k in (0, *a.bunsetsu_starts)]
    return sum(close) / len(close)
