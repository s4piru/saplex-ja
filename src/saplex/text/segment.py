"""Morphemes, bunsetsu starts and candidate group boundaries (design-plan 4.3.2, docs/spec/02-stream-format.md)."""

from dataclasses import dataclass

from fugashi import Tagger

CONTENT = {"名詞", "代名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接続詞", "感動詞"}
UNSPOKEN = {"補助記号", "記号", "空白"}  # punctuation, symbols, blanks
TAGGER = Tagger()


@dataclass(frozen=True)
class Morph:
    surface: str
    start: int  # char offsets in the analysed text
    end: int
    pos: str  # UniDic part of speech, four levels: "動詞,非自立可能,*,*"
    reading: str  # katakana as pronounced; the surface if the dictionary has no entry; "" if unspoken


def analyse(text) -> list[Morph]:
    """The morphemes of `text`, in order."""
    morphs, end = [], 0
    for word in TAGGER(text):
        start = text.index(word.surface, end)  # the tagger drops half-width blanks
        end = start + len(word.surface)
        reading = "" if word.feature.pos1 in UNSPOKEN else word.feature.pron or word.surface
        morphs.append(Morph(word.surface, start, end, word.pos, reading))
    return morphs


def bunsetsu_starts(morphs) -> set[int]:
    """Char offsets at which a bunsetsu starts: a content word or a prefix, with the exceptions of 4.3.2."""
    starts, before, te = set(), None, False
    for m in morphs:
        pos, sub = m.pos.split(",")[:2]
        if before is None or pos == "接頭辞":
            starts.add(m.start)
        elif (
            pos in CONTENT
            and before != "接頭辞"  # a word right after a prefix
            and not pos == before == "名詞"  # compound noun
            # dependent verb or adjective after て or で (-te iru, -te miru, -te hoshii) or right after a verb,
            # adjective or auxiliary (nomi-sugiru, kuraku suru); after another particle it starts a unit (mi ni iku)
            and not (sub == "非自立可能" and (te or before in ("動詞", "形容詞", "助動詞")))
        ):
            starts.add(m.start)
        before, te = pos, sub == "接続助詞" and m.surface in ("て", "で")
    return starts


def candidates(token_spans, morphs) -> dict[int, int]:
    """Candidate group boundaries {token index: tier} for (start, end) char spans of the tokens: tier 1 where a
    token starts a bunsetsu, tier 2 where it starts another spoken morpheme. A boundary inside a token is dropped."""
    bunsetsu = bunsetsu_starts(morphs)
    spoken = {m.start for m in morphs if m.reading}
    cand = {}
    for i in range(1, len(token_spans)):
        start = token_spans[i][0]
        if start in spoken and start >= token_spans[i - 1][1]:  # not the rest of a character the token before began
            cand[i] = 1 if start in bunsetsu else 2
    return cand
