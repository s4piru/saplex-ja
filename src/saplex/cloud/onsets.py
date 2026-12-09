"""Token onsets on real clips (task M1-05): the aligner hears every reply twice, for its text and for its reading,
and the two timings of the heads of groups are compared (docs/spec/03-data-pipeline.md, "Alignment and token
onsets")."""

import statistics
from pathlib import Path

from saplex.align.aligner import align
from saplex.align.mapping import FRAME, agreement, char_spans, phrased, token_onsets
from saplex.cloud import volume
from saplex.cloud.japanese import share, table
from saplex.cloud.tts_bakeoff import halving
from saplex.datagen import tts
from saplex.datagen.readings import hiragana


def second(out, deadline, aligner, tok, clips, batch, read) -> list[dict]:
    """For each of `clips` (`file` below `out`, read with `read(path)`, `display`, `reading` and `ids`, the tokens
    of the thinker that spell `display`): `kana`, the words of the aligner for the reading in hiragana with a
    comma between two bunsetsu, and `spans`, the characters of every token."""
    rows = []
    for start in range(0, len(clips), batch):
        volume.check_deadline(deadline)
        part = clips[start : start + batch]
        audio = [(read(Path(out, clip["file"])), tts.RATE) for clip in part]
        texts = [hiragana(phrased(clip["display"], clip["reading"])) for clip in part]

        def hear(at, size, audio=audio, texts=texts):
            return align(aligner, audio[at : at + size], texts[at : at + size])

        heard = halving(hear, 0, len(part))
        for clip, words in zip(part, heard, strict=True):  # a batch out of GPU memory: its halves
            prefixes = [tok.decode(clip["ids"][: k + 1]) for k in range(len(clip["ids"]))]
            if prefixes[-1] != clip["display"]:
                raise RuntimeError(f"the tokens of {clip['file']} spell {prefixes[-1]!r}, not {clip['display']!r}")
            rows.append({"file": clip["file"], "kana": [list(word) for word in words], "spans": char_spans(prefixes)})
    return rows


def timings(rows, found, heard, seen) -> list[tuple]:
    """The two timings of every reply that passes its gate: by the words of its text (`heard`, the rows of
    `tts_bakeoff.recognize`) and by the words of its reading (`seen`, the rows of `second`). `rows` are the
    replies and `found` the numbers of their clips (`tts_bakeoff.tabulate`)."""
    by_id, words, kana = (
        {row[key]: row for row in group} for key, group in (("id", rows), ("file", heard), ("file", seen))
    )
    pairs = []
    for clip in found:
        if clip["passes"] and clip["file"] in kana:
            row, spans = by_id[clip["row"]], [tuple(span) for span in kana[clip["file"]]["spans"]]
            both = (words[clip["file"]]["words"], False), (kana[clip["file"]]["kana"], True)
            pairs.append(tuple(token_onsets(row["display"], row["reading"], spans, *one) for one in both))
    return pairs


def render(found, pairs) -> str:
    """The table of the report for the clips `found` and the timings `pairs` of those that pass."""
    heads = [abs(a.onset_s[k] - b.onset_s[k]) for a, b in pairs for k in (0, *a.bunsetsu_starts)]
    every = [abs(x - y) for a, b in pairs for x, y in zip(a.onset_s, b.onset_s, strict=True)]
    shared = sum(x == y for a, _ in pairs for x, y in zip(a.onset_s, a.onset_s[1:], strict=False))
    ordered = sorted(heads)
    numbers = [
        ["Clips, and those that pass the gate of the agent", f"{len(found)}, {len(pairs)}"],
        ["Tokens, and heads of groups (first token, bunsetsu starts)", f"{len(every)}, {len(heads)}"],
        ["Heads of groups within one frame (`agreement`)", f"{100 * agreement(pairs):.1f}%"],
        ["Heads of groups at the same time", share(sum(gap < 1e-6 for gap in heads), len(heads))],
        ["Heads of groups: median and 95th percentile of the difference, s"]
        + [f"{statistics.median(heads):.3f}, {ordered[int(0.95 * len(ordered))]:.3f}"],
        ["All tokens within one frame", share(sum(gap <= FRAME + 1e-6 for gap in every), len(every))],
        ["Tokens with the onset of the token before, by the text", share(shared, len(every))],
        ["Replies with a confidence below 1: by the text, by the reading"]
        + [", ".join(str(sum(pair[k].confidence < 1 for pair in pairs)) for k in (0, 1))],
    ]
    return table(["Of the two timings", ""], numbers)
