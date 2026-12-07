"""What a talker says freely, measured against the stream that it read (docs/spec/05-talker.md, "Evaluation").

Plain numpy and the dictionary (the extra `text`). The audio is that of the agent's channel of one record at
24 kHz, from the first frame of the record on.
"""

import statistics

from saplex.datagen.quality import dbfs
from saplex.text.cer import edit_distance, normalize
from saplex.text.kana import numerals, to_kana
from saplex.train.talker_data import SAMPLES, starts

LOUD = -40.0  # dBFS: a frame above it sounds (a clip of the agent's voice has -30 to -17, silence under -60)
SETS = {"d3b": "dialogues", "d1b": "single turns", "dtalker": "coverage sentences"}  # by the name of a record


def turns(fed, spec, tokens) -> list[dict]:
    """The turns of the agent in the fed stream `fed` that have a word: `start` and `end`, the frame of the SE and
    the frame of the next SE (the first and the last frame of the stream for what lies outside), `first`, the
    frame of the first word piece, and `text`, what the word pieces spell (`tokens`: the bytes of a token)."""
    control = {spec.pad, spec.epad, spec.ss, spec.se, *spec.pause}
    cuts, found = [*starts(fed, spec), len(fed)], []
    for start, end in zip(cuts, cuts[1:], strict=False):
        words = [frame for frame in range(start, end) if fed[frame] not in control]
        if words:
            text = b"".join(tokens[fed[frame]] for frame in words).decode(errors="replace")
            found.append({"start": start, "end": end, "first": words[0], "text": text})
    return found


def numbers(turn, pcm, heard) -> dict:
    """The numbers of one turn of `turns` in the audio `pcm`, of which a recognizer heard the text `heard` between
    the frames of the turn: `kana`, (edit distance, characters of the reference) of the kana of `heard` against
    the kana of the text, both read by the dictionary with digits as the number they write; `delay`, the frames
    from the first word piece to the first frame that sounds, None if no frame of the turn does."""
    want, got = (normalize(to_kana(numerals(text))) for text in (turn["text"], heard))
    frames = range(turn["start"], min(turn["end"], len(pcm) // SAMPLES))
    sound = next((k for k in frames if dbfs(pcm[k * SAMPLES : (k + 1) * SAMPLES]) > LOUD), None)
    delay = None if sound is None else sound - turn["first"]
    return {"kana": (edit_distance(want, got), len(want)), "delay": delay}


def summary(rows) -> dict:
    """The numbers of the turns `rows` (`numbers` with `record`, the name of the record of a turn), for all of
    them and for each set: `turns`, `cer` (micro-averaged kana CER), `silent`, the share of the turns in which
    nothing sounds, and `delay`, the median of the delays."""
    groups = {"all": rows}
    groups |= {name: [row for row in rows if row["record"].startswith(key + "-")] for key, name in SETS.items()}
    found = {}
    for name, group in groups.items():
        delays = [row["delay"] for row in group if row["delay"] is not None]
        if group:
            found[name] = {
                "turns": len(group),
                "cer": sum(row["kana"][0] for row in group) / max(1, sum(row["kana"][1] for row in group)),
                "silent": (len(group) - len(delays)) / len(group),
                "delay": statistics.median(delays) if delays else None,
            }
    return found
