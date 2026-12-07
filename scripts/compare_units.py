"""Placement units on real timings (task M1-06, docs/reports/M1-06-units.md): the planner on the replies of a run
of `scripts/tts_bakeoff.py::onsets`, with three sets of places where a group may start.

Usage:  python scripts/compare_units.py <text run> <onsets run>
        <text run> holds `scripts/` and `readings.jsonl` (modal volume get saplex-runs M1-02/<run id>),
        <onsets run> holds `synthesis.json`, `recognition.json` and `alignment.json`
        (modal volume get saplex-runs M1-05/<run id>).
"""

import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

from saplex.align.mapping import token_onsets
from saplex.cloud import tts_bakeoff, voice_bank
from saplex.cloud.japanese import share, table
from saplex.datagen.schema import Utterance
from saplex.datagen.streams import Rejection, build_stream
from saplex.stream import Spec

SPEC = Spec.from_first_id()
BANDS = ((0.0, 6.5), (6.5, 7.5), (7.5, 99.0))  # morae a second of a clip, by the aligner
STOPS = set("、。！？…")
HEAD = [
    "Units",
    "Morae a second",
    "Replies (rejected)",
    "Tokens a group",
    "Tokens late by 1 / 2 frames",
    "Advance (median / p90 / p99 / max, frames)",
    "Starts of a unit without a group",
]


def sets(timing, display, spans) -> dict:
    """The timing of a reply with each set of places where a group may start: `bunsetsu` (the plan: a bunsetsu,
    or at a cost another morpheme), `morpheme` (every spoken morpheme alike) and `punctuation` (only behind a
    punctuation mark)."""
    spoken = sorted({*timing.bunsetsu_starts, *timing.morph_starts})
    behind = [k for k in spoken if display[spans[k][0] - 1] in STOPS]
    one = dataclasses.replace(timing, morph_starts=[])
    return {
        "bunsetsu": timing,
        "morpheme": dataclasses.replace(one, bunsetsu_starts=spoken),
        "punctuation": dataclasses.replace(one, bunsetsu_starts=behind),
    }


def tally(built) -> list:
    """The cells of a row of the table behind the first two: `built` holds, for every reply, its timing and what
    `build_stream` returned for it."""
    kept = [(timing, result[3]) for timing, result in built if not isinstance(result, Rejection)]
    reasons = Counter(result.reason for _, result in built if isinstance(result, Rejection))
    offsets = [offset for _, stats in kept for offset in stats["offset"]]
    early = sorted(max(0, -offset) for offset in offsets)
    groups = sum(len(stats["starts"]) for _, stats in kept)
    units = sum(len(timing.bunsetsu_starts) for timing, _ in kept)
    dropped = sum(len(set(timing.bunsetsu_starts) - set(stats["starts"])) for timing, stats in kept)
    rejected = ", ".join(f"{count} {reason}" for reason, count in reasons.items()) or "0"
    if not kept:
        return [f"{len(built)} ({rejected})", "-", "-", "-", "-"]
    return [
        f"{len(built)} ({rejected})",
        f"{len(offsets) / groups:.2f}",
        " / ".join(f"{100 * sum(offset == late for offset in offsets) / len(offsets):.2f}%" for late in (1, 2)),
        " / ".join(str(early[-(-len(early) * p // 100) - 1]) for p in (50, 90, 99)) + f" / {early[-1]}",
        share(dropped, units) if units else "-",
    ]


def compare(replies, clips, heard, seen, cfg) -> str:
    """The table of the report. `replies` are the rows of `voice_bank.lines`, `clips`, `heard` and `seen` what the
    three jobs of the run returned for them, `cfg` the keyword arguments of the planner."""
    by_id, words, spans = (
        {row[key]: row for row in rows} for key, rows in (("id", replies), ("file", heard), ("file", seen))
    )
    rows = [row | {"target": "", "yomi": ""} for row in replies]
    built = {}
    for clip in tts_bakeoff.tabulate(rows, clips, heard):
        if clip["cell"] != "line" or not clip["passes"] or clip["file"] not in spans:
            continue
        row, cut = by_id[clip["row"]], [tuple(span) for span in spans[clip["file"]]["spans"]]
        timing = token_onsets(row["display"], row["reading"], cut, words[clip["file"]]["words"])
        reply = Utterance("agent", row["display"], row["reading"], row["ids"], row["kind"], clip["voice"])
        band = next(band for band in BANDS if band[0] <= clip["rate"] < band[1])
        for name, one in sets(timing, row["display"], cut).items():
            result = build_stream(reply, one, SPEC, cfg)
            for key in ((name, band), (name, None)):
                built.setdefault(key, []).append((one, result))
    lines = []
    for name in ("bunsetsu", "morpheme", "punctuation"):
        lines += [
            [name, f"{low} to {high}", *tally(built[name, (low, high)])]
            for low, high in BANDS
            if (name, (low, high)) in built
        ]
        lines.append([name, "all", *tally(built[name, None])])
    return table(HEAD, lines)


if __name__ == "__main__":
    text, run = Path(sys.argv[1]), Path(sys.argv[2])
    made, heard, seen = (
        json.loads((run / f"{name}.json").read_text("utf-8")) for name in ("synthesis", "recognition", "alignment")
    )
    replies = [row for row in voice_bank.lines(text, 10**9) if row["role"] == "agent"]
    print(compare(replies, made["clips"], heard["rows"], seen["rows"], {}))
