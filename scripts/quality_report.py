"""The report of the quality gates (task M1-09) for a run of `scripts/tts_bakeoff.py::records`:

    modal volume get saplex-runs <task>/<run id>/records.json records.json
    python scripts/quality_report.py records.json [<records.json of another run of the set> ...]

It prints the tables of `docs/reports/M1-09-quality.md`: the utterances that their gates rejected, by kind and by
voice, what the gates found, the records, and the time and the list price of an accepted utterance. Several runs
are one set: their numbers are added, and the gates of the set are judged over all of them.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from saplex.cloud.japanese import share, table
from saplex.datagen.manifest import Entry
from saplex.datagen.quality import JUDGED, KINDS, SLICE, TRIES, check_set, rates
from saplex.datagen.schema import SPLITS


def merge(results) -> dict:
    """What the fourth jobs of the runs of one set returned, as one result: the lists joined, the numbers added,
    and the gates of the set judged again over all of it."""
    joined = {name: [one for result in results for one in result[name]] for name in ("rows", "items", "frames")}
    joined["manifest"] = [one for result in results for one in result.get("manifest", [])]
    joined["dropped"] = {name: found for result in results for name, found in result["dropped"].items()}
    joined["late"] = [sum(result["late"][k] for result in results) for k in (0, 1)]
    joined["spent"] = [sum(result["spent"][0] for result in results), results[0]["spent"][1]]
    entries = [Entry(name, split, voice, name, None) for name, split, voice in joined["manifest"]]
    lost = [(kind, voice, bool(tries[-1])) for _, kind, voice, tries in joined["items"]]
    return joined | {"set": check_set(joined["late"], entries, lost)}


def render(result) -> str:
    """The tables for what the fourth job of a run returned (`records.json`). An utterance is rejected if its
    last try has a finding; a voice is listed if more than SLICE of its utterances are rejected."""
    items = result["items"]
    lost = rates([(kind, voice, bool(tries[-1])) for _, kind, voice, tries in items])
    users = [sum(one[k] for name, one in lost.items() if name[0] == "u" and name[1:].isdigit()) for k in (0, 1)]
    first = sum(bool(tries[0]) for *_, tries in items)
    names = ["all", "ordinary", *KINDS.values(), "a000"]
    slices = [[name, *lost.get(name, [0, 0])] for name in names] + [["the user voices", *users]]
    slices += [[name, *one] for name, one in sorted(lost.items()) if name not in names and one[0] > SLICE * one[1]]
    rejected = [[name, count, share(bad, count) if count else "-"] for name, bad, count in slices]
    found = Counter(problem for *_, tries in items for attempt in tries for problem in attempt)
    made = sum(len(tries) for *_, tries in items)
    kept, planned = (sum(row[k] for row in result["rows"]) for k in (1, 2))
    behind, tokens = result["late"]
    seconds, usd = result["spent"]
    accepted = lost["all"][1] - lost["all"][0]
    numbers = [
        ["Utterances, and clips made in up to " + str(TRIES) + " tries", f"{len(items)}, {made}"],
        ["Utterances whose first clip has a finding", share(first, len(items))],
        ["Dialogues, records, records dropped by their gates"]
        + [f"{len(result['rows'])}, {len(result['frames'])}, {len(result['dropped'])}"],
        ["Exchanges in the records, of those of the scripts", share(kept, planned)],
        ["Tokens more than one frame late", share(behind, tokens) if tokens else "-"],
        ["Records in train, dev, sealed"]
        + [", ".join(str(sum(split == name for _, split, _ in result.get("manifest", []))) for name in SPLITS)],
        ["Gates of the set that fail", "; ".join(result["set"]) or "none"],
        [
            "Seconds and list price of an accepted utterance",
            f"{seconds / accepted:.1f} s, ${seconds * usd / accepted:.4f}",
        ],
    ]
    return "\n".join(
        [
            table([f"Rejected (a slice under {JUDGED} is not judged)", "Utterances", "Rejected"], rejected),
            table(["Finding, over all clips", "Clips"], [[problem, count] for problem, count in found.most_common()]),
            table(["Of the run", ""], numbers),
        ]
    )


if __name__ == "__main__":
    print(render(merge([json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]])))
