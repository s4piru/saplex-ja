"""The report of the quality gates (task M1-09) for a run of `scripts/tts_bakeoff.py::records`:

    modal volume get saplex-runs <task>/<run id>/records.json records.json
    python scripts/quality_report.py records.json

It prints the tables of `docs/reports/M1-09-quality.md`: the utterances that their gates rejected, by kind and by
voice, what the gates found, the records, and the time and the list price of an accepted utterance.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from saplex.cloud.japanese import share, table
from saplex.datagen.quality import JUDGED, KINDS, TRIES, rates


def render(result) -> str:
    """The tables for what the fourth job of a run returned (`records.json`). An utterance is rejected if its
    last try has a finding; a voice is listed if it has a rejected utterance."""
    items = result["items"]
    lost = rates([(kind, voice, bool(tries[-1])) for _, kind, voice, tries in items])
    users = [sum(one[k] for name, one in lost.items() if name[0] == "u" and name[1:].isdigit()) for k in (0, 1)]
    first = sum(bool(tries[0]) for *_, tries in items)
    names = ["all", "ordinary", *KINDS.values(), "a000"]
    slices = [[name, *lost.get(name, [0, 0])] for name in names] + [["the user voices", *users]]
    slices += [[name, *one] for name, one in sorted(lost.items()) if name not in names and one[0]]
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
    print(render(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
