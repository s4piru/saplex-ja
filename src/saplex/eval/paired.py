"""Paired comparisons of two runs over the same items (docs/spec/06-evaluation.md, "Plans"): the rows of
`saplex.eval.outcomes`, matched by the id of the item and the turn.

    python -m saplex.eval.paired first/result.json second/result.json [--runs 0,1]
"""

import argparse
import json
import math
import random
from pathlib import Path

from saplex.eval import scoring
from saplex.text.cer import edit_distance, normalize

RESAMPLES = 2000  # of the bootstrap
KEYS = ("id", "turn", "text", "type", "distance", "reply", "said", "heard", "script")  # of a row: no outcome
SPLITS = (None, "turn", "type", "distance")  # all pairs, then the pairs by each of these keys


def mcnemar(first, second) -> dict:
    """The exact test of McNemar for the paired outcomes `first` and `second`, True or False: the pairs in which
    the first alone and the second alone is True, and `p`, the two-sided probability of a split at least as
    uneven if either were as likely (1 without such pairs)."""
    one = sum(a and not b for a, b in zip(first, second, strict=True))
    other = sum(b and not a for a, b in zip(first, second, strict=True))
    tail = sum(math.comb(one + other, k) for k in range(min(one, other) + 1))
    return {"only_first": one, "only_second": other, "p": min(1.0, 2 * tail / 2 ** (one + other))}


def rate(values) -> float:
    return sum(values) / len(values)


def median(values) -> float:
    return scoring.quantile(values, 0.5)


def interval(groups, measure, seed=0, resamples=RESAMPLES) -> tuple[float, float]:
    """The 95% interval of `measure` of the second values less `measure` of the first ones, by a paired bootstrap:
    `groups` are the pairs of each item, a first and a second value, and the items are drawn with replacement
    `resamples` times, each with all its pairs (the turns of a conversation are not independent)."""
    chance, found = random.Random(seed), []
    for _ in range(resamples):
        drawn = [pair for group in chance.choices(groups, k=len(groups)) for pair in group]
        found.append(measure([b for _, b in drawn]) - measure([a for a, _ in drawn]))
    return scoring.quantile(found, 0.025), scoring.quantile(found, 0.975)


def cer_shift(first, second, groups=None, seed=0, cap=False) -> dict:
    """The character error rate of `second` less that of `first`, two transcripts of the same clips: each is the
    (reference, hypothesis) of every clip, in one order. `first` and `second` (the errors of all clips over their
    reference characters), `diff`, and its 95% interval `low` to `high` by the paired bootstrap of `interval` over
    the clips: the errors of both and the reference characters of a clip are drawn together. With `groups`, an id
    for every clip, the clips of one id are drawn together (the windows of one dialogue are not independent). With
    `cap`, a clip counts at most as many errors as its reference has characters: what an ear writes on and on
    beyond a short reference then weighs no more than a clip of which it heard nothing."""

    def counted(pairs):
        texts = [(normalize(reference), normalize(written)) for reference, written in pairs]
        errors = [(edit_distance(reference, written), len(reference)) for reference, written in texts]
        return [(min(wrong, size), size) for wrong, size in errors] if cap else errors

    def rate(counts):
        return sum(errors for errors, _ in counts) / sum(size for _, size in counts)

    one, other = counted(first), counted(second)
    drawn = {}
    for name, pair in zip(groups or range(len(one)), zip(one, other, strict=True), strict=True):
        drawn.setdefault(name, []).append(pair)
    low, high = interval(list(drawn.values()), rate, seed)
    return {"first": rate(one), "second": rate(other), "diff": rate(other) - rate(one), "low": low, "high": high}


def table(first, second) -> list[dict]:
    """The paired table of the rows `first` and `second` of two runs, matched by id and turn. For every outcome
    that both have, over the pairs in which neither is None: `first` and `second`, its rate if it is True or
    False and its median if it is a number, their difference `diff` (second less first) with its 95% interval
    `low` to `high` (`interval`), and for a rate the test of `mcnemar` over the items: an item counts for the run
    that has more of its pairs True (with one pair an item, the usual test). First over all pairs, then by turn,
    by type and by distance (`by` and `value`) where the rows have more than one."""
    theirs = {(row["id"], row.get("turn")): row for row in second}
    pairs = [(row, theirs[row["id"], row.get("turn")]) for row in first if (row["id"], row.get("turn")) in theirs]
    out = []
    for by in SPLITS:
        values = sorted({a[by] for a, _ in pairs if by in a}) if by else [None]
        for value in values if by is None or len(values) > 1 else []:
            part = [(a, b) for a, b in pairs if by is None or a.get(by) == value]
            for name in dict.fromkeys(key for a, _ in part for key in a if key not in KEYS):
                have = [(a["id"], a[name], b[name]) for a, b in part if None not in (a.get(name), b.get(name))]
                if not have:
                    continue
                groups = {}
                for item, a, b in have:
                    groups.setdefault(item, []).append((a, b))
                yes = all(isinstance(one, bool) for _, a, b in have for one in (a, b))
                measure = rate if yes else median
                a, b = measure([a for _, a, _ in have]), measure([b for _, _, b in have])
                low, high = interval(list(groups.values()), measure)
                row = {"outcome": name, "by": by, "value": value, "pairs": len(have), "first": a, "second": b}
                row |= {"diff": b - a, "low": low, "high": high}
                sums = [(sum(a for a, _ in group), sum(b for _, b in group)) for group in groups.values()]
                out.append(row | (mcnemar([a > b for a, b in sums], [b > a for a, b in sums]) if yes else {}))
    return out


def runs(result) -> list[dict]:
    """The runs of a result of `saplex.eval.plan.main`, or the sets of one of `saplex.eval.native.run`, which have
    no `how`: a row of facts of theirs is the turn of its last reply, the clip that the check names."""
    if "runs" in result:
        return result["runs"]
    for row in (row for one in result["sets"] for row in one["rows"] if "said" in row):
        row.setdefault("turn", len(row["said"]) - 1)
    return result["sets"]


def matched(first, second, picked=None) -> list[tuple[dict, dict]]:
    """The runs of two results (`runs`) to compare: with `picked`, the run of that number of the
    first and of the second; else every two runs of one name with the same `how` in two results, and every two
    runs of one name in one result (`first is second`: the same items under two settings)."""
    if picked:
        return [(runs(first)[picked[0]], runs(second)[picked[1]])]
    return [
        (a, b)
        for i, a in enumerate(runs(first))
        for j, b in enumerate(runs(second))
        if a["name"] == b["name"] and (i < j if first is second else a.get("how", {}) == b.get("how", {}))
    ]


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="The paired table of the runs of two result.json files.")
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--runs", help="the number of the run in the first and in the second file, as 0,1")
    args = parser.parse_args(args)
    first = json.loads(Path(args.first).read_text(encoding="utf-8"))
    second = first if args.second == args.first else json.loads(Path(args.second).read_text(encoding="utf-8"))
    found = matched(first, second, [int(number) for number in args.runs.split(",")] if args.runs else None)
    if not found:
        raise SystemExit("no two runs of one name and the same settings: name them with --runs")
    for a, b in found:
        rows = table(a["rows"], b["rows"])
        if not rows:
            raise SystemExit(f"{a['name']} and {b['name']} share no item")
        print(f"{a['name']} {json.dumps(a.get('how', {}))} against {b['name']} {json.dumps(b.get('how', {}))}")
        print("outcome by pairs first second diff [low, high] only_first only_second p")
        for row in rows:
            by = "all" if row["by"] is None else f"{row['by']}={row['value']}"
            line = f"{row['outcome']} {by} {row['pairs']} {row['first']:.3f} {row['second']:.3f} {row['diff']:+.3f}"
            line += f" [{row['low']:+.3f}, {row['high']:+.3f}]"
            print(line + (f" {row['only_first']} {row['only_second']} {row['p']:.4f}" if "p" in row else ""))


if __name__ == "__main__":
    main()
