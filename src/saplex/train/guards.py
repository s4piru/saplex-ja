"""The guards of stage 1b against memorization and shortcuts (docs/spec/04-thinker-training.md, "Guards of stage
1b"): what is read of the dev measure of a pack, when the run stops, and what of a pack is worse than at step 0.

A dev measure (`scripts/train_thinker.py::measured`) has `facts` (by stored set of fact test v2, the numbers and
rows of `saplex.eval.native.facts`), `dev` (`answered`), `loss` (the loss of the answers per token of every
question, under `dev` and under `train`) and `hear` (by set and row, as `heard_sets` gives it with the LoRA of the
thinker off). Plain Python.
"""

import random

from saplex.datagen import fresh
from saplex.eval import paired, scoring

PATIENCE = 2  # checkpoints in a row without a gain on the dev facts, after which the run stops


def answered(replies, rows, seen) -> dict:
    """What the `replies` to the dev questions with the meta `rows` (`saplex.datagen.fresh.meta_of`) show: `right`,
    one value a question, the reply repeats every detail of its question (`fresh.covers`); `swap`, one value a
    question whose frame is also that of training questions (`seen`, their meta) with details that it does not say
    itself, the reply repeats the details of one of these, the answer learned for the frame, which should not come
    out for other audio; and `pairs`, one value a minimal pair with both members here: both are right."""
    right = [fresh.covers(reply, row["details"]) for reply, row in zip(replies, rows, strict=True)]
    learned = {}
    for row in seen:
        if row["frame"]:
            learned.setdefault(row["frame"], []).append(row["details"])
    swap = []
    for reply, row in zip(replies, rows, strict=True):
        if others := [found for found in learned.get(row["frame"], []) if not fresh.covers(row["text"], found)]:
            swap.append(any(fresh.covers(reply, found) for found in others))
    pairs = {}
    for row, one in zip(rows, right, strict=True):
        if row["pair"]:
            pairs.setdefault(row["pair"]["id"], []).append(one)
    return {"right": right, "swap": swap, "pairs": [all(both) for both in pairs.values() if len(both) == 2]}


def score(found) -> int:
    """The facts of dev fact test v2 that the pack with the dev measure `found` has right, over all its sets."""
    return sum(one["right"] for one in found["facts"].values())


def best(scores) -> int:
    """The checkpoint that is kept: the first with the highest of `scores`."""
    return scores.index(max(scores))


def stalled(scores) -> bool:
    """Whether the run stops: the last PATIENCE checkpoints brought no gain over the best before them."""
    return len(scores) - 1 - best(scores) >= PATIENCE


def gap(first, found, seed=0) -> dict:
    """The gap between the loss on unseen and on seen questions (the mean of `dev` less that of `train`) of the
    measure `found` less that of the measure `first` of the same questions, with its 95% interval: the questions
    of each split are drawn with replacement, each with both its losses."""

    def mean(values):
        return sum(values) / len(values)

    def shift(dev, train):
        return mean([b - a for a, b in dev]) - mean([b - a for a, b in train])

    dev, train = (list(zip(first["loss"][name], found["loss"][name], strict=True)) for name in ("dev", "train"))
    chance = random.Random(seed)
    drawn = [
        shift(chance.choices(dev, k=len(dev)), chance.choices(train, k=len(train))) for _ in range(paired.RESAMPLES)
    ]
    low, high = scoring.quantile(drawn, 0.025), scoring.quantile(drawn, 0.975)
    return {"diff": shift(dev, train), "low": low, "high": high}


def worse(first, found, name) -> list[str]:
    """What of the pack with the dev measure `found` is worse than at step 0, whose measure is `first`: `hear`, the
    interval of its error rate on the set `name` less that of the pack it is paired with lies above 0; `swap`,
    that of the rate of its swap test less that of step 0 does (`paired.interval`; never without a question in
    the test); `gap`, that of `gap` does."""
    swaps = [[pair] for pair in zip(first["dev"]["swap"], found["dev"]["swap"], strict=True)]
    low = {
        "hear": found["hear"][name]["clip"]["shift"]["low"],
        "swap": paired.interval(swaps, paired.rate)[0] if swaps else 0.0,
        "gap": gap(first, found)["low"],
    }
    return [one for one, value in low.items() if value > 0]


def numbers(found) -> dict:
    """The numbers of the dev measure `found` without its rows: the facts right and the items of each set, the
    shares of `answered`, the pairs with both right and all pairs, the mean losses, and `hear` as it is."""

    def share(values):
        return sum(values) / len(values) if values else None

    return {
        "facts": {name: [one["right"], len(one["rows"])] for name, one in found["facts"].items()},
        "right": share(found["dev"]["right"]),
        "swap": share(found["dev"]["swap"]),
        "pairs": [sum(found["dev"]["pairs"]), len(found["dev"]["pairs"])],
        "loss": {name: share(values) for name, values in found["loss"].items()},
        "hear": found["hear"],
    }
