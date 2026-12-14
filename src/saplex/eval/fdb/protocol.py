"""The one entry point of fdb-ja, `run(system, item)`, what a system gives back, and the checks before and after a
run: every pin of `CONFIG` filled (`ready`), an output for every item (`complete`). Nothing here scores."""

from collections.abc import Callable
from typing import TypedDict

import numpy as np

from saplex.eval.fdb import CONFIG


class Output(TypedDict):
    """What a system gives for an item. `audio`: the chunks it sent, one after the other, mono at CONFIG["rate"];
    `times`: the second on the input's clock (0 is the input's first sample) at which each chunk began, as sent by a
    model that runs frame by frame or as received from a remote one, never decreasing; `lengths`: the samples of each
    chunk; `fed`: the seconds of input it was given; `text`: its own text if it gives one, else None."""

    audio: np.ndarray
    times: list[float]
    lengths: list[int]
    fed: float
    text: str | None


System = Callable[[dict], Output]  # an adapter of M7-E3: an item, with its input as `audio`, to its output


def unpinned(config=CONFIG) -> list[str]:
    """The pins of `config` that are still empty, as `name.field`."""
    return [f"{name}.{field}" for name, pin in config["pins"].items() for field, value in pin.items() if not value]


def ready(config=CONFIG) -> None:
    """Raise ValueError unless every model, code and snapshot that a run uses is pinned in `config`."""
    if missing := unpinned(config):
        raise ValueError(f"pin these before a run: {', '.join(missing)}")


def check(item, output) -> list[str]:
    """What is wrong with `output`, a system's output for `item`: chunks that do not add up to its audio, times that
    go back or start before the input, or less input given than the item has. Empty if nothing."""
    times, lengths = output["times"], output["lengths"]
    found = {
        "times and lengths differ in number": len(times) != len(lengths),
        "the lengths do not add up to the audio": sum(lengths) != len(output["audio"]),
        "a time goes back or is before the input": any(b < a for a, b in zip([0.0, *times], times, strict=False)),
        f"fed {output['fed']} s of {item['seconds']} s": output["fed"] < item["seconds"],
    }
    return [problem for problem, there in found.items() if there]


def run(system: System, item) -> Output:
    """The output of `system` for `item`; ValueError if `check` finds anything wrong with it."""
    output = system(item)
    if problems := check(item, output):
        raise ValueError(f"{item['id']}: {'; '.join(problems)}")
    return output


def complete(items, outputs) -> list[str]:
    """What keeps the outputs of one system, `outputs` by item id, from being complete for `items`: an item without
    an output, or an output that `check` faults. Empty when complete."""
    return [
        f"{item['id']}: {problem}"
        for item in items
        for problem in (check(item, outputs[item["id"]]) if item["id"] in outputs else ["no output"])
    ]


def timeline(output, length) -> np.ndarray:
    """`output` as it is heard on the input's clock, `length` samples: each chunk from its time, or from the end of
    the chunk before if that is later (a player queues what comes faster than real time); silence elsewhere, and
    nothing past `length`."""
    audio, at, used = np.zeros(length, np.float32), 0, 0
    for time, size in zip(output["times"], output["lengths"], strict=True):
        at = max(round(time * CONFIG["rate"]), at)
        piece = output["audio"][used : used + size][: max(0, length - at)]
        audio[at : at + len(piece)] = piece
        at, used = at + size, used + size
    return audio
