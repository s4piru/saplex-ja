"""The one entry point of fdb-ja, `run(system, item)`, what a system gives back, the checks before and after a run:
every pin of `CONFIG` filled (`ready`), an output for every item (`complete`), what a listener hears of an output
(`timeline`), and the closed loop of multi_qa, which places each question as the model answers (`Loop`). Nothing
here scores."""

from collections.abc import Callable
from typing import TypedDict

import numpy as np

from saplex.eval.fdb import CONFIG


class Output(TypedDict):
    """What a system gives for an item. `audio`: the chunks it sent, one after the other, mono at CONFIG["rate"];
    `times`: the second on the input's clock (0 is the input's first sample) at which each chunk began, as sent by a
    model that runs frame by frame or as received from a remote one, never decreasing; `lengths`: the samples of each
    chunk; `fed`: the seconds of input it was given; `text`: its own text if it gives one, else None. Of a multi_qa
    item also `starts`: the second at which the closed loop began each question (`Loop`)."""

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
    go back or start before the input, or less input given than the item has; of a multi_qa item, not one start a
    question, starts that go back, or an input that ends before multi_qa.after s behind the last question. Empty if
    nothing."""
    times, lengths, rate = output["times"], output["lengths"], CONFIG["rate"]
    found = {
        "times and lengths differ in number": len(times) != len(lengths),
        "the lengths do not add up to the audio": sum(lengths) != len(output["audio"]),
        "a time goes back or is before the input": any(b < a for a, b in zip([0.0, *times], times, strict=False)),
        f"fed {output['fed']} s of {item['seconds']} s": output["fed"] < item["seconds"],
    }
    if "sizes" in item:
        starts, rules = output.get("starts", []), CONFIG["scenarios"]["multi_qa"]
        ends = [start + size / rate for start, size in zip(starts, item["sizes"], strict=False)]
        found["not one start a question"] = len(starts) != len(item["sizes"])
        found["a question starts before the one before ends"] = any(
            b < a for a, b in zip(ends, starts[1:], strict=False)
        )
        found["less than multi_qa.after s behind the last question"] = bool(ends) and output["fed"] < round(
            ends[-1] + rules["after"], 6
        )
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


def noise() -> np.ndarray:
    """The room tone under every input (`mixed`): noise.seconds of pink noise, its RMS at noise.dbfs, in 16 bits,
    drawn from noise.seed by numpy's legacy generator, whose stream never changes. No recording: made in code, once,
    and stored with the set, so that every system reads the same bytes."""
    rules = CONFIG["noise"]
    if rules["colour"] != "pink":
        raise ValueError(f"no room tone of colour {rules['colour']}")
    length = round(rules["seconds"] * CONFIG["rate"])
    spectrum = np.fft.rfft(np.random.RandomState(rules["seed"]).standard_normal(length))
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))  # power falling as 1/f
    pink = np.fft.irfft(spectrum, length)
    pink *= 10 ** (rules["dbfs"] / 20) / np.sqrt(np.mean(pink**2))
    return np.rint(pink * 32768).astype("<i2")


def mixed(audio, track, at=0) -> np.ndarray:
    """`audio` (floats, from the sample `at` of an input) with the room tone `track` (`noise`, again from its start
    once it ends) under it, as the 16 bits that a system reads, in floats."""
    tone = track[(at + np.arange(len(audio))) % len(track)].astype(np.float64)
    total = np.rint(np.asarray(audio, np.float64) * 32768) + tone
    return (np.clip(total, -32768, 32767) / 32768).astype(np.float32)


class Loop:
    """The closed loop of a multi_qa item (scenarios.multi_qa), the same for every system: what the input is and when
    each question starts, from what a listener hears of the model. The questions are `clips` (floats, at the rate);
    the room tone `track` (`noise`) runs under the whole input. The first question starts at `lead` s; once a
    question has ended, the next starts when the model, having spoken (loop.spoken s of windows of loop.window s at
    loop.dbfs RMS or louder since that end), has been silent for `silence` s; or `wait` s after the question's end if
    it has not spoken; and at the latest `most` s after it. The input ends `after` s behind the last question.

    `heard(at, chunk)`: a chunk of the model's audio that the listener hears from the sample `at`, or from the end of
    the chunk before if that is later (`timeline`). `advance(now)`: judge what is heard up to the sample `now` and
    start the next question if it is due. `input(at, size)`: the input from `at` as every system reads it. `length`:
    the input's length once the last question has started, else None. `starts`: the sample at which each question
    started."""

    def __init__(self, clips, track):
        rate, self.rules = CONFIG["rate"], CONFIG["scenarios"]["multi_qa"]
        self.clips = [np.asarray(clip, np.float32) for clip in clips]
        self.track, self.window = track, round(CONFIG["loop"]["window"] * rate)
        self.loud, self.least = 10 ** (CONFIG["loop"]["dbfs"] / 20), round(CONFIG["loop"]["spoken"] * rate)
        self.starts = [round(self.rules["lead"] * rate)]
        self.buffer = np.zeros(0, np.float32)  # what is heard from the sample `judged` on
        self.queued = self.judged = 0  # the end of what is heard, and of what is judged
        self.spoken = self.last = 0  # loud windows since the question's end, and the end of the last one

    def seconds(self, key) -> int:
        return round(self.rules[key] * CONFIG["rate"])

    def end(self) -> int:
        return self.starts[-1] + len(self.clips[len(self.starts) - 1])

    @property
    def length(self) -> int | None:
        return self.end() + self.seconds("after") if len(self.starts) == len(self.clips) else None

    def heard(self, at, chunk) -> None:
        at, chunk = max(at, self.queued), np.asarray(chunk, np.float32)
        chunk, at = chunk[max(0, self.judged - at) :], max(at, self.judged)
        need = at + len(chunk) - self.judged
        if need > len(self.buffer):
            self.buffer = np.concatenate([self.buffer, np.zeros(need - len(self.buffer), np.float32)])
        self.buffer[at - self.judged : need] = chunk
        self.queued = max(self.queued, at + len(chunk))

    def advance(self, now) -> None:
        while self.judged + self.window <= now:
            piece = self.buffer[: self.window].astype(np.float64)
            if self.judged >= self.end() and np.sqrt(np.sum(piece**2) / self.window) >= self.loud:
                self.spoken, self.last = self.spoken + 1, self.judged + self.window
            self.buffer, self.judged = self.buffer[self.window :], self.judged + self.window
        if self.length is not None or now < self.end():
            return
        spoke = self.spoken * self.window >= self.least
        due = now >= self.end() + self.seconds("wait" if not spoke else "most")
        if spoke and now - self.last >= self.seconds("silence") or due:
            self.starts.append(now)
            self.spoken = 0

    def input(self, at, size) -> np.ndarray:
        audio = np.zeros(size, np.float32)
        for start, clip in zip(self.starts, self.clips, strict=False):
            low, high = max(at, start), min(at + size, start + len(clip))
            if low < high:
                audio[low - at : high - at] = clip[low - start : high - start]
        return mixed(audio, self.track, at)
