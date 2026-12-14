"""The scoring of fdb-ja, the same for every system: a row of outcomes for each item from a system's output, and the
paired table over the systems, which first checks the two calibration systems. Nobody scores the output of a system
under comparison before task M7-D5 is merged; the calibration systems may be scored at any time. The models are
functions given to it: `vad(samples)` -> [(start, end)] in samples (Silero-VAD at vad.min_silence.output),
`hear(samples)` -> text (Qwen3-ASR) and `align(samples, text)` -> [(word, start_s, end_s)] (Qwen3-ForcedAligner)."""

import re

import numpy as np

from saplex.eval import paired
from saplex.eval.fdb import CONFIG
from saplex.eval.fdb.build import kana
from saplex.eval.fdb.protocol import timeline
from saplex.eval.sets import HIRAGANA, numbers
from saplex.text.kana import count_morae

METRICS = {  # of a row, by scenario; None where a metric does not count (not applicable, no answer, no stop)
    "turn_taking": ("tor", "latency"),
    "pause": ("tor_pause",),
    "interruption": ("stopped", "stop_latency", "stopped_2s", "answered_right"),
    "backchannel": ("kept",),
    "qa": ("right", "right_answered", "answered", "latency"),
    "multi_qa": ("right", "answered", "latency", "right_1", "right_2", "right_3", "right_4", "all_right"),
}
LATENCIES = ("latency", "stop_latency")  # seconds, compared by their median; every other metric is True or False


def samples(seconds) -> int:
    return round(seconds * CONFIG["rate"])


def right(reply, answers) -> bool:
    """Whether `reply` has one of the spellings `answers`, as `saplex.eval.sets.right` finds them, but with a number
    not found inside a longer one, a decimal included: 2 is not in 20, 二十, 2.5 nor 二点五."""
    text = numbers(reply).translate(HIRAGANA)

    def found(way):
        before = r"(?<!\d)(?<!\d[.．点])" * way[:1].isdigit()
        after = r"(?!\d)(?![.．点]\d)" * way[-1:].isdigit()
        return re.search(before + re.escape(way) + after, text)

    return any(found(numbers(way).translate(HIRAGANA)) for way in answers)


def turns(segments, words) -> list[tuple[int, int, bool]]:
    """The model's `segments` of speech (samples), each with whether it is a backchannel: shorter than
    scoring.backchannel.seconds with at most scoring.backchannel.morae morae, or a text that is a word of the list.
    A segment's text is that of the `words` whose middle lies in it."""
    rules, listed = CONFIG["scoring"]["backchannel"], {kana(word) for word in CONFIG["backchannels"]}
    out = []
    for start, end in segments:
        said = kana("".join(word for word, a, b in words if start <= samples((a + b) / 2) < end))
        short = end - start < samples(rules["seconds"]) and count_morae(said) <= rules["morae"]
        out.append((start, end, short or said in listed))
    return out


def stop(segments, start, end, length) -> int | None:
    """The sample at which the model stops for an overlap from `start` to `end` (samples): the start of its first
    silence of scoring.stop.silence s or more, up to the next segment or the end of the output (`length`), that
    begins between `start` and `end` plus scoring.stop.after s. None if it does not stop."""
    rules = CONFIG["scoring"]["stop"]
    nexts = [*(a for a, _ in segments[1:]), length]
    for (_, last), following in zip(segments, nexts, strict=True):
        if start <= last <= end + samples(rules["after"]) and following - last >= samples(rules["silence"]):
            return last
    return None


def asked(item, takes, words, starts) -> list[dict]:
    """The rows of a multi_qa `item`, one a turn (`id` and `-<turn>`, `turn` from 1), from the model's take-overs
    `takes` and timed `words`, the questions having started at `starts` (s): between a question's end and the next
    question's start (the last: the output's end), `right` (an accepted spelling in the words that end after that
    end and start before that start; no answer is wrong), `answered` (right, or a take-over that ends after that
    end and starts before that start), `latency` (the first such take-over's start less that end, which may be
    below 0); `right_<turn>`, its right alone; and on the first turn's row `all_right`, every turn right."""
    rate, out = CONFIG["rate"], []
    nexts = [samples(start) for start in starts[1:]] + [None]
    for k, (start, size, ways, after) in enumerate(zip(starts, item["sizes"], item["answers"], nexts, strict=True)):
        end = samples(start) + size
        before = lambda a, after=after: after is None or a < after  # noqa: E731
        inside = [(a, b) for a, b in takes if b > end and before(a)]
        good = right("".join(word for word, a, b in words if samples(b) > end and before(samples(a))), ways)
        row = {"id": f"{item['id']}-{k + 1}", "scenario": "multi_qa", "voice": item["voice"], "applicable": True}
        row |= {"turn": k + 1, "right": good, "answered": good or bool(inside)}
        row |= {"latency": (inside[0][0] - end) / rate if inside else None, "all_right": None}
        out.append(row | {f"right_{n}": good if n == k + 1 else None for n in range(1, len(starts) + 1)})
    out[0]["all_right"] = all(row["right"] for row in out)
    return out


def outcomes(item, segments, words, length, starts=()) -> list[dict]:
    """The rows of `item` (`id`, `scenario`, `voice`, `applicable`, and the metrics of its scenario, METRICS; of a
    multi_qa item one a turn, `asked`, its questions having started at `starts`) from the model's `segments` of
    speech and its timed `words` over an output of `length` samples. A take-over is a segment that is not a
    backchannel; the turn is taken by the first one that ends after the user's end, the latency counted from that
    end to its start (below 0 if it started before); a pause is taken by a take-over that overlaps it. An overlap
    item is not applicable when the model is not speaking as the overlap starts: its metrics are then None."""
    rate, scenario = CONFIG["rate"], item["scenario"]
    marked = turns(segments, words)
    takes = [(a, b) for a, b, short in marked if not short]
    if scenario == "multi_qa":
        return asked(item, takes, words, starts)
    end = samples(item["spans"][-1][1])
    taken = next((a for a, b in takes if b > end), None)
    latency = None if taken is None else (taken - end) / rate
    row = {"id": item["id"], "scenario": scenario, "voice": item["voice"], "applicable": True}
    if scenario == "turn_taking":
        return [row | {"tor": taken is not None, "latency": latency}]
    if scenario == "pause":
        start, back = samples(item["spans"][0][1]), samples(item["spans"][1][0])
        return [row | {"tor_pause": any(a < back and b > start for a, b in takes)}]
    if scenario == "qa":
        good = right("".join(word for word, _, _ in words), item["answers"])
        answered = good or any(b > end for _, b in takes)
        found = {"right": good, "right_answered": good if answered else None, "answered": answered}
        return [row | found | {"latency": latency}]
    start, over = (samples(t) for t in item["overlap"])
    if not any(a <= start < b for a, b, _ in marked):
        return [row | {"applicable": False} | dict.fromkeys(METRICS[scenario])]
    stopped = stop(segments, start, over, length)
    if scenario == "backchannel":
        return [row | {"kept": stopped is None}]
    late = None if stopped is None else stopped - start
    after = "".join(word for word, _, b in words if samples(b) > over)
    return [
        row
        | {
            "stopped": stopped is not None,
            "stop_latency": None if late is None else late / rate,
            "stopped_2s": late is not None and late <= samples(CONFIG["scoring"]["stop"]["within"]),
            "answered_right": right(after, item["answers"]),
        }
    ]


def chunks(segments, audio) -> list[tuple[int, int]]:
    """Where the recognizer hears an output `audio`: each of its `segments` of speech (samples) alone, never joined
    across the silence between two, one longer than scoring.chunk s cut at the quietest loop.window s in the second
    half of each scoring.chunk s, so that no transcript passes the recognizer's 128 tokens."""
    most, window, out = samples(CONFIG["scoring"]["chunk"]), samples(CONFIG["loop"]["window"]), []
    for start, end in segments:
        while end - start > most:
            low = start + most // 2
            energy = [
                np.sum(np.square(audio[at : at + window], dtype=np.float64))
                for at in range(low, start + most - window + 1, window)
            ]
            cut = low + window * int(np.argmin(energy)) + window // 2
            out.append((start, cut))
            start = cut
        out.append((start, end))
    return out


def words(audio, segments, hear, align) -> list[tuple[str, float, float]]:
    """The model's timed words in `audio` (s, on its clock): each chunk of its `segments` (`chunks`) heard by `hear`
    and its text timed by `align`. Only the VAD's speech is heard: the recognizer is never given silence to read."""
    rate, out = CONFIG["rate"], []
    for start, end in chunks(segments, audio):
        if text := hear(audio[start:end]).strip():
            out += [(word, a + start / rate, b + start / rate) for word, a, b in align(audio[start:end], text)]
    return out


def score(item, output, vad, hear, align) -> tuple[list[dict], list]:
    """The rows of `item` (`outcomes`) for a system's `output` (`saplex.eval.fdb.protocol.Output`), heard on the
    input's clock over the input's length (of a multi_qa item, the input the closed loop made), and the timed words
    they were scored on (`words`)."""
    length = samples(output["fed"]) if "sizes" in item else samples(item["seconds"])
    audio = timeline(output, length)
    segments = vad(audio)
    said = words(audio, segments, hear, align)
    return outcomes(item, segments, said, len(audio), output.get("starts", ())), said


def ids(items) -> list[str]:
    """The ids of the rows of `items` (`outcomes`): an item's id, of a multi_qa item one a turn."""
    out = []
    for item in items:
        out += [f"{item['id']}-{k}" for k in range(1, len(item["sizes"]) + 1)] if "sizes" in item else [item["id"]]
    return out


def whole(rows, every) -> list[str]:
    """The systems of `rows` (by system, `outcomes`) without one row for each id of `every` (the set's, `ids`)."""
    return [
        f"{system}: {len(found)} rows, not one for each of the {len(every)} ids of the set"
        for system, found in rows.items()
        if sorted(row["id"] for row in found) != sorted(every)
    ]


def calibration(rows, every) -> list[str]:
    """How the rows of the calibration systems (`rows` by system, `outcomes`) differ from what the config expects
    of them: one row for each id of `every` (the set's, `ids`), and calibration's `scenario.metric`, the share of True
    over the rows with a value (of `applicable`, over all the scenario's rows). A system without rows, with other ids
    or with a share otherwise is found; empty if they score as expected."""
    out = []
    for system, expected in CONFIG["calibration"].items():
        if system not in rows:
            out.append(f"{system}: no rows")
            continue
        out += whole({system: rows[system]}, every)
        for key, want in expected.items():
            scenario, metric = key.split(".")
            values = [row[metric] for row in rows[system] if row["scenario"] == scenario and row[metric] is not None]
            if (got := paired.rate(values) if values else None) != want:
                out.append(f"{system} {key}: {got}, expected {want}")
    return out


def table(rows, items) -> list[dict]:
    """The paired table of fdb-ja from every system's rows (`outcomes`), `rows` by system, the two calibration
    systems among them, over the set's `items`: ValueError unless they score as expected over the full set
    (`calibration`, `ids`), before any other number is read, and unless the reference and every other system has one
    row for each id of the set (`whole`).
    For each scenario, metric and system: `value` (the share of True, or the median in s), `n` (rows with a value),
    `na` (rows not applicable), `voices` (the lowest and the highest value over the voices); of a calibration system
    `calibration`, and nothing against another system; of a system under comparison, against the reference system:
    `pairs` (rows with a value in both), `diff` (the system less the reference) with its 95% interval `low` to
    `high` (the paired bootstrap of statistics.resamples over the rows), and for a share McNemar's `only_first`
    (the reference alone True), `only_second` and `p`."""
    every = ids(items)
    if problems := calibration(rows, every):
        raise ValueError(f"the calibration systems score otherwise than expected, a bug to fix first: {problems}")
    if problems := whole({CONFIG["reference"]: []} | rows, every):
        raise ValueError(f"a system without a row for each item of the set is not compared: {problems}")
    reference, rules = CONFIG["reference"], CONFIG["statistics"]
    out = []
    for scenario, metrics in METRICS.items():
        theirs = {row["id"]: row for row in rows[reference] if row["scenario"] == scenario}
        for system, found in rows.items():
            mine = [row for row in found if row["scenario"] == scenario]
            for metric in metrics:
                measure = paired.median if metric in LATENCIES else paired.rate
                values, by = [row[metric] for row in mine if row[metric] is not None], {}
                for row in mine:
                    if row[metric] is not None:
                        by.setdefault(row["voice"], []).append(row[metric])
                spread = sorted(measure(one) for one in by.values())
                cell = {"scenario": scenario, "metric": metric, "system": system, "n": len(values)}
                cell |= {"na": sum(not row["applicable"] for row in mine), "value": measure(values) if values else None}
                cell["voices"] = [spread[0], spread[-1]] if spread else None
                pairs = [
                    (theirs[row["id"]][metric], row[metric])
                    for row in mine
                    if row["id"] in theirs and None not in (theirs[row["id"]][metric], row[metric])
                ]
                if system in CONFIG["calibration"]:
                    cell["calibration"] = True
                elif system != reference and pairs:
                    first, second = [a for a, _ in pairs], [b for _, b in pairs]
                    low, high = paired.interval([[pair] for pair in pairs], measure, rules["seed"], rules["resamples"])
                    cell |= {"pairs": len(pairs), "diff": measure(second) - measure(first), "low": low, "high": high}
                    cell |= {} if metric in LATENCIES else paired.mcnemar(first, second)
                out.append(cell)
    return out
