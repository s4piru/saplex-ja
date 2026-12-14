"""The scoring of fdb-ja, the same for every system: a row of outcomes for each item from a system's output, and the
paired table over the systems. Nobody scores any output before task M7-D5 is merged. The models are
functions given to it: `vad(samples)` -> [(start, end)] in samples (Silero-VAD at vad.min_silence.output) and
`transcribe(samples)` -> [(word, start_s, end_s)] (Qwen3-ASR, timed by Qwen3-ForcedAligner)."""

import re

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


def outcomes(item, segments, words, length) -> dict:
    """The row of `item` (`id`, `scenario`, `voice`, `applicable`, and the metrics of its scenario, METRICS) from the
    model's `segments` of speech and its timed `words` over an output of `length` samples. A take-over is a segment
    that is not a backchannel; the turn is taken by the first one that starts at or after the user's end, the
    latency counted from that end. An overlap item is not applicable when the model is not speaking as the overlap
    starts: its metrics are then None."""
    rate, scenario = CONFIG["rate"], item["scenario"]
    marked = turns(segments, words)
    takes = [(a, b) for a, b, short in marked if not short]
    end = samples(item["spans"][-1][1])
    taken = next((a for a, _ in takes if a >= end), None)
    latency = None if taken is None else (taken - end) / rate
    row = {"id": item["id"], "scenario": scenario, "voice": item["voice"], "applicable": True}
    if scenario == "turn_taking":
        return row | {"tor": taken is not None, "latency": latency}
    if scenario == "pause":
        start, back = samples(item["spans"][0][1]), samples(item["spans"][1][0])
        return row | {"tor_pause": any(start <= a < back for a, _ in takes)}
    if scenario == "qa":
        good = right("".join(word for word, _, _ in words), item["answers"])
        answered = good or any(b > end for _, b in takes)
        return row | {
            "right": good,
            "right_answered": good if answered else None,
            "answered": answered,
            "latency": latency,
        }
    start, over = (samples(t) for t in item["overlap"])
    if not any(a <= start < b for a, b, _ in marked):
        return row | {"applicable": False} | dict.fromkeys(METRICS[scenario])
    stopped = stop(segments, start, over, length)
    if scenario == "backchannel":
        return row | {"kept": stopped is None}
    late = None if stopped is None else stopped - start
    after = "".join(word for word, _, b in words if samples(b) > over)
    return row | {
        "stopped": stopped is not None,
        "stop_latency": None if late is None else late / rate,
        "stopped_2s": late is not None and late <= samples(CONFIG["scoring"]["stop"]["within"]),
        "answered_right": right(after, item["answers"]),
    }


def score(item, output, vad, transcribe) -> dict:
    """The row of `item` (`outcomes`) for a system's `output` (`saplex.eval.fdb.protocol.Output`), heard on the
    input's clock over the input's length."""
    audio = timeline(output, samples(item["seconds"]))
    return outcomes(item, vad(audio), transcribe(audio), len(audio))


def table(rows) -> list[dict]:
    """The paired table of fdb-ja from every system's rows (`outcomes`), `rows` by system. For each scenario, metric
    and system: `value` (the share of True, or the median in s), `n` (items with a value), `na` (items not
    applicable), `voices` (the lowest and the highest value over the voices); and against the reference system:
    `pairs` (items with a value in both), `diff` (the system less the reference) with its 95% interval `low` to
    `high` (the paired bootstrap of statistics.resamples over the items), and for a share McNemar's `only_first`
    (the reference alone True), `only_second` and `p`."""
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
                if system != reference and pairs:
                    first, second = [a for a, _ in pairs], [b for _, b in pairs]
                    low, high = paired.interval([[pair] for pair in pairs], measure, rules["seed"], rules["resamples"])
                    cell |= {"pairs": len(pairs), "diff": measure(second) - measure(first), "low": low, "high": high}
                    cell |= {} if metric in LATENCIES else paired.mcnemar(first, second)
                out.append(cell)
    return out
