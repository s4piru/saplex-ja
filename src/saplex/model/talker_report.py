"""The text that `scripts/measure_talker.py` puts into docs/reports/M0-13-talker-keys.md, from what its jobs return.

Plain Python: nothing here imports torch or the provider's client.
"""

from collections import Counter

from saplex.model.talker_keys import LAYERS, QWEN_TABLE, classify, table


def section(report, heading, body):
    """The text `report` with `body` as the whole content below the line `heading`, up to the next heading of the
    same level or the end. Raises ValueError if `report` has no such line.
    """
    head, found, rest = f"\n{report}".partition(f"\n{heading}\n")  # a whole line, not the end of a deeper heading
    if not found:
        raise ValueError(f"the report has no heading {heading!r}")
    rest = f"\n{rest}"  # the next heading may stand on the very next line
    start = rest.find(f"\n{heading.split()[0]} ")
    return f"{head}\n{heading}\n\n{body.strip()}\n{rest[start:] if start >= 0 else ''}"[1:]


def key_tables(checkpoint, qwen, digest, control):
    """The section "Key tables": the Qwen table, then for every candidate its counts and the table of its `KeyReport`.

    `checkpoint`, `qwen` and `control` are the arguments of `classify`: the shapes of the checkpoint, the shape of the
    Qwen table, the number of control tokens. `digest` is the SHA-256 of the Qwen table.
    """
    parts = [
        f"The Qwen table `{QWEN_TABLE}` has the shape `{list(qwen)}`. The SHA-256 of its bytes in the file is\n"
        f"`{digest}`.\n"
    ]
    for candidate in LAYERS:
        report = classify(candidate, checkpoint, qwen, control)
        count = Counter(key.kind for key in report)
        parts.append(
            f"### Candidate {candidate}\n\n"
            f"The model has {len(report) - count['discarded']} keys: {count['copied']} copied, {count['new']} new, "
            f"{count['zero']} zero. {count['discarded']} keys of the checkpoint are discarded.\n\n{table(report)}"
        )
    return "\n".join(parts)


def _ms(seconds):
    """`p50 / p90 / p99 / max` of `seconds`, in milliseconds. The quantiles are nearest-rank, as in spec 06."""
    ordered = sorted(seconds)
    cuts = [ordered[-(-len(ordered) * p // 100) - 1] for p in (50, 90, 99)]
    return " / ".join(f"{1000 * value:.1f}" for value in (*cuts, ordered[-1]))


def speed(result, cores, gib):
    """The section "Speed and memory" for what the measurement job returned on a host of `cores` cores and `gib` GiB.

    A row that ran out of GPU memory shows the error in the place of its numbers.
    """
    seconds = result["seconds"]
    lines = [
        f"Run `{result['run']}`: {result['frames']} frames in each row after {result['warmup']} warm-up frames, on one "
        f"{result['gpu']} with {result['total'] / 2**30:.2f} GiB, torch {result['torch']}, {cores} cores and {gib} GiB "
        f"of host memory. `verify` took {seconds['verify']:.0f} s, building D {seconds['build']:.0f} s and the whole "
        f"job {seconds['job']:.0f} s.",
        "",
        "| Measured | Talker step, ms (p50 / p90 / p99 / max) | Stand-in step, ms (p50 / p90 / p99 / max) "
        "| Peak allocated, GiB | Peak reserved, GiB | In use on the device, GiB |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        if "error" in row:
            lines.append(f"| {row['name']} | {row['error'].splitlines()[0]} | | | | |")
            continue
        memory = " | ".join(f"{row[key] / 2**30:.2f}" for key in ("allocated", "reserved", "used"))
        lines.append(
            f"| {row['name']} | {_ms(row['talker'])} | {_ms(row['stub']) if row['stub'] else '-'} | {memory} |"
        )
    return "\n".join(lines) + "\n"


def spend(result, usd_per_second):
    """One line: what the job took and cost at `usd_per_second` for its host, and how long a run of N frames takes."""
    seconds, frames = result["seconds"], result["frames"]
    stepped = sum(sum(row["talker"]) + sum(row["stub"] or ()) for row in result["rows"] if "error" not in row)
    return (
        f"{seconds['job']:.0f} s in the job, ${seconds['job'] * usd_per_second:.2f} at "
        f"${3600 * usd_per_second:.2f} an hour: {seconds['verify']:.0f} s for verify, {seconds['build']:.0f} s to "
        f"build D, {stepped:.0f} s in the measured frames. A run of N frames takes about "
        f"{seconds['job'] - stepped:.0f} + {stepped / frames:.3f} N seconds in the job."
    )
