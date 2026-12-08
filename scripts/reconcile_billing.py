"""Compare what the ledger of the demo billed with the bill of the provider (task M1b-07).

    MODAL_PROFILE=saplex-demo modal billing report --for today --resolution h --show-resources --json > bill.json
    python scripts/reconcile_billing.py bill.json --since 2026-12-08T12

It needs the connection string of the ledger in SAPLEX_LEDGER_DSN, which is never printed, and the packages of the
extra `serve`. It prints one row per UTC day on which the store has a lease, and the line of the gate "the billed
amount of one test session matches the ledger". The status of the command is 1 unless that line says `matches`.

The ledger matches when every lease is settled and the leases were billed at least what the provider billed for
the whole app on those days, the gateway included, which no lease pays for (docs/spec/07-serving.md, "Cost model").
The provider bills by the hour, and a worker that is started with the proxy token (`smoke_deploy.py worker`) has no
lease: `--since` names the UTC hour from which on the app did nothing but sessions, and what is earlier is left out
on both sides.
The ledger may bill more, by design up to what the leases reserved: every lease pays the idle time and the end of
the worker, its cents are rounded up, and a lease that held the slot without a session pays its reservation. The
surplus is printed and not judged. The provider's report is up to two hours late: read it again later.
"""

import argparse
import json
import os
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from saplex.serve import store

APP = "saplex-demo"  # the description of the rows of the app in the provider's report
FIELDS = ("cost", "description", "interval_start", "resource")  # of a row, each a text; the times are UTC


def reconcile(leases, bill, since: str = "") -> dict:
    """Set the leases beside the bill, both from the UTC time `since` on (the start of an ISO time; all if empty).

    `leases` are the rows (created_at, reserved_cents, billed_cents) of the table `lease`, and `bill` is what
    `modal billing report --resolution h --show-resources --json` writes. Returns `days` (per UTC day of a lease:
    its leases, the cents they reserved, the cents they were billed, the USD of the provider), `resources` (those
    USD by resource), `other` (the USD of the app before `since` and on days without a lease), `matches` and the
    `verdict`.
    """
    for row in bill if isinstance(bill, list) else [None]:
        if not isinstance(row, dict) or not all(isinstance(row.get(field), str) for field in FIELDS):
            got = sorted(row) if isinstance(row, dict) else "no list of rows" if row is None else repr(row)
            raise ValueError(f"not a billing report: every row needs the texts {', '.join(FIELDS)}; got {got}")
    days = defaultdict(lambda: [0, 0, 0, Decimal(0)])
    unsettled = 0
    for created, reserved, billed in leases:
        if created < since:
            continue
        day = days[created[:10]]
        day[0] += 1
        day[1] += reserved
        day[2] += billed or 0
        unsettled += billed is None
    resources, other = defaultdict(Decimal), Decimal(0)
    for row in bill:
        if row["description"] != APP:
            continue
        cost = Decimal(row["cost"])
        if row["interval_start"] >= since and row["interval_start"][:10] in days:
            days[row["interval_start"][:10]][3] += cost
            resources[row["resource"]] += cost
        else:
            other += cost
    cents = sum(day[2] for day in days.values())
    usd = sum(day[3] for day in days.values())
    surplus = cents - 100 * usd
    if not days:
        verdict = "nothing to compare: the store has no lease of that time"
    elif unsettled:
        verdict = f"not yet: {unsettled} lease(s) are not settled"
    elif not usd:
        names = sorted({row["description"] for row in bill})
        verdict = f"not yet: the report has no row of {APP} on these days (it is up to two hours late); it has {names}"
    elif surplus < 0:
        verdict = f"does NOT match: the provider billed {-surplus:.2f} cents more than the ledger"
    else:
        verdict = f"matches: the ledger billed {surplus:.2f} cents more than the provider"
    matches = verdict.startswith("matches")
    return {
        "days": dict(sorted(days.items())),
        "resources": dict(resources),
        "other": other,
        "matches": matches,
        "verdict": verdict,
    }


def table(found: dict) -> str:
    """The result as the rows of the report: a table in Markdown, then one line each for the rest."""
    lines = ["| Day (UTC) | Leases | Reserved (cents) | Billed (cents) | Provider (USD) | Ledger - provider (cents) |"]
    lines.append("|---|---|---|---|---|---|")
    rows = list(found["days"].items())
    rows.append(
        ("total", [sum(column) for column in zip(*found["days"].values(), strict=True)] or [0, 0, 0, Decimal(0)])
    )
    for day, (leases, reserved, billed, usd) in rows:
        lines.append(f"| {day} | {leases} | {reserved} | {billed} | {usd:.4f} | {billed - 100 * usd:.2f} |")
    by = ", ".join(f"{name} {usd:.4f}" for name, usd in sorted(found["resources"].items()))
    lines.append(f"Provider by resource (USD), worker and gateway together: {by or 'none'}")
    lines.append(f"Provider outside the compared time (USD): {found['other']:.4f}")
    lines.append(f"Gate: {found['verdict']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bill", type=Path, help="what `modal billing report ... --show-resources --json` wrote")
    parser.add_argument("--since", default="", help="compare from this UTC hour on, as 2026-12-08T12")
    args = parser.parse_args()
    bill = json.loads(args.bill.read_text())
    db = store.connect(os.environ["SAPLEX_LEDGER_DSN"])
    cur = db.cursor()
    cur.execute("SELECT created_at, reserved_cents, billed_cents FROM lease")
    found = reconcile(cur.fetchall(), bill, args.since)
    db.rollback()
    print(table(found))
    return 0 if found["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
