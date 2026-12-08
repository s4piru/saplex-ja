"""The reconciliation of the ledger with the provider's bill (scripts/reconcile_billing.py), on a made-up bill."""

import json
from decimal import Decimal

import pytest
import reconcile_billing
from reconcile_billing import reconcile, table


def row(start, resource, cost, description="saplex-demo"):
    """A row as `modal billing report --resolution h --show-resources --json` writes one."""
    return {
        "object_id": "ap-1",
        "description": description,
        "environment": "main",
        "interval_start": start,
        "resource": resource,
        "cost": cost,
        "tags": "{}",
    }


# Two days: three leases of the baseline (one cancelled in the queue, billed nothing), then one of the fake engine.
LEASES = [
    ("2026-12-08T09:59:58.000000+00:00", 26, 21),
    ("2026-12-08T10:20:00.000000+00:00", 26, 0),
    ("2026-12-08T23:58:00.000000+00:00", 26, 26),
    ("2026-12-09T00:30:00.000000+00:00", 1, 1),
]
BILL = [
    row("2026-12-08T09:00:00", "A10G", "0.01000000"),
    row("2026-12-08T10:00:00", "A10G", "0.17000000"),
    row("2026-12-08T10:00:00", "CPU", "0.02500000"),
    row("2026-12-08T23:00:00", "Memory", "0.00410000"),
    row("2026-12-09T00:00:00", "A10G", "0.20000000"),
    row("2026-12-09T00:00:00", "CPU", "0.00300000"),
    row("2026-12-07T15:00:00", "CPU", "0.04500000"),  # a day whose leases the store has no more
    row("2026-12-08T10:00:00", "H200", "9.00000000", "saplex-train"),  # another app
]
SHORT = [(LEASES[0][0], 26, 20), LEASES[1]]  # the first day alone, billed a cent less


def test_leases_and_bill_meet_by_utc_day_and_the_ledger_covers_the_bill():
    found = reconcile(LEASES, BILL)
    assert found["days"] == {
        "2026-12-08": [3, 78, 47, Decimal("0.2091")],
        "2026-12-09": [1, 1, 1, Decimal("0.2030")],
    }
    assert found["resources"] == {"A10G": Decimal("0.38"), "CPU": Decimal("0.028"), "Memory": Decimal("0.0041")}
    assert found["other"] == Decimal("0.045")
    assert (found["matches"], found["verdict"]) == (
        True,
        "matches: the ledger billed 6.79 cents more than the provider",
    )
    assert table(found).splitlines() == [
        "| Day (UTC) | Leases | Reserved (cents) | Billed (cents) | Provider (USD) | Ledger - provider (cents) |",
        "|---|---|---|---|---|---|",
        "| 2026-12-08 | 3 | 78 | 47 | 0.2091 | 26.09 |",
        "| 2026-12-09 | 1 | 1 | 1 | 0.2030 | -19.30 |",
        "| total | 4 | 79 | 48 | 0.4121 | 6.79 |",
        "Provider by resource (USD), worker and gateway together: A10G 0.3800, CPU 0.0280, Memory 0.0041",
        "Provider outside the compared time (USD): 0.0450",
        "Gate: matches: the ledger billed 6.79 cents more than the provider",
    ]


def test_a_ledger_that_billed_less_than_the_provider_does_not_match():
    found = reconcile(SHORT, BILL)
    assert found["days"] == {"2026-12-08": [2, 52, 20, Decimal("0.2091")]}
    assert found["other"] == Decimal("0.248")  # the second day has no lease now
    assert (found["matches"], found["verdict"]) == (
        False,
        "does NOT match: the provider billed 0.91 cents more than the ledger",
    )
    even = reconcile([("2026-12-09T00:30:00+00:00", 30, 21)], [row("2026-12-09T00:00:00", "A10G", "0.21")])
    assert (even["matches"], even["verdict"]) == (True, "matches: the ledger billed 0.00 cents more than the provider")


def test_nothing_is_judged_before_every_lease_is_settled_and_the_bill_has_the_app():
    waiting = reconcile([*LEASES, ("2026-12-09T01:00:00+00:00", 26, None)], BILL)
    assert waiting["days"]["2026-12-09"] == [2, 27, 1, Decimal("0.2030")]
    assert (waiting["matches"], waiting["verdict"]) == (False, "not yet: 1 lease(s) are not settled")
    late = reconcile(LEASES, BILL[-1:])
    assert not late["matches"]
    assert late["verdict"].startswith("not yet: the report has no row of saplex-demo on these days")
    assert late["verdict"].endswith("it has ['saplex-train']")
    empty = reconcile([], BILL)
    assert (empty["days"], empty["other"], empty["matches"]) == ({}, Decimal("0.4571"), False)
    assert empty["verdict"] == "nothing to compare: the store has no lease of that time"
    assert table(empty).splitlines()[2] == "| total | 0 | 0 | 0 | 0.0000 | 0.00 |"


def test_since_leaves_out_what_is_earlier_on_both_sides():
    # Until 10:00 the worker was started with the proxy token, without a lease: that hour of the bill is no session's.
    found = reconcile(LEASES, BILL, "2026-12-08T10")
    assert found["days"] == {
        "2026-12-08": [2, 52, 26, Decimal("0.1991")],
        "2026-12-09": [1, 1, 1, Decimal("0.2030")],
    }
    assert found["resources"] == {"A10G": Decimal("0.37"), "CPU": Decimal("0.028"), "Memory": Decimal("0.0041")}
    assert found["other"] == Decimal("0.055")
    assert found["verdict"] == "does NOT match: the provider billed 13.21 cents more than the ledger"
    assert reconcile(LEASES, BILL, "2026-12-10")["verdict"] == "nothing to compare: the store has no lease of that time"


@pytest.mark.parametrize(
    "bill",
    [
        {"rows": BILL},  # not a list
        [{**BILL[0], "cost": 0.01}],  # a number where the report has a text
        [{name: value for name, value in BILL[0].items() if name != "interval_start"}],
        [{"Description": "saplex-demo", "Interval Start": "2026-12-08T10:00:00", "Resource": "CPU", "Cost": "0.01"}],
        [BILL[0], "a line"],
    ],
)
def test_a_file_of_another_shape_is_refused_by_name(bill):
    with pytest.raises(ValueError, match="not a billing report: every row needs the texts cost, description, interval"):
        reconcile(LEASES, bill)


def test_the_command_reads_the_store_prints_the_table_and_never_the_connection_string(tmp_path, monkeypatch, capsys):
    class Store:
        def cursor(self):
            return self

        def execute(self, statement):
            assert statement == "SELECT created_at, reserved_cents, billed_cents FROM lease"

        def fetchall(self):
            return self.leases

        def rollback(self):
            pass

    opened = []
    monkeypatch.setattr(reconcile_billing.store, "connect", lambda dsn: opened.append(dsn) or Store())
    monkeypatch.setenv("SAPLEX_LEDGER_DSN", "postgresql://owner:hunter2@db.example/ledger")
    path = tmp_path / "bill.json"
    path.write_text(json.dumps(BILL))
    for leases, status, verdict in [(LEASES, 0, "Gate: matches"), (SHORT, 1, "Gate: does NOT match")]:
        Store.leases = leases
        monkeypatch.setattr("sys.argv", ["reconcile_billing.py", str(path), "--since", "2026-12-08"])
        assert reconcile_billing.main() == status
        out = capsys.readouterr().out
        assert out.splitlines()[-1].startswith(verdict)
        assert "hunter2" not in out and "db.example" not in out
    assert opened == ["postgresql://owner:hunter2@db.example/ledger"] * 2
