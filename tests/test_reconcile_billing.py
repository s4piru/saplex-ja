"""The reconciliation of the ledger with the provider's bill (scripts/reconcile_billing.py), on a made-up bill."""

import json
from decimal import Decimal

import pytest
import reconcile_billing
from reconcile_billing import reconcile, share, table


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
SHORT = [(LEASES[0][0], 26, 19), LEASES[1]]  # the first day alone, billed two cents less
SHARE = Decimal("1.1")  # the whole worker for each USD of its GPU, in these tests


def test_leases_and_bill_meet_by_utc_day_and_the_ledger_covers_the_bill():
    found = reconcile(LEASES, BILL, SHARE)
    assert found["days"] == {
        "2026-12-08": [3, 78, 47, Decimal("0.2091"), Decimal("0.198")],
        "2026-12-09": [1, 1, 1, Decimal("0.2030"), Decimal("0.22")],
    }
    assert found["resources"] == {"A10G": Decimal("0.38"), "CPU": Decimal("0.028"), "Memory": Decimal("0.0041")}
    assert found["other"] == Decimal("0.045")
    assert (found["matches"], found["verdict"]) == (
        True,
        "matches: the ledger billed 6.20 cents more than the provider for the worker",
    )
    assert table(found).splitlines() == [
        "| Day (UTC) | Leases | Reserved (cents) | Billed (cents) | App (USD) | Worker (USD) | Ledger - worker |",
        "|---|---|---|---|---|---|---|",
        "| 2026-12-08 | 3 | 78 | 47 | 0.2091 | 0.1980 | 27.20 |",
        "| 2026-12-09 | 1 | 1 | 1 | 0.2030 | 0.2200 | -21.00 |",
        "| total | 4 | 79 | 48 | 0.4121 | 0.4180 | 6.20 |",
        "Provider by resource (USD), worker and gateway together: A10G 0.3800, CPU 0.0280, Memory 0.0041",
        "Provider outside the compared time (USD): 0.0450",
        "Gate: matches: the ledger billed 6.20 cents more than the provider for the worker",
    ]


def test_a_ledger_that_billed_less_than_the_provider_does_not_match():
    found = reconcile(SHORT, BILL, SHARE)
    # The second day has no lease now: its hours are the end of the sessions of the first.
    assert found["days"] == {"2026-12-08": [2, 52, 19, Decimal("0.4121"), Decimal("0.418")]}
    assert found["other"] == Decimal("0.045")
    assert (found["matches"], found["verdict"]) == (
        False,
        "does NOT match: the provider billed 22.80 cents more for the worker than the ledger",
    )
    first = [one for one in BILL if not one["interval_start"].startswith("2026-12-09")]
    assert reconcile(SHORT, first, SHARE)["verdict"] == (
        "does NOT match: the provider billed 0.80 cents more for the worker than the ledger"
    )
    bill = [row("2026-12-09T00:00:00", "A10G", "0.20"), row("2026-12-09T00:00:00", "CPU", "0.05")]  # mostly the gateway
    even = reconcile([("2026-12-09T00:30:00+00:00", 30, 22)], bill, SHARE)
    assert even["verdict"] == "matches: the ledger billed 0.00 cents more than the provider for the worker"


def test_the_hours_behind_midnight_of_a_session_count_to_the_day_of_its_lease():
    lease = [("2026-12-08T23:55:00.000000+00:00", 26, 14)]
    bill = [row("2026-12-08T23:00:00", "A10G", "0.05"), row("2026-12-09T00:00:00", "A10G", "0.10")]
    found = reconcile(lease, bill, SHARE)
    assert found["days"] == {"2026-12-08": [1, 26, 14, Decimal("0.15"), Decimal("0.165")]} and found["other"] == 0
    assert found["verdict"] == "does NOT match: the provider billed 2.50 cents more for the worker than the ledger"
    # Two days later the row belongs to no lease, and so does one before `since`.
    late = [row("2026-12-10T00:00:00", "A10G", "0.10")]
    assert reconcile(lease, late, SHARE)["other"] == Decimal("0.10")
    assert reconcile(lease, bill, SHARE, since="2026-12-09T01")["verdict"].startswith("nothing to compare")


def test_what_leaves_the_network_is_no_gpu():
    lease = [("2026-12-08T10:20:00.000000+00:00", 26, 14)]
    egress = row("2026-12-08T10:00:00", "Network Egress", "0.00120000")
    found = reconcile(lease, [row("2026-12-08T10:00:00", "A10G", "0.12"), egress], SHARE)
    assert found["days"]["2026-12-08"][3:] == [Decimal("0.1212"), Decimal("0.132")]
    assert found["verdict"] == "matches: the ledger billed 0.80 cents more than the provider for the worker"
    without = reconcile(lease, [row("2026-12-08T10:00:00", "CPU", "0.02"), egress], SHARE)
    assert without["verdict"].startswith("not yet: the report has no GPU of saplex-demo")


def test_the_worker_of_an_engine_costs_what_the_price_lock_says_for_each_usd_of_its_gpu():
    # 0.99 + 4 x 0.0473 + 16 x 0.008 for the baseline; 4.99 + 8 x 0.0473 + 128 x 0.008 for the paper engine
    assert round(share("llm_jp_moshi"), 6) == round(Decimal("1.3072") / Decimal("0.99"), 6)
    assert round(share("paper_ja"), 6) == round(Decimal("6.3924") / Decimal("4.99"), 6)


def test_nothing_is_judged_before_every_lease_is_settled_and_the_bill_has_the_app():
    waiting = reconcile([*LEASES, ("2026-12-09T01:00:00+00:00", 26, None)], BILL, SHARE)
    assert waiting["days"]["2026-12-09"] == [2, 27, 1, Decimal("0.2030"), Decimal("0.22")]
    assert (waiting["matches"], waiting["verdict"]) == (False, "not yet: 1 lease(s) are not settled")
    for bill in (BILL[-1:], BILL[2:4] + BILL[-1:]):  # no row of the app; the fake engine: cores and memory alone
        late = reconcile(LEASES, bill, SHARE)
        assert not late["matches"]
        assert late["verdict"].startswith("not yet: the report has no GPU of saplex-demo on these days")
    assert late["verdict"].endswith("it has ['saplex-demo', 'saplex-train']")
    empty = reconcile([], BILL, SHARE)
    assert (empty["days"], empty["other"], empty["matches"]) == ({}, Decimal("0.4571"), False)
    assert empty["verdict"] == "nothing to compare: the store has no lease of that time"
    assert table(empty).splitlines()[2] == "| total | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.00 |"


def test_since_leaves_out_what_is_earlier_on_both_sides():
    # Until 10:00 the worker was started with the proxy token, without a lease: that hour of the bill is no session's.
    found = reconcile(LEASES, BILL, SHARE, "2026-12-08T10")
    assert found["days"] == {
        "2026-12-08": [2, 52, 26, Decimal("0.1991"), Decimal("0.187")],
        "2026-12-09": [1, 1, 1, Decimal("0.2030"), Decimal("0.22")],
    }
    assert found["resources"] == {"A10G": Decimal("0.37"), "CPU": Decimal("0.028"), "Memory": Decimal("0.0041")}
    assert found["other"] == Decimal("0.055")
    assert found["verdict"] == "does NOT match: the provider billed 13.70 cents more for the worker than the ledger"
    assert (
        reconcile(LEASES, BILL, SHARE, "2026-12-10")["verdict"]
        == "nothing to compare: the store has no lease of that time"
    )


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
        reconcile(LEASES, bill, SHARE)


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
    monkeypatch.setattr(reconcile_billing, "share", lambda engine: {"paper_ja": SHARE}[engine])
    monkeypatch.setenv("SAPLEX_LEDGER_DSN", "postgresql://owner:hunter2@db.example/ledger")
    path = tmp_path / "bill.json"
    path.write_text(json.dumps(BILL))
    for leases, status, verdict in [(LEASES, 0, "Gate: matches"), (SHORT, 1, "Gate: does NOT match")]:
        Store.leases = leases
        argv = ["reconcile_billing.py", str(path), "--engine", "paper_ja", "--since", "2026-12-08"]
        monkeypatch.setattr("sys.argv", argv)
        assert reconcile_billing.main() == status
        out = capsys.readouterr().out
        assert out.splitlines()[-1].startswith(verdict)
        assert "hunter2" not in out and "db.example" not in out
    assert opened == ["postgresql://owner:hunter2@db.example/ledger"] * 2
