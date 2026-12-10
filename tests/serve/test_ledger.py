"""Tests of the ledger on SQLite (docs/spec/07-serving.md, section "Ledger").

The store is a database file of the test, and the ledger reads no clock: every time is passed in, so no test waits.
"""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from saplex.serve import ledger as ledger_module
from saplex.serve.ledger import QUEUE_S, SCHEMA, Lease, Ledger, Limits, Refusal

SPEC_07 = Path(__file__).resolve().parents[2] / "docs" / "spec" / "07-serving.md"
T0 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
DAY, MONTH = "2026-12-03", "2026-12"  # the keys of the periods of T0
LEASE_S = 420.0  # the seconds of a lease in these tests: a cold start of 180 s, the ticket and the session
CENTS = 14  # what a lease reserves in these tests


def at(seconds=0.0, **more):
    return T0 + timedelta(seconds=seconds, **more)


def open_ledger(store, **limits):
    """A ledger on a connection of its own, with caps that only a test of the caps reaches."""
    return Ledger(sqlite3.connect(store), Limits(**{"day_cents": 1000, "lease_seconds": LEASE_S, **limits}))


@pytest.fixture
def ledger(store):
    return open_ledger(store)


def take(ledger, n, now, cents=CENTS):
    """Reserve for visitor `n`, who asks for the first time."""
    return ledger.reserve(f"key-{n}", f"visitor-{n}", cents, now)


def books(ledger):
    """The rows of `period`: what each period has reserved and billed."""
    return {key: (reserved, billed) for key, reserved, billed in ledger.db.execute("SELECT * FROM period")}


def slot(ledger):
    return ledger.db.execute("SELECT lease_id, epoch FROM slot").fetchone()


def stored(ledger, lease):
    """What the store keeps of a lease."""
    return ledger.db.execute(
        "SELECT state, epoch, reserved_cents, billed_cents, settled_at FROM lease WHERE id = ?", (lease.id,)
    ).fetchone()


def test_spec_07_shows_the_schema_and_the_limits_as_the_code_declares_them():
    section = SPEC_07.read_text(encoding="utf-8").split("## Ledger\n")[1]
    assert section.split("```sql\n")[1].split("```")[0] == SCHEMA
    limits = section.split("```python\n")[1].split("```")[0]
    assert limits.startswith("@dataclass(frozen=True)\nclass Limits:")
    assert limits in Path(ledger_module.__file__).read_text(encoding="utf-8")


def test_the_first_reserve_takes_the_slot_and_reserves_in_the_day_and_the_month(ledger):
    assert ledger.slot_epoch() == 0
    lease = ledger.reserve("key-1", "visitor-1", CENTS, at())

    assert lease == Lease(lease.id, "reserved", 1, at(LEASE_S), 0)
    assert slot(ledger) == (lease.id, 1) and ledger.slot_epoch() == 1
    assert books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)}
    assert ledger.db.execute("SELECT * FROM lease").fetchall() == [
        (
            lease.id,
            "key-1",
            1,
            "reserved",
            "visitor-1",
            CENTS,
            None,
            "2026-12-03T12:00:00.000000+00:00",
            "2026-12-03T12:07:00.000000+00:00",
            None,
        )
    ]


def test_the_ids_of_leases_are_drawn_at_random(ledger):
    first, second = take(ledger, 1, at()), take(ledger, 2, at())
    assert first.id != second.id and min(len(first.id), len(second.id)) >= 22  # 128 bits each


@pytest.mark.parametrize("period", ["day", "month"])
@pytest.mark.parametrize(
    ("used", "admitted"),
    [(85, True), (86, True), (87, False)],  # with the 14 cents of the new lease: 99, 100 and 101 of a cap of 100
)
def test_reserve_just_below_at_and_above_the_cap(store, period, used, admitted):
    if period == "day":
        ledger, earlier, later = open_ledger(store, day_cents=100), at(), at(hours=12)
    else:
        ledger, earlier, later = open_ledger(store, month_cents=100), at(days=-2), at(days=29)
    # What the period has used: a lease that was billed 40 cents, and one that has its reservation outstanding.
    billed = take(ledger, 1, earlier, cents=50)
    ledger.settle(billed.id, 40, earlier + timedelta(seconds=200))
    outstanding = take(ledger, 2, at(), cents=used - 40)
    key = DAY if period == "day" else MONTH
    assert books(ledger)[key] == (used - 40, 40)

    lease = take(ledger, 3, at(60))

    if admitted:
        assert lease == Lease(lease.id, "queued", 0, at(60 + QUEUE_S), 1)  # the outstanding lease holds the slot
        assert books(ledger)[key] == (used - 40 + CENTS, 40)
    else:
        assert lease == Refusal("budget")
        assert books(ledger)[key] == (used - 40, 40)  # a refusal writes nothing
        assert ledger.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (2,)
        assert slot(ledger) == (outstanding.id, 2)
        # The cap is the cap of the period: the same request is admitted in the next one.
        assert later.isoformat()[: len(key)] != key and isinstance(take(ledger, 3, later), Lease)


def test_days_and_months_are_those_of_utc(ledger):
    tokyo = timezone(timedelta(hours=9))
    take(ledger, 1, datetime(2026, 12, 1, 8, 59, 59, tzinfo=tokyo))  # 23:59:59 on 30 November in UTC
    take(ledger, 2, datetime(2026, 12, 1, 9, 0, 0, tzinfo=tokyo))  # midnight in UTC
    assert books(ledger) == {
        "2026-11-30": (CENTS, 0),
        "2026-11": (CENTS, 0),
        "2026-12-01": (CENTS, 0),
        "2026-12": (CENTS, 0),
    }


def test_a_duplicate_request_key_gives_the_same_lease_and_reserves_nothing(store):
    ledger = open_ledger(store, day_cents=20, visitor_sessions=1)
    lease = ledger.reserve("key-1", "visitor-1", CENTS, at())

    # The same request again: neither the cap (14 + 14 > 20) nor the quota of the visitor stands in its way.
    assert ledger.reserve("key-1", "visitor-1", CENTS, at(1)) == lease
    assert ledger.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (1,)
    assert books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)} and slot(ledger) == (lease.id, 1)

    # And again when the lease has moved on: the answer is the lease as it is now.
    ledger.activate(lease.id, 1, at(2))
    assert ledger.reserve("key-1", "visitor-1", CENTS, at(3)) == Lease(lease.id, "active", 1, at(LEASE_S), 0)
    ledger.settle(lease.id, 9, at(200))
    assert ledger.reserve("key-1", "visitor-1", CENTS, at(201)) == Lease(lease.id, "settled", 1, at(LEASE_S), 0)
    assert books(ledger) == {DAY: (0, 9), MONTH: (0, 9)} and slot(ledger) == (None, 1)


def test_a_visitor_hash_gets_two_sessions_a_day(ledger):
    first = ledger.reserve("key-1", "visitor", CENTS, at())
    ledger.settle(first.id, 9, at(200))
    assert isinstance(ledger.reserve("key-2", "visitor", CENTS, at(300)), Lease)

    assert ledger.reserve("key-3", "visitor", CENTS, at(400)) == Refusal("quota")
    assert isinstance(ledger.reserve("key-3", "another visitor", CENTS, at(400)), Lease)
    assert ledger.reserve("key-4", "visitor", CENTS, at(hours=12, seconds=-1)) == Refusal("quota")
    assert isinstance(ledger.reserve("key-4", "visitor", CENTS, at(hours=12)), Lease)  # midnight in UTC


def test_a_lease_that_left_the_queue_without_the_slot_is_no_session_of_its_visitor(ledger):
    take(ledger, 0, at())  # somebody else holds the slot
    cancelled = ledger.reserve("key-1", "visitor", CENTS, at(1))
    ledger.cancel(cancelled.id, at(2))
    dropped = ledger.reserve("key-2", "visitor", CENTS, at(3))
    assert ledger.poll(dropped.id, at(3 + QUEUE_S), True).state == "settled"  # not polled for 30 s

    # Two leases of the visitor wait now, and those do count.
    assert ledger.reserve("key-3", "visitor", CENTS, at(40)).position == 1
    assert ledger.reserve("key-4", "visitor", CENTS, at(41)).position == 2
    assert ledger.reserve("key-5", "visitor", CENTS, at(42)) == Refusal("quota")


def test_five_leases_wait_in_the_order_they_came_and_a_sixth_is_refused(ledger):
    holder = take(ledger, 0, at())
    waiting = [take(ledger, n, at(n)) for n in range(1, 6)]

    assert holder.state == "reserved"
    assert waiting == [Lease(lease.id, "queued", 0, at(n + QUEUE_S), n) for n, lease in enumerate(waiting, 1)]
    assert take(ledger, 6, at(6)) == Refusal("full")
    assert ledger.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (6,)
    assert books(ledger) == {DAY: (6 * CENTS, 0), MONTH: (6 * CENTS, 0)}  # a lease that waits has reserved too

    # A lease that leaves makes room, and those behind it move up.
    ledger.cancel(waiting[1].id, at(7))
    assert [ledger.poll(lease.id, at(8), True).position for lease in waiting] == [1, 0, 2, 3, 4]
    late = take(ledger, 6, at(9))
    assert late == Lease(late.id, "queued", 0, at(9 + QUEUE_S), 5)
    assert slot(ledger) == (holder.id, 1)

    # The queue is as full while the slot is free, before the first of the queue has asked for it.
    ledger.settle(holder.id, 9, at(10))
    assert slot(ledger) == (None, 1)
    assert take(ledger, 7, at(11)) == Refusal("full")


def test_without_a_queue_a_lease_is_admitted_when_the_slot_is_free(store):
    ledger = open_ledger(store, queue=0)
    holder = take(ledger, 1, at())

    assert holder.state == "reserved" and take(ledger, 2, at(1)) == Refusal("full")
    ledger.settle(holder.id, 9, at(2))
    assert take(ledger, 2, at(3)).state == "reserved"


def test_the_slot_goes_to_the_first_of_the_queue_when_that_lease_polls(ledger):
    holder, second, third = (take(ledger, n, at(n)) for n in range(3))
    ledger.settle(holder.id, 9, at(10))
    assert slot(ledger) == (None, 1)

    # The slot is free, and it is not the turn of the third lease, nor of one that comes now.
    assert ledger.poll(third.id, at(11), True) == Lease(third.id, "queued", 0, at(11 + QUEUE_S), 2)
    assert take(ledger, 3, at(12)).position == 3
    assert slot(ledger) == (None, 1)

    assert ledger.poll(second.id, at(13), True) == Lease(second.id, "reserved", 2, at(13 + LEASE_S), 0)
    assert slot(ledger) == (second.id, 2) and ledger.slot_epoch() == 2
    assert ledger.poll(third.id, at(14), True).position == 1
    assert ledger.poll(second.id, at(15), True) == Lease(second.id, "reserved", 2, at(13 + LEASE_S), 0)  # no more time


def test_a_poll_while_admission_is_closed_ends_a_lease_that_waits_and_no_other(ledger):
    holder, second, third = (take(ledger, n, at(n)) for n in range(3))

    # A lease that holds the slot stays as it is, before and after its session has begun.
    assert ledger.poll(holder.id, at(3), False) == holder
    ledger.activate(holder.id, 1, at(4))
    assert ledger.poll(holder.id, at(5), False) == Lease(holder.id, "active", 1, at(LEASE_S), 0)
    ledger.settle(holder.id, 9, at(10))

    # The slot is free and the lease is the first of the queue: it does not take the slot, it is settled at no cost.
    assert ledger.poll(second.id, at(11), False) == Lease(second.id, "settled", 0, at(1 + QUEUE_S), 0)
    assert stored(ledger, second) == ("settled", 0, CENTS, 0, "2026-12-03T12:00:11.000000+00:00")
    assert slot(ledger) == (None, 1) and books(ledger) == {DAY: (CENTS, 9), MONTH: (CENTS, 9)}
    assert ledger.poll("no such lease", at(12), False) is None

    # A lease that was not polled in that time waits on, and takes its turn when admission is open again.
    assert ledger.poll(third.id, at(13), True) == Lease(third.id, "reserved", 2, at(13 + LEASE_S), 0)


def test_a_queued_lease_that_is_not_polled_for_30_s_loses_its_place_and_costs_nothing(ledger):
    take(ledger, 0, at())
    gone, stays = take(ledger, 1, at()), take(ledger, 2, at(1))

    assert ledger.poll(stays.id, at(QUEUE_S - 0.001), True) == Lease(stays.id, "queued", 0, at(2 * QUEUE_S - 0.001), 2)
    assert stored(ledger, gone)[0] == "queued"
    assert ledger.poll(stays.id, at(QUEUE_S), True).position == 1
    assert stored(ledger, gone) == ("settled", 0, CENTS, 0, "2026-12-03T12:00:30.000000+00:00")
    assert books(ledger) == {DAY: (2 * CENTS, 0), MONTH: (2 * CENTS, 0)}
    assert ledger.poll(gone.id, at(QUEUE_S + 1), True) == Lease(
        gone.id, "settled", 0, at(QUEUE_S), 0
    )  # a poll is too late


def test_settle_replaces_the_reservation_by_the_bill_and_frees_the_slot(ledger):
    lease = take(ledger, 1, at())
    ledger.activate(lease.id, 1, at(60))
    assert books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)}

    ledger.settle(lease.id, 9, at(200))

    assert books(ledger) == {DAY: (0, 9), MONTH: (0, 9)} and slot(ledger) == (None, 1)
    assert stored(ledger, lease) == ("settled", 1, CENTS, 9, "2026-12-03T12:03:20.000000+00:00")

    # The first settlement stands, and a lease that does not exist settles nothing.
    ledger.settle(lease.id, 3, at(210))
    ledger.settle("no such lease", 3, at(210))
    assert books(ledger) == {DAY: (0, 9), MONTH: (0, 9)}
    assert stored(ledger, lease) == ("settled", 1, CENTS, 9, "2026-12-03T12:03:20.000000+00:00")


def test_a_lease_cancelled_before_its_session_gives_up_its_place(ledger):
    holder, waiting = take(ledger, 1, at()), take(ledger, 2, at())

    # In the queue nothing was started: nothing is billed.
    assert ledger.cancel(waiting.id, at(5)) == Lease(waiting.id, "settled", 0, at(QUEUE_S), 0)
    assert stored(ledger, waiting) == ("settled", 0, CENTS, 0, "2026-12-03T12:00:05.000000+00:00")
    assert books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)} and slot(ledger) == (holder.id, 1)

    # With the slot the engine was asked to start, and that cannot be taken back: the whole reservation is billed.
    assert ledger.cancel(holder.id, at(6)) == Lease(holder.id, "settled", 1, at(LEASE_S), 0)
    assert stored(ledger, holder) == ("settled", 1, CENTS, CENTS, "2026-12-03T12:00:06.000000+00:00")
    assert books(ledger) == {DAY: (0, CENTS), MONTH: (0, CENTS)} and slot(ledger) == (None, 1)

    assert ledger.activate(holder.id, 1, at(7)) is None  # no session begins on a cancelled lease
    assert ledger.cancel(holder.id, at(8)).state == "settled" and ledger.cancel("no such lease", at(8)) is None
    after = take(ledger, 3, at(9))
    assert after == Lease(after.id, "reserved", 2, at(9 + LEASE_S), 0)  # the slot is free for the next visitor


def test_a_lease_that_gives_up_the_slot_unused_after_a_wait_for_the_head_pays_its_time_and_is_no_session(ledger):
    holder, waiting = ledger.reserve("key-1", "visitor", CENTS, at()), take(ledger, 2, at(70))

    # It held the slot on a ready engine: it is billed what that time cost, and its epoch is -1, a wait.
    assert ledger.cancel(holder.id, at(80), 7) == Lease(holder.id, "settled", -1, at(LEASE_S), 0)
    assert stored(ledger, holder) == ("settled", -1, CENTS, 7, "2026-12-03T12:01:20.000000+00:00")
    assert books(ledger) == {DAY: (CENTS, 7), MONTH: (CENTS, 7)} and slot(ledger) == (None, 1)
    assert ledger.cancel(holder.id, at(81), 3).state == "settled" and books(ledger)[DAY] == (CENTS, 7)  # once
    assert ledger.cancel(waiting.id, at(82), 5).state == "settled" and books(ledger)[DAY] == (0, 7)  # queued: 0

    # The visitor still has both sessions of the day.
    assert ledger.reserve("key-3", "visitor", CENTS, at(83)).state == "reserved"
    assert ledger.reserve("key-4", "visitor", CENTS, at(84)).state == "queued"


def test_three_waits_for_the_head_a_day_pass_and_the_next_request_of_that_visitor_is_refused_as_the_quota(ledger):
    """The owner, 2026-12-10: a wait that ends without a conversation is no session, but a visitor hash has 3 a day."""

    def wait(key, seconds, visitor="visitor"):  # a lease that takes the slot and gives it up unused
        lease = ledger.reserve(key, visitor, CENTS, at(seconds))
        assert lease.state == "reserved", key
        return ledger.cancel(lease.id, at(seconds + 30), 5)

    for k in range(3):  # the third passes: two waits were before it
        assert wait(f"key-{k}", 100 * k).epoch == -1
    assert ledger.reserve("key-3", "visitor", CENTS, at(400)) == Refusal("quota")  # with both sessions left
    assert wait("key-4", 400, visitor="other").epoch == -1  # another visitor hash has its own
    assert ledger.reserve("key-5", "visitor", CENTS, at(hours=12)).state == "reserved"  # a new day (UTC)


def test_a_visitor_who_talks_or_gives_up_a_start_is_charged_a_session_and_no_wait(ledger):
    for k in range(2):
        lease = ledger.reserve(f"key-{k}", "visitor", CENTS, at(100 * k))
        if k:  # a DELETE while the engine starts: billed whole and counted, as before
            assert ledger.cancel(lease.id, at(100 * k + 30)).epoch == 2
        else:  # a conversation
            ledger.activate(lease.id, 1, at(30))
            ledger.settle(lease.id, 5, at(90))
    assert ledger.reserve("key-2", "visitor", CENTS, at(300)) == Refusal("quota")  # the 2 sessions are used up
    assert ledger.db.execute("SELECT epoch FROM lease ORDER BY created_at").fetchall() == [(1,), (2,)]  # no wait


def test_cancel_leaves_a_session_that_has_begun(ledger):
    lease = take(ledger, 1, at())
    ledger.activate(lease.id, 1, at(60))

    assert ledger.cancel(lease.id, at(70)) == Lease(lease.id, "active", 1, at(LEASE_S), 0)
    assert slot(ledger) == (lease.id, 1) and books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)}


def test_month_rollover_with_an_outstanding_reservation(store):
    ledger = open_ledger(store, day_cents=20, month_cents=20)  # a day and a month have room for one lease
    eve = datetime(2026, 11, 30, 23, 59, 0, tzinfo=timezone.utc)
    old = take(ledger, 1, eve)
    assert take(ledger, 2, eve + timedelta(seconds=59)) == Refusal("budget")

    # December begins with the lease of November still outstanding. It does not count against December.
    new = take(ledger, 2, eve + timedelta(seconds=60))
    assert new.state == "queued"
    assert books(ledger) == {
        "2026-11-30": (CENTS, 0),
        "2026-11": (CENTS, 0),
        "2026-12-01": (CENTS, 0),
        "2026-12": (CENTS, 0),
    }

    # Settled in December, it is billed to the day and the month in which it was reserved.
    ledger.settle(old.id, 9, eve + timedelta(seconds=80))
    assert books(ledger) == {
        "2026-11-30": (0, 9),
        "2026-11": (0, 9),
        "2026-12-01": (CENTS, 0),
        "2026-12": (CENTS, 0),
    }

    # The books of both months agree, and December has what it had before: room for 6 cents more, not for 7.
    assert take(ledger, 3, eve + timedelta(seconds=85), cents=7) == Refusal("budget")
    assert isinstance(take(ledger, 3, eve + timedelta(seconds=85), cents=6), Lease)
    assert ledger.poll(new.id, eve + timedelta(seconds=86), True).state == "reserved"


@pytest.mark.parametrize("redeemed", [False, True])
def test_an_abnormal_exit_is_reaped_at_the_deadline_of_the_lease(ledger, redeemed):
    # The engine dies while it starts, or the relay dies with the session: nobody settles the lease.
    lease = take(ledger, 1, at())
    if redeemed:
        ledger.activate(lease.id, 1, at(200))

    ledger.reap(at(LEASE_S - 0.001))
    assert slot(ledger) == (lease.id, 1) and books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)}

    ledger.reap(at(LEASE_S))
    # Neither the slot nor the money is lost: the lease is billed its reservation, the worst case.
    assert slot(ledger) == (None, 1) and books(ledger) == {DAY: (0, CENTS), MONTH: (0, CENTS)}
    assert stored(ledger, lease) == ("settled", 1, CENTS, CENTS, "2026-12-03T12:07:00.000000+00:00")
    assert ledger.activate(lease.id, 1, at(LEASE_S + 1)) is None
    after = take(ledger, 2, at(LEASE_S + 2))
    assert after == Lease(after.id, "reserved", 2, at(2 * LEASE_S + 2), 0)


def test_a_lost_settle_notice_keeps_neither_the_slot_nor_the_reservation(ledger):
    lease = take(ledger, 1, at())
    ledger.activate(lease.id, 1, at(60))
    waiting = take(ledger, 2, at(230))
    # The session ends at 240 s and the notice of the relay is lost. No sweep runs either: the visitor who waits
    # polls, and the poll that comes at the deadline of the lease finds the slot free.
    for seconds in range(240, 420, 20):
        assert ledger.poll(waiting.id, at(seconds), True).state == "queued"

    assert ledger.poll(waiting.id, at(LEASE_S), True) == Lease(waiting.id, "reserved", 2, at(2 * LEASE_S), 0)
    assert slot(ledger) == (waiting.id, 2)
    assert stored(ledger, lease) == ("settled", 1, CENTS, CENTS, "2026-12-03T12:07:00.000000+00:00")
    assert books(ledger) == {DAY: (CENTS, CENTS), MONTH: (CENTS, CENTS)}

    # The notice arrives after all, with the smaller bill: the settlement of the reaper stands.
    ledger.settle(lease.id, 9, at(LEASE_S + 5))
    assert books(ledger) == {DAY: (CENTS, CENTS), MONTH: (CENTS, CENTS)} and slot(ledger) == (waiting.id, 2)


def test_a_lease_begins_its_session_once_and_the_store_remembers_it(store):
    ledger = open_ledger(store)
    lease = take(ledger, 1, at())

    assert ledger.activate(lease.id, 2, at(1)) is None  # not the epoch of the lease
    assert ledger.activate("no such lease", 1, at(1)) is None
    assert stored(ledger, lease)[0] == "reserved"
    assert ledger.activate(lease.id, 1, at(2)) == Lease(lease.id, "active", 1, at(LEASE_S), 0)
    assert ledger.activate(lease.id, 1, at(3)) is None

    # The process starts again: another connection, another ledger, the same store.
    ledger.db.close()
    assert open_ledger(store).activate(lease.id, 1, at(4)) is None


def test_only_a_lease_that_holds_the_slot_begins_a_session(ledger):
    holder, waiting = take(ledger, 1, at()), take(ledger, 2, at())

    assert ledger.activate(waiting.id, 0, at(1)) is None and stored(ledger, waiting)[0] == "queued"
    assert ledger.activate(holder.id, 1, at(LEASE_S)) is None  # its seconds are over: it is reaped first
    assert stored(ledger, holder)[0] == "settled" and slot(ledger) == (None, 1)


@pytest.mark.parametrize("amount", [14.0, 13.5, float("nan"), True, "14", None, Decimal(14), np.int64(14), -1])
def test_no_float_enters_an_amount(ledger, amount):
    with pytest.raises(ValueError, match="whole number of cents"):
        ledger.reserve("key-1", "visitor-1", amount, at())
    assert ledger.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (0,) and books(ledger) == {}

    lease = take(ledger, 1, at())
    with pytest.raises(ValueError, match="whole number of cents"):
        ledger.settle(lease.id, amount, at(1))
    assert stored(ledger, lease) == ("reserved", 1, CENTS, None, None)
    assert books(ledger) == {DAY: (CENTS, 0), MONTH: (CENTS, 0)}

    ledger.settle(lease.id, 9, at(2))
    kinds = "SELECT typeof(reserved_cents), typeof(billed_cents) FROM "
    assert ledger.db.execute(kinds + "lease").fetchall() == [("integer", "integer")]
    assert ledger.db.execute(kinds + "period").fetchall() == [("integer", "integer")] * 2


@pytest.mark.parametrize(
    ("damage", "repair"),
    [
        (
            f"UPDATE period SET reserved_cents = reserved_cents + 1 WHERE key = '{DAY}'",
            f"UPDATE period SET reserved_cents = reserved_cents - 1 WHERE key = '{DAY}'",
        ),
        (
            f"UPDATE period SET billed_cents = billed_cents - 1 WHERE key = '{MONTH}'",
            f"UPDATE period SET billed_cents = billed_cents + 1 WHERE key = '{MONTH}'",
        ),
        (
            f"DELETE FROM period WHERE key = '{MONTH}'",
            f"UPDATE period SET reserved_cents = {CENTS}, billed_cents = 9 WHERE key = '{MONTH}'",
        ),
        (f"UPDATE lease SET reserved_cents = {CENTS + 1} WHERE settled_at IS NULL", None),
    ],
)
def test_books_that_do_not_agree_close_admission(ledger, damage, repair):
    billed = take(ledger, 1, at())
    ledger.settle(billed.id, 9, at(100))
    holder = take(ledger, 2, at(110))
    assert books(ledger) == {DAY: (CENTS, 9), MONTH: (CENTS, 9)}
    ledger.db.execute(damage)
    ledger.db.commit()

    assert take(ledger, 3, at(120)) == Refusal("mismatch")
    assert ledger.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (2,)

    # The leases that exist go on: the session begins, and it is settled.
    assert ledger.activate(holder.id, 2, at(130)).state == "active"
    if repair:
        ledger.db.execute(repair)
        ledger.db.commit()
        assert take(ledger, 3, at(140)).state == "queued"
    ledger.settle(holder.id, 9, at(300))
    assert slot(ledger) == (None, 2)


def test_a_lease_billed_more_than_it_reserved_closes_admission(ledger):
    lease = take(ledger, 1, at())
    ledger.settle(lease.id, CENTS + 1, at(100))  # the worst case was not the worst case

    assert books(ledger) == {DAY: (0, CENTS + 1), MONTH: (0, CENTS + 1)}  # what was spent is on the books
    assert take(ledger, 2, at(110)) == Refusal("mismatch")
    assert take(ledger, 2, at(days=1)) == Refusal("mismatch")  # another day of the same month
    assert take(ledger, 2, at(days=29)) == Refusal("mismatch")  # 1 January: another month
    ledger.db.execute("UPDATE lease SET reserved_cents = billed_cents")  # the owner has looked into it
    ledger.db.commit()
    assert take(ledger, 2, at(days=29)).state == "reserved"


def test_books_that_do_not_agree_keep_admission_closed_after_midnight(ledger):
    lease = take(ledger, 1, at())
    ledger.settle(lease.id, 9, at(100))
    ledger.db.execute("UPDATE period SET billed_cents = billed_cents + 1 WHERE key = ?", (DAY,))  # of the day only
    ledger.db.commit()

    assert take(ledger, 2, at(hours=12, seconds=-1)) == Refusal("mismatch")
    assert take(ledger, 2, at(hours=12)) == Refusal("mismatch")  # midnight in UTC: the day of the damage is over
    assert take(ledger, 2, at(days=29)) == Refusal("mismatch")  # and its month
    ledger.db.execute("UPDATE period SET billed_cents = billed_cents - 1 WHERE key = ?", (DAY,))
    ledger.db.commit()
    assert take(ledger, 2, at(hours=12)).state == "reserved"


def test_a_lease_billed_more_than_it_reserved_in_the_month_after_its_own_closes_admission(ledger):
    eve = datetime(2026, 11, 30, 23, 59, 0, tzinfo=timezone.utc)
    lease = take(ledger, 1, eve)
    ledger.settle(lease.id, CENTS + 1, eve + timedelta(seconds=120))  # at 00:01 on 1 December

    assert books(ledger) == {"2026-11-30": (0, CENTS + 1), "2026-11": (0, CENTS + 1)}
    assert take(ledger, 2, eve + timedelta(seconds=121)) == Refusal("mismatch")  # in a month whose own books agree


def test_two_concurrent_reserves_give_one_slot(store):
    """Two threads, each with its own connection to the one database file, reserve at the same moment."""
    main, barrier = open_ledger(store), threading.Barrier(2, timeout=30)

    def reserve(n):
        db = sqlite3.connect(store)
        try:
            barrier.wait()
            return take(Ledger(db, main.limits), n, at(n // 2))
        finally:
            db.close()

    with ThreadPoolExecutor(2) as pool:
        for k in range(20):
            leases = sorted(pool.map(reserve, (2 * k, 2 * k + 1)), key=lambda lease: lease.epoch)

            assert [(lease.state, lease.epoch, lease.position) for lease in leases] == [
                ("queued", 0, 1),
                ("reserved", k + 1, 0),
            ]
            assert slot(main) == (leases[1].id, k + 1)
            assert books(main) == {DAY: (2 * CENTS, 9 * k), MONTH: (2 * CENTS, 9 * k)}
            main.cancel(leases[0].id, at(k))
            main.settle(leases[1].id, 9, at(k))
    assert take(main, "last", at(20)).state == "reserved"  # and the books agree


class Fallible(sqlite3.Connection):
    """A connection to the store that can be told to fail when the ledger commits."""

    gone = False

    def commit(self):
        if self.gone:
            raise sqlite3.OperationalError("the store is gone")
        super().commit()


class Counting(sqlite3.Connection):
    """A connection to the store that counts the commits of the ledger."""

    commits = 0

    def commit(self):
        self.commits += 1
        super().commit()


def test_every_call_of_the_ledger_is_one_transaction(store):
    ledger = Ledger(sqlite3.connect(store, factory=Counting), Limits(day_cents=1000, lease_seconds=LEASE_S))

    first, second = take(ledger, 1, at()), take(ledger, 2, at(1))
    ledger.poll(second.id, at(2), True)
    ledger.activate(first.id, first.epoch, at(3))
    ledger.cancel(second.id, at(4))
    ledger.settle(first.id, 9, at(5))
    ledger.reap(at(6))

    assert ledger.db.commits == 7


def test_a_transaction_that_does_not_commit_leaves_nothing_in_the_store(store):
    ledger = Ledger(sqlite3.connect(store, factory=Fallible), Limits(day_cents=1000, lease_seconds=LEASE_S))
    witness = open_ledger(store)  # another connection sees what is committed, and nothing else
    ledger.db.gone = True

    with pytest.raises(sqlite3.OperationalError, match="the store is gone"):
        take(ledger, 1, at())

    assert witness.db.execute("SELECT COUNT(*) FROM lease").fetchone() == (0,)
    assert slot(witness) == (None, 0) and books(witness) == {}
    # The failed transaction was rolled back, so it holds no lock: the other connection reserves at once.
    assert take(witness, 2, at(1)).state == "reserved"
