"""The ledger: the single slot, the queue and the money of the demo (docs/spec/07-serving.md, section "Ledger").

The store is a DB-API connection that the caller opens and passes in; it is not in autocommit mode. Every amount is
a whole number of cents, and every time is an aware datetime that the caller passes in as `now`: the ledger reads no
clock. A comment that begins with "Limit:" marks the place where a limit of spec 07 is enforced.
"""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

QUEUE_S = 30.0  # a lease that waits in the queue is dropped this long after it was last polled

SCHEMA = """\
CREATE TABLE lease (
  id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, epoch INTEGER NOT NULL,
  state TEXT NOT NULL,              -- queued | reserved | active | settled
  visitor_hash TEXT NOT NULL, reserved_cents INTEGER NOT NULL, billed_cents INTEGER,
  created_at TEXT NOT NULL, deadline_at TEXT NOT NULL, settled_at TEXT);
CREATE TABLE slot (id INTEGER PRIMARY KEY CHECK (id = 1), lease_id TEXT, epoch INTEGER NOT NULL);
CREATE TABLE period (key TEXT PRIMARY KEY, reserved_cents INTEGER NOT NULL, billed_cents INTEGER NOT NULL);
INSERT INTO slot VALUES (1, NULL, 0);
"""


@dataclass(frozen=True)
class Limits:
    day_cents: int  # cap of a day (UTC): the price of 60 GPU-minutes of the engine
    lease_seconds: float  # a lease holds the slot at most this long: cold start, ticket and session
    month_cents: int = 10_000  # cap of a month (UTC): $100
    visitor_sessions: int = 2  # sessions of one visitor hash a day
    visitor_waits: int = 3  # waits for the head that end without a conversation, of one visitor hash a day
    queue: int = 5  # leases that may wait for the slot


@dataclass(frozen=True)
class Lease:
    id: str
    state: str  # queued | reserved | active | settled
    epoch: int  # epoch of the slot when the lease claimed it; 0 as long as it has not; -1 once it gave it up unused
    # at the end of a wait for the head (`Ledger.cancel` with `held_cents`)
    deadline: datetime  # the reaper settles the lease if it is not settled by then
    position: int  # place in the queue, 1 is next; 0 for a lease that does not wait


@dataclass(frozen=True)
class Refusal:
    reason: str  # mismatch | budget | quota | full


def create(db) -> None:
    """Create the tables of the ledger and the row of the slot in an empty store."""
    cur = db.cursor()
    for statement in SCHEMA.split(";")[:-1]:
        cur.execute(statement)
    db.commit()


class Ledger:
    """The ledger in the store `db`, under `limits`. Every method is one transaction."""

    def __init__(self, db, limits: Limits) -> None:
        self.db, self.limits = db, limits

    def reserve(self, request_key: str, visitor_hash: str, cents: int, now: datetime) -> Lease | Refusal:
        """Reserve `cents` for a new lease, which takes the slot or a place in the queue, or say why not.

        A request key that the ledger has seen gives the lease of that key back and reserves nothing.
        """
        _whole(cents)
        stamp = _text(now)
        periods = ((stamp[:10], self.limits.day_cents), (stamp[:7], self.limits.month_cents))
        with self._transaction(now) as cur:
            cur.execute("SELECT id FROM lease WHERE request_key = ?", (request_key,))
            known = cur.fetchone()
            if known:
                return self._lease(cur, known[0])
            books = [(self._total(cur, key), cap) for key, cap in periods]
            # Limit: any accounting mismatch closes admission.
            if not self._agree(cur):
                return Refusal("mismatch")
            # Limit: the caps of the day and of the month, counted with the reservations that are outstanding.
            if any(total + cents > cap for total, cap in books):
                return Refusal("budget")
            # Limit: sessions per visitor hash per day. A lease that left the queue without the slot is no session,
            # and neither is one that gave up the slot unused at the end of its wait for the head (`cancel`): that is
            # a wait, and waits per visitor hash per day are a limit of their own (the owner, 2026-12-10). A lease
            # that is not settled may end as either, so it counts as both: a second tab gets no wait past the cap.
            cur.execute(
                "SELECT COUNT(CASE WHEN epoch > 0 OR settled_at IS NULL THEN 1 END),"
                " COUNT(CASE WHEN epoch < 0 OR settled_at IS NULL THEN 1 END)"
                " FROM lease WHERE visitor_hash = ? AND created_at LIKE ?",
                (visitor_hash, stamp[:10] + "%"),
            )
            sessions, waits = cur.fetchone()
            if sessions >= self.limits.visitor_sessions or waits >= self.limits.visitor_waits:
                return Refusal("quota")
            # Limit: the length of the queue. A lease that finds the slot free and nobody before it does not wait.
            queue = self._queue(cur)
            if (self._holder(cur) or queue) and len(queue) >= self.limits.queue:
                return Refusal("full")
            lease_id = secrets.token_urlsafe(16)
            cur.execute(
                "INSERT INTO lease VALUES (?, ?, 0, 'queued', ?, ?, NULL, ?, ?, NULL)",
                (lease_id, request_key, visitor_hash, cents, stamp, _text(now + timedelta(seconds=QUEUE_S))),
            )
            for key, _ in periods:
                cur.execute("UPDATE period SET reserved_cents = reserved_cents + ? WHERE key = ?", (cents, key))
            self._turn(cur, lease_id, now)
            return self._lease(cur, lease_id)

    def poll(self, lease_id: str, now: datetime, is_open: bool) -> Lease | None:
        """Return the lease as it is at `now`, or None if there is none. While admission is open, a poll keeps a
        lease in the queue and gives it the slot when its turn has come. While it is closed, a poll settles a lease
        that waits, at no cost, and gives the slot to nobody."""
        with self._transaction(now) as cur:
            if is_open:
                cur.execute(
                    "UPDATE lease SET deadline_at = ? WHERE id = ? AND state = 'queued'",
                    (_text(now + timedelta(seconds=QUEUE_S)), lease_id),
                )
                self._turn(cur, lease_id, now)
            else:
                cur.execute("SELECT 1 FROM lease WHERE id = ? AND state = 'queued'", (lease_id,))
                if cur.fetchone():
                    self._settle(cur, lease_id, None, now)
            return self._lease(cur, lease_id)

    def activate(self, lease_id: str, epoch: int, now: datetime) -> Lease | None:
        """Begin the session of the lease that holds the slot since `epoch`, and return it; None if that was done
        before or the lease does not hold the slot. Limit: single-use ticket, which this change of state enforces."""
        with self._transaction(now) as cur:
            cur.execute(
                "UPDATE lease SET state = 'active' WHERE id = ? AND epoch = ? AND state = 'reserved'",
                (lease_id, epoch),
            )
            return self._lease(cur, lease_id) if cur.rowcount == 1 else None

    def cancel(self, lease_id: str, now: datetime, held_cents: int | None = None) -> Lease | None:
        """Settle a lease whose session has not begun, and return the lease as it is then (None if there is none).

        A lease in the queue has cost nothing. A lease that holds the slot is billed its whole reservation: the start
        of the engine that it asked for cannot be taken back. With `held_cents` it held the slot on a ready engine,
        waiting for the head (spec 07, "While the head is built"): it is billed those, what the time for which it
        held the slot cost, and is no session of its visitor but a wait (its epoch is -1).
        """
        with self._transaction(now) as cur:
            cur.execute("SELECT state FROM lease WHERE id = ? AND state IN ('queued', 'reserved')", (lease_id,))
            row = cur.fetchone()
            if row and row[0] == "reserved" and held_cents is not None:
                _whole(held_cents)
                self._settle(cur, lease_id, held_cents, now)
                cur.execute("UPDATE lease SET epoch = -1 WHERE id = ?", (lease_id,))
            elif row:
                self._settle(cur, lease_id, None, now)
            return self._lease(cur, lease_id)

    def settle(self, lease_id: str, billed_cents: int, now: datetime) -> None:
        """Replace the reservation of the lease by what it cost, and free the slot. The first settlement of a lease
        stands: a later one changes nothing."""
        _whole(billed_cents)
        with self._transaction(now) as cur:
            self._settle(cur, lease_id, billed_cents, now)

    def reap(self, now: datetime) -> None:
        """Settle every lease past its deadline: a lost notice or an abnormal exit keeps neither the slot nor the
        reservation. Every other transaction of the ledger begins with the same step."""
        with self._transaction(now):
            pass

    def slot_epoch(self) -> int:
        """Return the epoch that the slot has now."""
        cur = self.db.cursor()
        cur.execute("SELECT epoch FROM slot WHERE id = 1")
        epoch = cur.fetchone()[0]
        self.db.commit()  # a store that opens a transaction for a read is not left inside one
        return epoch

    @contextmanager
    def _transaction(self, now: datetime):
        """One transaction, which begins by reaping.

        Its first statement writes to the row of the slot. A second transaction waits there until the first one has
        committed, so two of them never decide on the same state of the ledger.
        """
        cur = self.db.cursor()
        try:
            cur.execute("UPDATE slot SET epoch = epoch WHERE id = 1")
            cur.execute("SELECT id FROM lease WHERE settled_at IS NULL AND deadline_at <= ?", (_text(now),))
            for (lease_id,) in cur.fetchall():
                self._settle(cur, lease_id, None, now)
            yield cur
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _settle(self, cur, lease_id: str, billed: int | None, now: datetime) -> None:
        """Settle the lease unless it is settled. Without `billed` it pays what it claimed: nothing if it only
        waited in the queue, its whole reservation if it held the slot."""
        cur.execute(
            "SELECT state, reserved_cents, created_at FROM lease WHERE id = ? AND settled_at IS NULL", (lease_id,)
        )
        row = cur.fetchone()
        if row is None:
            return
        state, reserved, created = row
        if billed is None:
            billed = 0 if state == "queued" else reserved
        cur.execute(
            "UPDATE lease SET state = 'settled', billed_cents = ?, settled_at = ? WHERE id = ?",
            (billed, _text(now), lease_id),
        )
        cur.execute("UPDATE slot SET lease_id = NULL WHERE lease_id = ?", (lease_id,))
        # A lease belongs to the day and the month in which it was created, whenever it is settled.
        cur.execute(
            "UPDATE period SET reserved_cents = reserved_cents - ?, billed_cents = billed_cents + ?"
            " WHERE key IN (?, ?)",
            (reserved, billed, created[:10], created[:7]),
        )

    def _turn(self, cur, lease_id: str, now: datetime) -> None:
        """Give the slot to the lease if the slot is free and the lease is the first of the queue.

        Limit: the single slot. The epoch of the slot goes up by one with every lease that claims it.
        """
        if self._holder(cur) is None and self._queue(cur)[:1] == [lease_id]:
            cur.execute("UPDATE slot SET lease_id = ?, epoch = epoch + 1 WHERE id = 1", (lease_id,))
            cur.execute(
                "UPDATE lease SET state = 'reserved', deadline_at = ?, epoch = (SELECT epoch FROM slot WHERE id = 1)"
                " WHERE id = ?",
                (_text(now + timedelta(seconds=self.limits.lease_seconds)), lease_id),
            )

    def _holder(self, cur) -> str | None:
        """Return the lease that holds the slot, or None if the slot is free."""
        cur.execute("SELECT lease_id FROM slot WHERE id = 1")
        return cur.fetchone()[0]

    def _queue(self, cur) -> list[str]:
        """Return the leases that wait for the slot, the next one first: in the order in which they were created."""
        cur.execute("SELECT id FROM lease WHERE state = 'queued' ORDER BY created_at, id")
        return [row[0] for row in cur.fetchall()]

    def _lease(self, cur, lease_id: str) -> Lease | None:
        cur.execute("SELECT state, epoch, deadline_at FROM lease WHERE id = ?", (lease_id,))
        row = cur.fetchone()
        if row is None:
            return None
        state, epoch, deadline = row
        position = self._queue(cur).index(lease_id) + 1 if state == "queued" else 0
        return Lease(lease_id, state, epoch, datetime.fromisoformat(deadline), position)

    def _total(self, cur, key: str) -> int:
        """Return the cents that the period has reserved and billed. A period that has no row gets one."""
        cur.execute("SELECT reserved_cents, billed_cents FROM period WHERE key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            row = (0, 0)
            cur.execute("INSERT INTO period VALUES (?, 0, 0)", (key,))
        return sum(row)

    def _agree(self, cur) -> bool:
        """Say whether the books agree: every row of `period` is the sum over the leases of its day or month, every
        lease has both of its rows, and no lease was billed more than it had reserved."""
        cur.execute("SELECT key, reserved_cents, billed_cents FROM period")
        rows = {key: (reserved, billed) for key, reserved, billed in cur.fetchall()}
        sums = dict.fromkeys(rows, (0, 0))
        for width in (10, 7):  # of the key of a day and of a month
            cur.execute(
                "SELECT substr(created_at, 1, ?),"
                " COALESCE(SUM(CASE WHEN settled_at IS NULL THEN reserved_cents END), 0),"
                " COALESCE(SUM(billed_cents), 0) FROM lease GROUP BY 1",
                (width,),
            )
            sums.update((key, (reserved, billed)) for key, reserved, billed in cur.fetchall())
        cur.execute("SELECT COUNT(*) FROM lease WHERE billed_cents > reserved_cents")
        return rows == sums and cur.fetchone()[0] == 0


def _whole(cents) -> None:
    """Limit: integer cents only. No float enters an amount, not even a whole one."""
    if type(cents) is not int or cents < 0:
        raise ValueError(f"an amount is a whole number of cents and not negative, got {cents!r}")


def _text(time: datetime) -> str:
    """Return the time as the store keeps it: in UTC and always of the same width, so that the texts sort as the
    times do, and the first 10 and the first 7 characters name the day and the month."""
    return time.astimezone(timezone.utc).isoformat(timespec="microseconds")
