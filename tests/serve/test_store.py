"""Tests of the store adapter (docs/decisions/0003-ledger-store.md), without PostgreSQL and without its driver.

`Driver` stands in for a connection of psycopg: it takes `%s` as the parameter mark and refuses `?`, and a test can
end it as a server ends a connection, which the driver notices at its next statement. Behind it is a SQLite file,
so the ledger runs on the adapter as it does in its own tests.
"""

import sqlite3
import sys
import traceback

import pytest
from test_ledger import LEASE_S, T0, at

from saplex.serve import store as store_module
from saplex.serve.ledger import Ledger, Limits
from saplex.serve.store import Postgres


class Driver:
    def __init__(self, path, log):
        self.db, self.log = sqlite3.connect(path), log
        self.ended = self.closed = False  # by the server; noticed by the driver
        log.append("connect")

    def cursor(self):
        return DriverCursor(self)

    def commit(self):
        self.log.append("commit")
        self.db.commit()

    def rollback(self):
        if self.closed:
            raise ConnectionError("the connection is closed")
        self.db.rollback()


class DriverCursor:
    def __init__(self, driver):
        self.driver, self.cursor = driver, driver.db.cursor()

    def execute(self, statement, parameters):
        if self.driver.ended:
            self.driver.closed = True
            raise ConnectionError("the server has ended the connection")
        assert "?" not in statement and statement.count("%s") == len(parameters)
        self.cursor.execute(statement.replace("%s", "?"), parameters)

    def fetchone(self):
        return self.cursor.fetchone()

    def fetchall(self):
        return self.cursor.fetchall()

    @property
    def rowcount(self):
        return self.cursor.rowcount


@pytest.fixture
def opened(store):
    """A ledger on the adapter, the connections that the adapter has opened, and what was done on them."""
    drivers, log = [], []

    def connect():
        drivers.append(Driver(store, log))
        return drivers[-1]

    return Ledger(Postgres(connect), Limits(day_cents=1000, lease_seconds=LEASE_S)), drivers, log


def test_a_visit_runs_on_the_adapter_as_it_does_on_sqlite(opened, store):
    ledger, drivers, log = opened
    first = ledger.reserve("key-1", "visitor-1", 14, T0)
    second = ledger.reserve("key-2", "visitor-2", 14, at(1))
    assert (first.state, first.epoch, second.state, second.position) == ("reserved", 1, "queued", 1)
    assert ledger.activate(first.id, 1, at(5)).state == "active"
    assert ledger.activate(first.id, 1, at(6)) is None  # `rowcount` reaches the ledger: a ticket is used once
    assert ledger.poll(second.id, at(20), True).position == 1
    ledger.settle(first.id, 9, at(40))
    assert ledger.poll(second.id, at(41), True).state == "reserved" and ledger.slot_epoch() == 2
    assert ledger.cancel(second.id, at(42)).state == "settled"
    ledger.reap(at(43))

    witness = sqlite3.connect(store)  # a second connection: it sees what is committed
    assert witness.execute("SELECT lease_id, epoch FROM slot").fetchone() == (None, 2)
    assert witness.execute("SELECT * FROM period ORDER BY key").fetchall() == [
        ("2026-12", 0, 23),
        ("2026-12-03", 0, 23),
    ]
    assert len(drivers) == 1 and log == ["connect"] + 10 * ["commit"]  # one connection, one transaction per call


def test_a_connection_that_has_ended_is_opened_again_for_the_next_transaction(opened):
    ledger, drivers, log = opened
    lease = ledger.reserve("key-1", "visitor-1", 14, T0)
    drivers[0].ended = True
    with pytest.raises(ConnectionError):
        ledger.poll(lease.id, at(2), True)  # the transaction that meets the end fails
    assert len(drivers) == 1
    assert ledger.poll(lease.id, at(4), True).state == "reserved"
    assert ledger.slot_epoch() == 1

    assert len(drivers) == 2 and not drivers[1].closed
    assert log == ["connect", "commit", "connect", "commit", "commit"]


def test_a_transaction_that_fails_leaves_nothing_for_the_next_one_to_commit(opened, store, monkeypatch):
    ledger, drivers, log = opened
    execute = DriverCursor.execute

    def failing(self, statement, parameters):
        if statement.startswith("UPDATE slot SET lease_id"):  # after the lease and its reservation are written
            raise sqlite3.OperationalError("the statement failed")
        execute(self, statement, parameters)

    with monkeypatch.context() as patch:
        patch.setattr(DriverCursor, "execute", failing)
        with pytest.raises(sqlite3.OperationalError):
            ledger.reserve("key-1", "visitor-1", 14, T0)
    assert ledger.slot_epoch() == 0  # a read, which commits
    witness = sqlite3.connect(store)
    assert witness.execute("SELECT COUNT(*) FROM lease").fetchone() == (0,)
    assert witness.execute("SELECT COALESCE(SUM(reserved_cents), 0) FROM period").fetchone() == (0,)
    assert ledger.reserve("key-1", "visitor-1", 14, at(1)).state == "reserved"


def test_connect_opens_the_database_of_the_dsn_without_prepared_statements_and_with_a_bounded_wait(monkeypatch, store):
    asked = []

    class Psycopg:
        @staticmethod
        def connect(dsn, **how):
            asked.append((dsn, how))
            return Driver(store, [])

    monkeypatch.setitem(sys.modules, "psycopg", Psycopg)
    db = store_module.connect("postgresql://ledger.example/demo")
    assert isinstance(db, Postgres)
    assert asked == [("postgresql://ledger.example/demo", {"prepare_threshold": None, "connect_timeout": 5})]


def test_a_connection_string_that_the_driver_refuses_is_not_quoted_in_the_error(monkeypatch):
    class Psycopg:
        class Error(Exception):
            pass

        class ProgrammingError(Error):
            pass

        @staticmethod
        def connect(dsn, **how):  # as libpq does for a string that it cannot read
            raise Psycopg.ProgrammingError(f'missing "=" after "{dsn}" in connection info string')

    monkeypatch.setitem(sys.modules, "psycopg", Psycopg)
    dsn = "'postgresql://owner:PASSWORD-123@ledger.example/demo'"  # pasted with its quotes
    with pytest.raises(RuntimeError) as error:
        store_module.connect(dsn)
    assert str(error.value) == "the store of the ledger cannot be opened: ProgrammingError"
    try:
        raise RuntimeError("the server ended before it listened") from error.value  # as the Modal app reports it
    except RuntimeError as outer:
        assert "PASSWORD" not in "".join(traceback.format_exception(outer))
