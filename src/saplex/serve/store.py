"""The store of the ledger in a deployment: PostgreSQL (docs/decisions/0003-ledger-store.md).

`saplex.serve.ledger` asks for a DB-API connection whose parameter mark is `?`. `Postgres` is a connection of
psycopg in that shape. psycopg comes with the extra `serve` and is imported in `connect` only.
"""


class Postgres:
    """A connection of psycopg as the ledger asks for one.

    `connect` opens a connection. One that the server or the network has ended is opened again for the next
    transaction: the transaction that met the end has failed and was rolled back by the server.
    """

    def __init__(self, connect) -> None:
        self._connect, self._db = connect, connect()

    def cursor(self):
        if self._db.closed:
            self._db = self._connect()
        return _Cursor(self._db.cursor())

    def commit(self) -> None:
        self._db.commit()

    def rollback(self) -> None:
        self._db.rollback()


class _Cursor:
    """A cursor of psycopg that takes the statements of the ledger: psycopg marks a parameter with `%s`."""

    def __init__(self, cursor) -> None:
        self._cursor = cursor

    def execute(self, statement: str, parameters=()) -> None:
        self._cursor.execute(statement.replace("?", "%s"), parameters)

    def __getattr__(self, name):  # fetchone, fetchall, rowcount
        return getattr(self._cursor, name)


def connect(dsn: str) -> Postgres:
    """Return the store at `dsn`, the connection string of the database.

    No statement is prepared on the server, so the pooled address of a provider works as its direct one does, and
    an attempt to connect ends after 5 s: the ledger takes one call at a time, and the calls of the other threads
    of the gateway wait for this one. An error of the driver is raised by the name of its class alone: its text can
    quote `dsn`, and the password with it.
    """
    import psycopg

    def open_():
        try:
            return psycopg.connect(dsn, prepare_threshold=None, connect_timeout=5)
        except psycopg.Error as error:
            raise RuntimeError(f"the store of the ledger cannot be opened: {type(error).__name__}") from None

    return Postgres(open_)
