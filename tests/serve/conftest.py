"""What the tests of the ledger and of admission share."""

import sqlite3

import pytest

from saplex.serve.ledger import create


@pytest.fixture
def store(tmp_path):
    """The path of a SQLite file with an empty ledger. A test opens as many connections to it as it needs."""
    path = tmp_path / "ledger.db"
    db = sqlite3.connect(path)
    create(db)
    db.close()
    return path
