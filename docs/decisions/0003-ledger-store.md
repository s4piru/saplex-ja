# 0003 The ledger of the demo is kept in a managed PostgreSQL (proposed: Neon, free plan)

## Context

- M1b-04 fixed what the store must be (`docs/decisions/0007-lease-lifecycle.md`): a DB-API connection, `?` as the
  parameter mark, transactions that read and then write, every call of the ledger a write transaction, and the one
  row of the slot as the lock that makes a second transaction wait.
- The store outlives every container, is reached from the gateway on Modal, and holds a few rows per visit.
- Prices and limits below were read on the pricing pages on 2026-12-03 and are read again on the day of the order.

| Option | Fits the ledger | Monthly cost | Against |
|---|---|---|---|
| Neon, free plan | yes: PostgreSQL behind `saplex.serve.store.Postgres` | $0: 100 CU-hours and 1 GB per project | compute sleeps after 5 min without a query (a few hundred ms to wake) |
| Neon, Launch plan | yes | $0.106 per CU-hour, $0.35 per GB: at most about $20 if the smallest compute never sleeps | |
| Supabase | yes, the same adapter | $0, or from $25 (Pro) | a free project is paused after a week without use and is woken by hand |
| Cloudflare D1 | no: statements go in batches over HTTP, so no transaction can read and then write | | |
| Modal Dict, or SQLite on a Modal Volume | no: no transaction over several keys; a Volume is not a database file for two containers | | |

## Decision (proposed)

A PostgreSQL database at Neon on the free plan, in a region of the US East, where the proxy of Modal routes by
default. The gateway reads its connection string from the secret `SAPLEX_LEDGER_DSN` and passes the connection to
the ledger; only this adapter exists. psycopg 3 is the driver (the extra `serve`).

## Consequences

- Checked on 2026-12-03 on a local PostgreSQL 16.2, outside the repository: six seeded histories of 400 calls give
  the same answers and the same rows as on SQLite; of two connections that reserve at the same moment one gets the
  slot, 20 times of 20; a connection that the server ended is opened again for the next transaction.
- The sweep of the gateway queries once a minute, so the database is awake while a gateway container runs and
  asleep otherwise. A gateway kept running day and night uses 186 CU-hours a month at the smallest compute: more
  than the free plan gives, and about $20 on the Launch plan.
- A transaction is 6 to 14 statements, each a round trip from the gateway. Those of a request run in a thread;
  the relay waits for its own on its loop when a session starts and ends
  (`docs/decisions/0012-demo-on-modal-servers.md`). `scripts/smoke_deploy.py` prints what a poll costs.
- The owner creates the account and the database and accepts the terms of the provider. Any PostgreSQL works with
  the same code: only the secret changes.

## Status

Proposed on 2026-12-03 (M1b-05). Waits for the owner.
