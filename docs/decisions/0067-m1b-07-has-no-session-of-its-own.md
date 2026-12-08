# 0067 M1b-07 has no session of its own

- **Choice:** M1b-07 is skipped as a session; its code (`?measure`, `scripts/reconcile_billing.py`) is merged. Its
  two checks run in the sessions of M6, on the engine that goes public: the measurement mode in the 3-minute
  conversation of M6-01, against a median response latency and a median stop latency of at most 1.0 s each (E3 and
  E4 of spec 06, from the owner's Mac in California; route (b) only if route (a) misses one), and the
  reconciliation of the ledger with the bill after the sessions of M6-03.
- **Reason:** the latencies and the bill of the baseline decide nothing for the release, and the owner runs no
  extra session.
- **Undo:** the nine steps of the session are in `docs/reports/M1b-07-latency.md` at commit `1d2e810`.
- Decided by the owner (2026-12-08).
