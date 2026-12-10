# 0138 The paper engine's worker starts from a GPU memory snapshot (M7-C7)

Decided by the coordinator under the owner's standing delegation on 2026-12-10 (C7 step 4); the owner can overturn it.

- **Choice:** adopted behind `SAPLEX_SNAPSHOT=1`, off by default until M7-C5's temporary worker tries a start, a restore
  and the first head-on conversation; C5 makes it the default if outputs are identical and step p99 holds.
- **Numbers** (`docs/reports/M7-C7-cold-start.md`, test app): a restore 42-49 s from the call against a whole start of
  122 s; hashes equal in every container; step p99 52-59 ms against 50-52. Price: alpha; first starts whole + ~77 s.
- **Not measured:** the worker (a server), a snapshot with the cache, a second deploy, warm vs new hosts. Dropped: step
  4's free and re-allocate. **Undo:** the default back to on (`SNAPSHOT`, `cloud_app.py`); unset keeps it off.
