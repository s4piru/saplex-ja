# 0138 The paper engine's worker starts from a GPU memory snapshot (M7-C7)

Decided by the coordinator under the owner's standing delegation, 2026-12-10 (plan v2 C7, step 4); the owner can overturn it.

- **Choice:** adopted: `SAPLEX_SNAPSHOT=1`, the default (spec 07, "The memory snapshot of the paper engine's worker").
- **Numbers** (`docs/reports/M7-C7-cold-start.md`): ready with the head 294-318 s before, 98-122 s after steps 2-3,
  42-49 s from the snapshot; output hashes equal in every container (the owner's bar); step p99 52-59 ms after a
  restore against 50-52 ms (C5 checks real time). Price: an alpha option; each deploy's first starts whole + ~77 s.
- **Not measured:** a restore after a second deploy; a warm host against a new one.
- **Undo:** deploy with `SAPLEX_SNAPSHOT=0`: the worker starts whole every time, as before.
