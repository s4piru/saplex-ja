# 0138 The paper engine's worker starts from a GPU memory snapshot (M7-C7)

Decided by the coordinator under the owner's standing delegation, 2026-12-10 (plan v2 C7, step 4); the owner can overturn it.

- **Choice:** adopted: `SAPLEX_SNAPSHOT=1`, the default (spec 07, "The memory snapshot of the paper engine's worker").
- **Numbers** (`docs/reports/M7-C7-cold-start.md`): the head built 294-318 / 122 s (new host) before / after steps
  2-3, since the process began (+6-8 s from the call); a restore 42-49 s from the call (test app); hashes equal in
  every container (the owner's bar); step p99 52-59 ms after a restore against 50-52 ms (C5 checks real time).
  Price: an alpha option; the first starts after a deploy or a recapture of the provider are whole + ~77 s.
- **Not measured** (the M7-C5 checklist): the worker itself, a server (`<ready>`, its input, server and proxy after a
  restore); a snapshotting start with the cache; a restore after a second deploy; a warm host against a new one; the
  first head-on conversation after a restore (the test app snapshotted after its check). **Dropped:** step 4's
  "free, re-allocate after restore": 42-49 s with all kept, and no identical-output check covered allocations then.
- **Undo:** deploy with `SAPLEX_SNAPSHOT=0`: the worker starts whole every time, as before.
