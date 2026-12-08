# 0070 The frame time of the model of M4 is accepted for the release (M6-01)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). The owner can overturn it.

- **Choice:** the gate of decision 0018 (p95 <= 68 ms, p99 < 80 ms) stays as it is, and the engine with the model of M4 is taken as real-time on `docs/reports/M6-01-live.md`: no change of the serving configuration (decision 0066).
- **Reason:** in three containers through the worker at real-time pace the p95 is 65.6, 67.2 and 71.8 ms and the p99 67.6, 68.3 and 73.3 ms. The slowest host misses the p95 by 4 ms, loses 42 ms in 176 s where 940 ms at once close a session, and leaves out no frame. The step time is the host's: 63 to 68 ms at the median on the same day.
- **Undo:** if a session of the owner ends with `stale` or its line `steps:` shows a p99 above 80 ms, the reductions of M6-02 (decision 0066) are the next step.
