# 0025 The gate of M0 and the spend plan for the rest of tranche 1 are approved

## Context

- "Done when" of M0-14 is "Human approves the gate and the spend plan for the rest of tranche 1"
  (`docs/guide/M0.md`), and `CLAUDE.md` keeps the approval of a gate review with the owner. The owner's prompt of
  2026-12-04 delegates it (point 3): "write the report, then approve it yourself when every condition passes, or
  when each failing condition has a decision with its reason that needs no money beyond tranche 1. Otherwise hand
  it over as usual."
- The report is `docs/reports/M0-gate.md`. Its four conditions:
  1. Tests of I1 to I12 in CI: I1 to I11 are 101 tests of `make check`, none skipped. I12 never ran in CI; it
     does from this branch on (`docs/decisions/0024-upstream-check-in-ci.md`). Locally `pytest -m upstream` gives
     2 passed (Python 3.12.8, macOS); on Linux with Python 3.11 its first run is the check of the pull request.
  2. The English demo in real time on an H200: frame time p90 65.35 to 72.31 ms of 80 ms and a real-time factor
     at p90 of 0.817 to 0.904 in three paced sessions (`docs/reports/M0-10-english-baseline.md`). One p99 is
     80.63 ms, and every paced session has a stall near frame 25.
  3. Every [Inferred] item is listed: 16, of which 11 are still unknown, 8 with the task that settles them and 3
     that no task can settle (items 1, 11, 12).
  4. Defaults: `long_gap="ss_se"` (0022), `content_mask` on (`docs/reports/M0-12-japanese.md`), an H200 host of
     8 cores and 128 GiB at $6.39 an hour and a cold start of 3.5 minutes (M0-10).
- Money (`docs/reports/costs.md`, and the bill read at 03:21 UTC on 2026-12-04): $4.24 billed. The open tasks of
  tranche 1 are planned at $320 (`tasks/tasks.json`: M1 $185, M1b-05 and M1b-07 $35, M2-05 to M2-07 $100),
  together $324.24, below the about $460 of the plan. The owner's limit for December is $90.
- Five results contradict the plan (the round trip of 41.2%, the frame time against the gate of M6, candidate D,
  the reference of the character error rate, the density table). None is a condition of this gate; the report
  carries the first four as risks and the fifth as an open measurement of the gate of M1, each with a named
  measurement.

## Options

1. Approve: M1 starts, each task within its planned amount and the month within $90.
2. Hand the gate to the owner and wait: M1 waits; only tasks without the gate as a dependency go on.
3. Approve the gate but not the spend plan: the tasks of M1 without a GPU start and its GPU tasks wait.

## Decision

Option 1, on one condition: the CI check `check` of the pull request that carries the report is green. That run
is the proof of condition 1 for I12, and without it the gate is handed over (option 2). All four conditions pass,
so no failing condition is covered by a decision, and nothing in the plan for tranche 1 needs money beyond it.

The approval covers the gate of M0 and the spend plan for the rest of tranche 1: the planned amounts of the open
tasks, each task within its own, and GPU work stopping before a job that could take December above $90. It does
not cover tranche 2 (M2-04), any deployment, any license, a higher limit for the month or a provider budget, GPU
spending for M2 (not switched on in the owner's prompt), or the recomputed allowances of the report (about $470,
$800 and $590), which are estimates and no permission to spend.

## Consequences

- M0-14 becomes `done` with the merge and M1-01 can start. At their planned amounts M1-02 to M1-09 fit into
  December ($59.24 at most). A GPU job of M1-10, M1-11 or M1-14 starts only if the month's total so far plus the
  most the job can cost (its absolute deadline times the hourly price of its container at its limits, with the
  limits equal to the request) is at most $90; the estimate of its smoke run is not the measure. If the estimate
  does not fit inside that bound, GPU work stops and the task is handed over with the estimate.
- No human has listened to the English demo or read the Japanese replies; the approval rests on recognizers and
  counts where the plan asked for an ear (issue #51 collects what a human should still hear).
- The risks R1 and R15 of spec 08 go into M1 and M2 open: the format differs from the authors' stream in three
  known places, and candidate D may miss the frame time of M6. D's share of the $60 of M1-14 is spent before
  M2-07 measures it.

## How to undo

Set M0-14 back to `waiting` in `docs/guide/STATUS.md` and write what is wrong in issue #14; the loop of
`AUTOPILOT.md` then starts no task that depends on the gate. Stop running GPU jobs with `modal app stop`. What
M1 has spent by then stays spent; code and data it produced stay valid unless the objection is to a default of
the format (decisions 0022 and 0023 say what a change costs).

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
