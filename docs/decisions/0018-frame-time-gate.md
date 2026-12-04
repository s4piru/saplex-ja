# 0018 The frame-time gate of M6 stays as it is, and our engine is first measured against it in M2-07

## Context

- The gate (spec 00, M6): frame time p95 <= 68 ms and p99 < 80 ms. The 68 ms are 85% of the frame of 80 ms (plan,
  section 9.4, test 2), a starting value that the plan wants revisited after the measurements of M0 (section 3).
- What it protects: the relay never makes up lost time (`0006-relay-pacing.md`). A step of 60 ms and one of 79 ms
  are both on time; every millisecond above 80 ms stays as lateness until the session ends, and once they sum to
  340 ms (the limit of 400 ms less the 60 ms a frame waits for its last packet) the relay closes the session. The
  12 ms below the frame are room for a slower host, the sends of the relay and the network.
- Measured (`docs/reports/M0-10-english-baseline.md`): the authors' engine with their own talker on an H200, three
  sessions of 44 to 47.5 s on three hosts. At real-time pace p95 68.31, 67.52 and 73.44 ms and p99 72.69, 80.63
  and 77.21 ms: one session meets the p95 and two meet the p99. Unpaced, all three meet both. Outside the stall
  of `0020-late-frame.md` the paced sessions are late by 0 to 109 ms in 180 s.
- Derived in the same report: with a talker step of 14.5 ms (candidate D, M0-13) in the place of the authors' 7.4
  to 7.6 ms, the paced p95 is 74.5 to 80.2 ms and the paced p99 79.6 to 87.7 ms, and the unpaced p95 is 68.01 to
  73.82 ms: no session meets the p95, paced or not. Outside the stall the paced sessions would be late by 53 to
  277 ms in 180 s, of the 340 ms.
- Limits of that evidence: one day, hosts that differ by 6 ms at the median, a sampler running in the container,
  paced sessions 3.6 to 5.5 ms slower than unpaced ones for no known reason, and a codec that takes 23.5 to
  27.6 ms without CUDA graphs. The upstream weights are for the verification of M0 only (spec 08), so the
  reference cannot be measured again later.

## Options

1. Keep the gate and judge it with our own engine.
2. Restate it now: a higher p95, a bound relative to the upstream engine, or the lateness of a session in the place
   of the percentiles.
3. Change the GPU or the engine path now.
4. Train a talker with fewer layers first.

## Decision

Option 1, with the first measurement moved forward from M6-01 to M2-07. The gate keeps both numbers.

- Three sessions with those disturbances do not show that 68 ms cannot be met: unpaced, the authors' engine with
  their own talker meets it. With candidate D the derivation misses it unpaced too, but that is a derived number
  on an engine whose codec runs without CUDA graphs, not a measurement of ours.
- A looser gate would accept, before one number of our own engine exists, a frame in which candidate D leaves
  at most 5.5 ms below 80 ms at p95, and nothing on the slowest host. A bound relative to the upstream engine
  could not be checked after M0.
- Options 3 and 4 spend money or reorder the training on a derived number. The order of the candidates is not
  the choice among them: M1-14 trains all four and chooses with speed as a criterion.
- It costs nothing now.

## Consequences

- Spec 05, "Budgets next to the thinker": what a talker's step may take of a frame, from the sessions of M0-10.
- `tasks/tasks.json`: M1-14 sets the step of every candidate against that budget. M2-07 records the frame time of
  our engine on the H200 at real-time pace (p50, p90, p95, p99, the components, the milliseconds above 80 ms
  summed over the session) and writes a report; unpaced, the authors' engine read 5.3 to 7.3 ms lower at p95, so
  an unpaced result below 68 ms would not show that the gate is met. M6-01 measures the same through the relay at
  real-time pace, where the gate is judged.
- If M2-07 finds the p95 above 68 ms, the gate review of M2 (M2-08) has a measured number to choose between a
  faster path (the codec with CUDA graphs is untried), another candidate and another value of the gate.

## How to undo

Change the two numbers in the gate of M6 (spec 00, the plan's sections 3 and 9.4, and in `tasks/tasks.json` the
gate of M6 and "Done when" of M6-01, then `python scripts/render_guides.py`). Then recompute the frame budget of
spec 05, "Budgets next to the thinker": its 2.3 to 8.0 ms are the 68 ms minus the paced p95 of a frame without the
talker's step (60.0 to 65.7 ms).

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
