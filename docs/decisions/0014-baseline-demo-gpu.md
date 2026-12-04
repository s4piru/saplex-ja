# 0014 The baseline demo runs on an A10, and no further offline run is made before the sessions

## Context

- One step of the baseline engine (`docs/reports/M1b-02-baseline.md`, 303 frames per GPU; a frame lasts 80 ms):
  77.5 ms on an L4 (fastest 76.4 ms, slowest 80.2 ms, 1 step above 80 ms; 75.1 ms in a second container) and
  48.1 ms on an A10 (slowest 49.0 ms, none above 80 ms). Both have 5.2 to 5.3 GiB of GPU memory free.
- The relay never makes up lost time (`docs/decisions/0006-relay-pacing.md`): frames of 81 ms in all would end a
  session as `stale` after 32 s (arithmetic from the rule, not a measurement; same report). The measured step is
  the engine alone, without the relay's work in a frame.
- Price (`locks/prices.json`, 4 cores and 16 GiB): $1.06 an hour for the L4 and $1.31 for the A10, which is $0.14
  and $0.17 for an isolated visit, or about 700 and about 570 isolated visits for $100 (spec 07).
- In both runs the reply did not end within the 20 s of silence. The relay ends a session after 45 s without user
  speech and at its cap of 180 s (spec 07, "Limits"), whatever the model does.
- The owner's listening note for issue #41 names the A10 reply for a mispronounced 図書館. It does not weigh
  against the A10: the word is in the text of the L4 run only, and one sampled reply per GPU compares no GPUs
  (`docs/decisions/0013-baseline-moshi-version.md`).
- Issue #41 asked the owner whether the L4 should be tried in a session first and whether a run with 60 s of
  silence on the A10 (about $0.10 billed) is wanted. The owner delegated both on 2026-12-04.

## Options

1. The A10 from the start.
2. The L4 first, in the sessions of M1b-07, and the A10 if they end as `stale`: $0.25 an hour less, at the price of
   a round of sessions that may end as `stale` (the L4 leaves 2.5 ms and the relay's share of a frame is not
   measured).
3. For the silence: a run with 60 s of silence on the A10 now, or no run.

## Decision

- The A10, and the L4 is not tried in a session first. The L4 leaves 2.5 ms of a frame to the relay, two of its
  containers differ by as much (2.4 ms), and what fails is the whole session. The A10 leaves 31.9 ms and costs
  $0.03 more for an isolated visit.
- No run with 60 s of silence now. No limit and no line of code waits for its result: the relay ends the session
  by its own two rules.

## Consequences

- Spec 07, cost model: the baseline demo runs on the A10. `design-plan.md` names the A10 in five places: the
  summary, the row of M1b in the milestone table, the worker in the diagram of 9.1, the sentence under it and the
  row of the demo stack in 10.1. M1b-05 builds the worker for it.
- The spending table of the plan still counts 20 hours of demo development on the L4; on the A10 they cost $5
  more, inside the planned spend of M1b-05 ($15) and M1b-07 ($20).
- How long the model speaks into silence stays unknown. No task is planned to measure it and nothing waits for it;
  a session in which the user stays silent would show it, up to the relay's 45 s.

## How to undo

- The GPU: give the worker of M1b-05 `gpu="L4"` and change the sentence of spec 07 and the five places of
  `design-plan.md` named under Consequences back; M1b-07 then shows the share of frames above 80 ms.
- The silence: set `SILENCE = 60` in `scripts/measure_baseline.py` and run
  `modal run scripts/measure_baseline.py --gpu A10` (803 frames, about $0.10 billed).

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
