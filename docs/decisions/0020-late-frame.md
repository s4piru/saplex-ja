# 0020 The relay gives the late frames near frame 25 no grace; what is slow once belongs in `open` or `start`

## Context

- Every paced session of M0-10 has two to four slow frames two seconds after its start, one of them 219 to 392 ms
  long; above 80 ms they sum to 188.6 to 405.5 ms (`docs/reports/M0-10-english-baseline.md`, "The kept files, read
  again for the open points"). Our relay never makes up lost time and closes a session whose steps have run 340 ms
  over (its limit of 400 ms less the 60 ms a frame waits for its last packet; spec 07, `0006-relay-pacing.md`):
  behind it one of the four sessions would have ended there, and the other three would have kept 100 to 151 ms
  for the rest of their time.
- Those sessions ran through the authors' server. Their four offline sessions drive the same engine without it,
  and their largest step is 80.1 to 94.1 ms.
- In the slow frames the codec and the talker are slow in turn and the thinker hardly: the process is held, not
  one model. The authors' microphone check (every 25 frames; its first run imports `scipy.signal`) is created and
  called in `serving/realtime/server.py` only. `paper_ja` wraps their engine, not their server (spec 07). This is
  a reading of code and timings, not a measured cause.
- Apart from it every session, offline too, has one thinker step of 51 to 63 ms at its first word piece.
- The baseline engine needs no grace: its slowest step took 49.0 ms on the A10 (`docs/reports/M1b-02-baseline.md`).

## Options

1. Change nothing in the relay, measure our own engine, and move what is slow once into `open` or `start`.
2. A grace period: the relay does not count the lateness of the first seconds.
3. Raise the limit of 400 ms.

## Decision

Option 1. The stall was not seen in the engine that we will serve, and by the code it cannot come from there.
Options 2 and 3 loosen the one rule that ends a session behind a slow engine, for the baseline too, to cover
something our stack may not have. The engine contract already has the place for a warm-up: `open` and `start` run
before `ready`, as `0011-baseline-first-frame.md` used them. It costs nothing now.

## Consequences

- Spec 07, "Engine interface": what an engine does slowly once, it does in `open` or `start`.
- `tasks/tasks.json`: M2-07 reports the largest step of a session and its frame and moves a step that is slow
  once before `ready`. M6-01 measures through the relay, over 180 s, the milliseconds above 80 ms against the
  340 ms.

## How to undo

A grace period is a change of the rule `stale` in `saplex.serve.relay`, of "Pacing" in spec 07 and of decision
0006. It needs a measurement of our own engine that shows a late early frame which `open` and `start` cannot take.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
