# 0006 The relay counts lateness on the sample clock of the mic stream and never makes up lost time

Numbers 0001 to 0003 are assigned to M1-03, M1-14 and M1b-05, 0004 and 0005 to M0-09 and M0-13.

## Context

- Spec 07 said that the relay closes when the oldest unread input is more than 400 ms old and that it never
  replays late input fast. It did not say on which clock the age is counted, nor what follows when the relay
  itself loses time.
- `engine.step` runs on the event loop. While a step runs, packets queue in the server unseen. Counted from their
  arrival at the relay they would look fresh, and an engine slower than real time would never be closed.

## Decision

- Sample `n` of the mic stream is due at `origin + n / 24000`, where `origin` is the smallest
  `arrival - first_sample / 24000` over the packets received so far. Input is stale when the oldest sample that
  the engine has not read was due 400 ms ago.
- The engine reads one frame per frame time and never sooner. After a wait for input, or after a step and its
  sends that took longer than a frame time, the frame times count on from that moment.

## Consequences

- Delay counts wherever it arises: in the network, in a queue of the server, in the engine, and in the browser
  (a capture that stalls; a clock that runs 0.1 % slow is 180 ms in 180 s).
- An engine that overruns now and then only ever falls behind. On the fake clock, steps of 50 ms of which every
  tenth takes 100 ms end a session as `stale` after 14.0 s, and with every fiftieth after 72.4 s
  (`docs/logs/M1b-03.md`). M1b-05 decides where the engine runs and M1b-07 measures the share of steps above
  80 ms; if a real engine overruns, the bound of 400 ms or this rule has to change.
- The same rule bounds the buffer: a ring of 400 ms and one packet.

## Status

Accepted on 2026-12-03 (M1b-03). To be looked at again with the measurements of M1b-07.
