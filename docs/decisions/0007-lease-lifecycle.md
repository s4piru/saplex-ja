# 0007 The queue lives in the ledger, and a lease that does not end with a session is billed its reservation

Numbers 0001 to 0003 are assigned to M1-03, M1-14 and M1b-05, 0004 to 0006 to M0-09, M0-13 and M1b-03.

## Context

- Spec 07 named seven states of a lease and three calls of the ledger. It did not say who moves the queue, what a
  lease costs that is cancelled or reaped, or where the single use of a ticket is kept.
- The start of the GPU cannot be taken back: once it is asked for, the container boots, idles for 180 s and is
  billed, whether the visitor stays or not. And a visitor who leaves a queue tells nobody.

## Decision

- The queue is the set of leases in state `queued`, and it moves on a poll of its first lease. A queued lease that
  is not polled for 30 s is dropped. The slot is claimed, and the engine asked to start, only in a request of the
  visitor who gets it (`reserve` or `poll`), never on behalf of somebody who may have left.
- A session that the relay ends is billed by the wall-clock seconds from the claim of the slot. A lease that held
  the slot and is over in any other way (cancelled, reaped) is billed its whole reservation; a lease that only
  waited is billed nothing.
- The single use of a ticket is the step `reserved -> active` of its lease in the store: there is no table of
  tickets. The states are `queued`, `reserved`, `active` and `settled`; whether the engine is starting or ready is
  asked of the engine (`warm`) and not stored.
- Every transaction first writes to the row of the slot, which makes the others wait, and then reaps.

## Consequences

- A visitor who leaves the queue holds it up for at most 30 s and costs nothing. One who leaves after taking the
  slot costs the worst case and keeps the slot until a DELETE or the deadline of the lease.
- For a start that is cancelled the ledger never counts less than the provider bills. It counts more when the GPU
  was warm already; M1b-07 compares the two.
- The ledger needs a store that a DB-API connection reaches, with transactions that read and then write (READ
  COMMITTED is enough) and `?` as the parameter mark. A managed PostgreSQL fits behind a thin adapter for the
  parameter marks; a store that only takes batches of statements (Cloudflare D1) does not. M1b-05 chooses (0003).

## Status

Accepted on 2026-12-03 (M1b-04). To be looked at again with the billed amounts of M1b-07.
