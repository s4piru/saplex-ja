# 0021 The demo runs on demand; opening hours only say when admission is open

## Context

- The plan leaves open whether the demo starts its GPU on demand or keeps it running during opening hours
  (section 15, item 1; section 9.4). The owner deploys and sets the real caps; this record fixes what the code and
  the cost model assume until then.
- Measured for the paper engine on an H200 (`docs/reports/M0-10-english-baseline.md`): $6.39 an hour, a cold start
  of 2.7 to 3.5 minutes, $1.01 for an isolated visit and $0.32 for one that follows another. For the baseline on
  an A10 (`docs/reports/M1b-02-baseline.md`, spec 07): $1.31 an hour, $0.17 for an isolated visit with an assumed
  cold start of 2 minutes (the model loaded in 18 to 29 s; M1b-05 measures the start).
- A day with N isolated visits costs N x $1.01 on the H200 and N x $0.17 on the A10. A container kept warm costs
  $6.39 or $1.31 an hour whoever comes: as much as 6.3 or 7.5 isolated visits an hour, which is as many as fit
  into an hour. On demand therefore costs at most what a warm window of the same hours costs (give or take the 3
  idle minutes after the last visit), and nothing while nobody comes.
- The ledger books leases: every reservation covers the cold start, the ticket, the session, the idle time and
  the teardown, and its caps are 60 GPU-minutes a day and $100 a month (spec 07). That is 6 isolated visits a day
  on the H200 and 7 on the A10. Two warm hours of an H200 are $12.78, twice the daily cap, and in no lease.
- What is built assumes on demand: admission calls `warm` only for the lease that holds the slot, and `is_open`
  only refuses requests. The stop of the GPU after 180 s idle is not built yet: it is step 1 of M1b-05.

## Options

1. On demand for both engines; opening hours stay a switch of admission.
2. Opening hours with a container kept warm for the announced hours.
3. On demand for the baseline and warm hours for the paper engine, whose first visitor waits about 3 minutes.

## Decision

Option 1, for the baseline demo of M1b and for the paper engine of M6. With few visitors it is the cheapest mode,
with many it costs what a warm container costs, and every GPU second belongs to a lease, so the caps of the ledger
bound the spend. The price is the wait of the first visitor, which the page shows and the lease already covers.
Options 2 and 3 need a booking of warm time in the ledger that does not exist. The caps of spec 07 stay as they
are ($100 a month and 60 GPU-minutes a day in the ledger, $120 for the workspace): nothing measured asks for
another value, and the owner sets the real ones at deployment.

## Consequences

- Spec 07, "Operating mode": the default and what opening hours mean. The plan (sections 9.4 and 15, item 1) and
  the report of M0-10 name this record. No code and no task changes.

## How to undo

For one announced event the owner can keep the GPU class warm by hand at deployment; that time is outside the
ledger and comes off the caps by hand. As a mode it needs a reservation of the warm hours in the ledger, the
schedule behind `warm`, and new rows in "Limits" and "Cost model" of spec 07.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
