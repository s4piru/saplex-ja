# M1b gate review

Written on 2026-12-08 (UTC) by the coding agent, on what exists. **Verdict: approved by the coding agent under
the owner's delegation (`docs/decisions/0068-m1b-gate-approved.md`), with two of four conditions carried to the
sessions of M6; the owner can overturn it.** The baseline demo is not opened: nothing is public, and the app of
the fourth session is stopped.

## The four gate conditions (`docs/guide/M1b.md`)

| # | Condition | Evidence | Result | Next step |
|---|---|---|---|---|
| 1 | A 3-minute Japanese conversation with the baseline works from a real browser | Fourth session (`M1b-05-deploy.md`): Chrome with a real microphone held the deployed stack for 180 s to `deadline`, at most 144 ms late, 0 frames left out, with the fake engine. The baseline answered `smoke_deploy.py worker` in three cold starts (43.6, 43.4, 179.0 s; each `end`). No browser has talked to the baseline. | not met as written | the 3-minute conversation from the browser is held on the engine that goes public (`M6-01-live.md`, step 6) |
| 2 | A request without a ticket does not start the GPU | Deployed: a request and a WebSocket handshake without the proxy token are answered 401 and start 0 containers (`worker`); after the closed deploy the gateway answers `{"reason": "origin"} 403`. Tests: no connection to the worker before a ticket is redeemed; a refused visitor never reaches the worker (`tests/serve/test_gateway.py`) | met | |
| 3 | Queueing, disconnects, budget exhaustion and the cap are reproduced without a GPU | `tests/serve/` on the fake engine and SQLite: the queue moves and is full for a seventh visitor, a lease that is not polled for 30 s loses its place, an abnormal exit is reaped at the deadline, a reservation above the cap is refused, the quota of a visitor. On Modal without a GPU: `check_stack.py`, every line `ok` | met | the caps on the deployed paper engine: `M6-03-tests.md`, steps 1 and 2 |
| 4 | Billed amount of one test session matches the ledger | `visit` with the fake engine: the lease is settled, 1 cent. `scripts/reconcile_billing.py` is built and tested on a made-up bill; no bill of the provider has been set beside the ledger (M1b-07 skipped as a session, decision 0067) | not measured | `M6-03-tests.md`, step 7 |

## What M1b made

| | |
|---|---|
| Stack | relay, admission and ledger, gateway and worker as two Modal Servers, the page (`web/site`), the fake engine and LLM-jp-Moshi-v1 as engines (PRs #33, #36, #40, #47, #37) |
| Deployed, then stopped | four sessions in the workspace `s4piru-demo` (usage limit $42.50), the last one passing every step |
| Measuring | `?measure` on the page and `scripts/reconcile_billing.py` (PR #130), not yet run on a device or a bill |

## Soft launch

Not taken: opening anything to the internet is the owner's, and the plan opens the demo once, in M6, with the
paper engine. The page and the limits stay as they are; the rollback of M6-04 uses the baseline engine.
