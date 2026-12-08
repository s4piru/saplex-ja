# M6-03 Load, cap and device tests

Status: the scripts are built and tested without a deployment; every number below waits for the owner's session
on the deployed paper engine (after the session of `docs/reports/M6-01-live.md`).

## What was built

| Part | What it does |
|---|---|
| `SAPLEX_DAY_CENTS`, `SAPLEX_MONTH_CENTS`, `SAPLEX_VISITOR_SESSIONS` | a deployment names the limits of the ledger for a test; empty is the limit of spec 07 |
| `smoke_deploy.py visit --count N --dropouts 0.02` | N sessions, one behind the other, each failed if more than 2% of the agent's audio is lost at the loudspeaker |
| `smoke_deploy.lost` | the queue of the page's playout as a model: the time it was empty, the 60 ms of silence behind that, and the audio dropped beyond 240 ms; equal to the worklet run on six packet lists, no browser |
| `smoke_deploy.py refused --reason budget` | a request that admission must refuse, with the gateway alone running before it and no container in the 20 s after it |

A lease of the paper engine in `us` reserves 152 cents and is billed the time it held the slot, the idle 180 s and
the end, at $7.35 an hour: about 55 cents for 60 s on a warm worker, about 80 for 20 s behind a cold start. The
limits of spec 07 (736 cents a day, 2 sessions a visitor) would end a load test early.
`reconcile_billing.py` takes `--engine` (the worker's bill is 1.28 times the H200's); it holds the check of the
bill that M1b-07 left to this session (decision 0067).

## The owner's session

After the session of `docs/reports/M6-01-live.md`, with its profile, secrets, variables and page; `ORIGIN` is the
origin of the page (for a phone a page over https: a phone gives no microphone to another). The reset of the
store is `DELETE FROM lease; DELETE FROM period; UPDATE slot SET lease_id = NULL;`.

1. The cap of a day. Reset the store. `SAPLEX_OPEN=1 SAPLEX_ORIGINS=$ORIGIN SAPLEX_ENGINE=paper_ja
   SAPLEX_DAY_CENTS=160 modal deploy --strategy recreate -m saplex.serve.cloud_app`, then
   `python scripts/smoke_deploy.py visit "$GATEWAY" --origin $ORIGIN --seconds 20` (admitted: 152 reserved). Wait 4
   minutes (the worker is gone), then `python scripts/smoke_deploy.py refused "$GATEWAY" --origin $ORIGIN`: what
   the first was billed and 152 more are beyond 160, so `budget`, and no container starts.
2. The cap of a month: reset the store, then step 1 with `SAPLEX_MONTH_CENTS=160` in place of `SAPLEX_DAY_CENTS`.
3. Reset the store and wait 4 minutes and for the next UTC hour: `date -u +%Y-%m-%dT%H > ~/saplex-since`. From
   here on no reset and no `smoke_deploy.py worker`: the bill is compared with these leases.
4. Load: step 1's deploy with `SAPLEX_DAY_CENTS=2000 SAPLEX_VISITOR_SESSIONS=25`, then `python
   scripts/smoke_deploy.py visit "$GATEWAY" --origin $ORIGIN --seconds 60 --count 20 --dropouts 0.02` (about 35
   minutes and $4 of GPU). Paste its lines and `modal app logs saplex-demo | grep -E "steps:|conversation:"`.
5. Devices, on the same deployment (one visit each, 3 minutes, headphones and loudspeaker): iOS Safari and
   Android Chrome. Note for each: the microphone prompt and check, whether the agent is heard and answers, gaps,
   what a locked screen or a call does, the sample rate of the device (44.1 or 48 kHz).
6. Close (step 9 of M1b-05 with `SAPLEX_ENGINE=paper_ja`), then step 13.
7. Two hours later or the next day: `MODAL_PROFILE=saplex-demo modal billing report --for 'this month'
   --resolution h --show-resources --json > /tmp/bill.json`, `read -rs SAPLEX_LEDGER_DSN && export
   SAPLEX_LEDGER_DSN`, `python scripts/reconcile_billing.py /tmp/bill.json --engine paper_ja --since "$(cat
   ~/saplex-since)"`. Paste what it prints.

## Results (to fill)

| Check | Gate | Seen |
|---|---|---|
| Cap of a day: the second request | `budget`, no container | |
| Cap of a month: the second request | `budget`, no container | |
| 20 sessions: ended with `end`, lost audio per session (largest) | dropouts <= 2% | |
| Step time over the 20 sessions, p95 (largest) | | |
| iOS Safari | notes | |
| Android Chrome | notes | |
| The ledger beside the bill (the last line of step 7) | `matches` | |
