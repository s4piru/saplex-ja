# M6-03 Load, cap and device tests

Status: the scripts are built and tested without a deployment; every number below waits for the owner's session
on the deployed paper engine (after the session of `docs/reports/M6-01-live.md`).

## What was built

| Part | What it does |
|---|---|
| `SAPLEX_DAY_CENTS`, `SAPLEX_MONTH_CENTS`, `SAPLEX_VISITOR_SESSIONS` | a deployment names the limits of the ledger for a test; empty is the limit of spec 07 |
| `smoke_deploy.py visit --count N --dropouts 0.02` | N sessions, one behind the other, each failed if more than 2% of the agent's audio is lost at the loudspeaker |
| `smoke_deploy.lost` | the page's playout as a model: a packet later than the 60 ms that wait is a gap; beyond 240 ms waiting the oldest audio is dropped [Inferred: the model, not a browser] |
| `smoke_deploy.py refused --reason budget` | a request that admission must refuse, and no container in the 20 s after it |

A lease of the paper engine in `us` reserves 152 cents and a session of 60 s is billed 54 (60 s, the idle 180 s and
the end at $7.35 an hour), so the limits of spec 07 (735 cents a day, 2 sessions a visitor) end a load test early.

## The owner's session

With the profile, secrets and variables of `docs/reports/M1b-05-deploy.md`; `ORIGIN` is the origin of the page.
The store is reset before steps 1, 3 and 4 (`DELETE FROM lease; DELETE FROM period; UPDATE slot SET lease_id = NULL;`).

1. Load: `SAPLEX_OPEN=1 SAPLEX_ORIGINS=$ORIGIN SAPLEX_ENGINE=paper_ja SAPLEX_DAY_CENTS=2000 SAPLEX_VISITOR_SESSIONS=25
   modal deploy --strategy recreate -m saplex.serve.cloud_app`, then
   `python scripts/smoke_deploy.py visit "$GATEWAY" --origin $ORIGIN --seconds 60 --count 20 --dropouts 0.02`
   (about 35 minutes and $4 of GPU). Paste its lines and the lines `steps:` and `conversation:` of the log.
2. Close (step 9 of M1b-05 with `SAPLEX_ENGINE=paper_ja`).
3. The cap of a day: deploy as in step 1 with `SAPLEX_DAY_CENTS=160` and no `SAPLEX_VISITOR_SESSIONS`; one
   `visit --seconds 20` (admitted: 152 reserved), then `python scripts/smoke_deploy.py refused "$GATEWAY" --origin
   $ORIGIN` (the second lease would make 197 of 160 cents: `budget`, and no container starts). Close.
4. The cap of a month: the same with `SAPLEX_MONTH_CENTS=160` and no `SAPLEX_DAY_CENTS`. Close; step 13 of M1b-05.
5. Devices, on the open page with the paper engine (one visit each, 3 minutes, headphones and loudspeaker):
   iOS Safari and Android Chrome. Note for each: the microphone prompt and check, whether the agent is heard
   and answers, gaps, what a locked screen or a call does, the sample rate of the device (44.1 or 48 kHz).

## Results (to fill)

| Check | Gate | Seen |
|---|---|---|
| 20 sessions: ended with `end`, lost audio per session (largest) | dropouts <= 2% | |
| Step time over the 20 sessions, p95 (largest) | | |
| Cap of a day: the second request | `budget`, no container | |
| Cap of a month: the second request | `budget`, no container | |
| iOS Safari | notes | |
| Android Chrome | notes | |
