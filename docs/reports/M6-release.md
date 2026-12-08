# M6-04 Release

Issue #140. **Prepared; the release is the owner's**: the sessions of M6-01 and M6-03, the approval of the
licenses and of the page, the host of the page and the public deployment. This branch holds the branches of
M6-01 (#132) and M6-03 (#136): deploy from a checkout of it, and merging its pull request merges all three.

## Checklist

| Item | State | Where |
|---|---|---|
| Model and revision | `saplex-ja`, `M4-03/20261208T112843Z`: stage 4b and talker v1 (decision 0069) | `configs/serve/profile_ja.yaml` |
| Model card with the measured numbers and limits | written | `MODEL_CARD.md` |
| Licenses and NOTICE | written from the table of spec 08; **the owner confirms every license** | `NOTICE` |
| Weights | not published: the owner has not decided to | |
| Page text | the page names the model and its revision as the worker reports them; the start now says "3 分ほど" (the paper engine starts in 2.7 to 3.5 minutes); **the owner approves the text** | `web/site/index.html` |
| Host of the page | **the owner's choice**: any static host; its origin goes to `SAPLEX_ORIGINS`, the gateway's address to `SERVER` and the site key of a Turnstile widget for that host name to `SITE_KEY` in `app.js`, the widget's secret key to the Modal Secret (steps 4 and 5 of `M1b-05-deploy.md`) | `M1b-05-deploy.md` |
| Frame time | p95 65.6 to 71.8 ms in three containers, accepted (decision 0070) | `M6-01-live.md` |
| Conversations of several turns (E11, offline) | dev voices 25 of 30 answered, 4 turns inside the question; a voice the model has not heard 38 of 40, delay p50 1.04 s; the target (0.9 at every turn, 1.0 s) needs training. Through the worker and through the page in one container: every turn answered in 23 conversations, delay p50 0.48 s (dev voices) and 0.96 s (the other voice); a real microphone is **open: the owner's session** | `M6-06-turns.md`, `M6-08-conversations.md` |
| A 3-minute conversation, latency in the browser, cold start | **open: the owner's session** | `M6-01-live.md` |
| Caps, 20 visits, devices, the ledger against the bill | **open: the owner's session** | `M6-03-tests.md` |
| Rollback to the baseline | the same deployment with `SAPLEX_ENGINE=llm_jp_moshi`; both engines pass the tests of `tests/serve/test_cloud_app.py`; **open: once on the deployed stack**, after step 7 of the M6-03 session has read the bill: step 9 and step 10 of `M1b-05-deploy.md` with that engine, then step 13 (about $0.10) | |

## Limits of the public demo (spec 07; the defaults of the code)

| | |
|---|---|
| A conversation | at most 3 minutes; ends after 45 s without the user's voice |
| A visitor | 2 sessions a day |
| Cap of a day, of a month (ledger) | $7.36 (60 minutes of the H200), $40 (`SAPLEX_MONTH_CENTS=4000`; the ledger's own default is $100) |
| Usage limit of the demo workspace | $42.50 a month, set by the owner |
| To stop it | `MODAL_PROFILE=saplex-demo modal app stop saplex-demo -y`; or deploy with `--strategy recreate` and without `SAPLEX_OPEN=1`, which refuses every new visitor (step 9 of `M1b-05-deploy.md`) |

## What a visit costs: a cold start per visit against open hours (estimate, nothing built or changed)

The H200 with 8 cores and 128 GiB in `us` costs $7.35 an hour. A worker stops 180 s after its last session.

| Mode | A visit | A day | A month |
|---|---|---|---|
| Cold start per visit (as built): 155 s start, 180 s conversation, 180 s idle, 20 s end | $1.09 alone; $0.40 when the next visitor comes within 180 s; the first waits about 3 minutes | $0 without visitors; the cap admits about 6 visits alone ($6.55) | at most $40: about 36 visits |
| Open hours, 1 hour a day: one worker kept warm, visitors one after another | $2.57 with 3 visits, $1.10 with 7, $0.43 with 18 (the hour is full) | $7.71, visitors or not | $231 at 30 days |
| Open hours, 2 hours a day | $5.02 with 3 visits, $2.15 with 7, $0.42 with 36 | $15.06 | $452 |

Open hours are cheaper per visit from about 7 visits an hour on, and no visitor waits. They need code that keeps
a worker warm and a higher cap of the day; a month of them is above the ledger's $40 and above the workspace's
$42.50 after 6 days (1 hour) or 3 days (2 hours).

## The owner's steps

1. The sessions of `M6-01-live.md` and `M6-03-tests.md`, then the rollback; fill their tables.
2. Read `MODEL_CARD.md`, `NOTICE` and the page; approve or change them.
3. Merge this pull request. Make the Turnstile widget for the host name of the page, put the page on its host,
   then the public deployment: `SAPLEX_OPEN=1 SAPLEX_MONTH_CENTS=4000
   SAPLEX_ORIGINS=<origin of the page> SAPLEX_ENGINE=paper_ja modal deploy --strategy recreate -m
   saplex.serve.cloud_app` in the demo workspace.
