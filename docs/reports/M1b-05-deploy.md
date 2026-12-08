# M1b-05 Deployment of the demo stack

## Purpose

Put admission, the relay and the GPU worker on Modal, show that the GPU cannot be started from outside, and measure
the cold start of the baseline.

**State on 2026-12-03: built, not deployed.** Deploying anything that the internet can reach is the owner's step
(`CLAUDE.md`). This report is the hand-over: what was built and checked without a deployment, every command of the
owner's session in order with what it costs, and the empty tables for its results. The "Done when" of the task,
the checks and the measured cold start of the baseline, is **open** until that session has run.

## What was built

```mermaid
flowchart LR
    V[Visitor's browser<br/>static page + Turnstile widget] -->|"HTTPS POST/GET /api/session<br/>WSS /ws, ticket in hello"| GW
    subgraph M[Modal app saplex-demo]
        GW["Server Gateway, public<br/>1 core, 1 GiB, at most 1 container in us-east<br/>ends 300 s after its last HTTP request<br/>admission + front of the relay"]
        WK["Server Worker, proxy token only<br/>the conversation beside the engine<br/>at most 1 container in us, ends 180 s after its last HTTP request<br/>fake: 1 core, 1 GiB / baseline: A10, 4 cores, 16 GiB"]
        VOL[(Volume saplex-models<br/>read-only)]
        GW -->|"GET (warm, and every 30 s of a conversation)<br/>one WSS per conversation<br/>Modal-Key, Modal-Secret"| WK
        WK --- VOL
    end
    GW -->|"transactions, SAPLEX_LEDGER_DSN"| DB[(PostgreSQL<br/>ledger)]
    GW -->|"token of the bot check"| TS[Turnstile siteverify]
```

| Part | File | What it is |
|---|---|---|
| Modal app | `src/saplex/serve/cloud_app.py` | the two Servers and their images; the only module that imports `modal` |
| Gateway | `src/saplex/serve/gateway.py` | `build(...)`: admission, the front of the relay, `warm`, bot check, opening hours, cost, sweep |
| Worker link | `src/saplex/serve/worker.py`, `gateway.forward` | `worker_app` holds the conversation in the worker; the gateway passes the messages on both ways (decision 0061) |
| Store | `src/saplex/serve/store.py` | the ledger on PostgreSQL through psycopg |
| Checks | `scripts/smoke_deploy.py`, `scripts/check_stack.py` | `worker` and `visit`, run from outside; the stack in one container, without a deployment |

Design and reasons: `docs/spec/07-serving.md` ("Deployment", "Worker link"),
`docs/decisions/0012-demo-on-modal-servers.md` (two Modal Servers instead of a web function or a sandbox),
`docs/decisions/0061-relay-beside-the-engine.md` (the conversation in the worker, after the session of 2026-12-07),
`docs/decisions/0062-regions-and-servers-that-stay.md` (the regions, and Servers that outlast a session) and
`docs/decisions/0003-ledger-store.md` (the store: a proposal that waits for the owner).

## Settings and secrets, by name

No workspace, environment or address is written in the code. The workspace and the environment are those of the
Modal profile of the command; the addresses are given to the smoke script as arguments.

| Name | Kind | Where it lives | Value |
|---|---|---|---|
| `SAPLEX_ENGINE` | setting | environment of `modal deploy` | `fake` (unset) or `llm_jp_moshi` |
| `SAPLEX_OPEN` | setting | environment of `modal deploy` | `1` opens admission; anything else, or unset, is closed |
| `SAPLEX_HOURS` | setting | environment of `modal deploy` | opening hours in Japan time, `19:00-23:00`; unset is the whole day |
| `SAPLEX_ORIGINS` | setting | environment of `modal deploy` | origins of the page, separated by commas; unset lets nobody in |
| `SAPLEX_CLIENT_HEADER` | setting | environment of `modal deploy` | unset is `x-forwarded-for` |
| `SAPLEX_TICKET_KEY` | secret | Modal Secret `saplex-demo` | random, made in step 5 |
| `SAPLEX_VISITOR_SALT` | secret | Modal Secret `saplex-demo` | random, made in step 5 |
| `SAPLEX_LEDGER_DSN` | secret | Modal Secret `saplex-demo`; the owner's shell for step 3 and for `visit` | connection string of the store |
| `SAPLEX_WORKER_KEY`, `SAPLEX_WORKER_SECRET` | secret | Modal Secret `saplex-demo`; the owner's shell for `worker` | a Proxy Auth Token of the workspace |
| `SAPLEX_TURNSTILE_SECRET` | secret | Modal Secret `saplex-demo` | secret key of the Turnstile widget |
| `HF_TOKEN` | secret | Modal Secret `huggingface` | only to fill a model volume (step 6) |

A setting changes with a new `modal deploy`. A secret changes with `modal secret create --force` and a new deploy.

## Checked without a deployment

| Check | Result |
|---|---|
| `make check` | 685 passed, 1 skipped; without `modal`, `uvicorn`, `websockets` and `psycopg` installed (as in CI): 684 passed, 2 skipped |
| A visit through the apps that the two containers serve, in one process (`tests/serve/test_cloud_app.py`, `test_gateway.py`) | session `ready`, audio back, `closed{end}`, lease settled, one connection to the worker per ticket and none before a ticket |
| The real client 1.7.0 accepts both Servers, for both engines (a test, skipped without the client) | passed |
| The ledger on PostgreSQL 16.2 through `store.connect`, against SQLite: 6 seeded histories of 400 calls | same answers, same rows; 20 of 20 races give one holder |
| Rehearsal on the loopback interface: uvicorn 0.55.0 for worker and gateway, websockets 16.1.1, PostgreSQL 16.2, the fake engine, Turnstile's real `siteverify` with its test key, `smoke_deploy.py visit` | 160 s of tone up, 159.9 s back in 1999 packets, `closed{end}`, lease settled, 1 cent billed; a transaction adds 0.4 ms |
| The same rehearsal with a stand-in for the proxy that answers 401 without the token, `smoke_deploy.py worker` | request 401, handshake 401, 50 steps over the WebSocket (median 0.2 ms) |
| The first rehearsal again after the review (admission answers in a thread), with a stand-in for `siteverify` | 160 s of tone up, 159.9 s back in 1999 packets, `closed{end}`, lease settled, 1 cent billed; a transaction adds 0.6 ms |
| A conversation of 6 s on the loopback interface (SQLite) beside the POSTs of other visitors whose bot check waits: one of 0.45 s, one of 1.0 s, four of 0.15 s at once, eight of 0.3 s at once | every time `closed{end}` and 5.92 s of audio back; with admission on the loop of the relay the first of these ended it with `stale` |
| Modal, three function runs on CPU without any web surface (`modal run`, app `saplex-m1b05-image-check`, a one-off outside the repository) | see below |

The three runs on Modal, all on 2026-12-03 between 17:53 and 17:56 UTC, each under a minute:

1. Image of the gateway (`numpy==2.5.5`, `uvicorn==0.55.0`, `websockets==16.1.1`, `psycopg[binary]==3.3.9` on
   Python 3.12): built. The function failed in a line of the check itself, after its imports. Billed $0.00008.
2. The same image: the worker started as its container starts it (the fake engine), a gateway on a SQLite file,
   and a visit of 10 s on the loopback interface of the container. It ended without an error; its output was
   returned and not printed, so it is not on record. Billed $0.00015.
3. Image of the baseline worker (`moshi==0.2.13`, `torch==2.8.0`, `uvicorn==0.55.0`, `websockets==16.1.1`;
   resolved to 57 packages, among them numpy 2.2.6 and sentencepiece 0.2.3, on Python 3.12.16): built in 20 s. In
   the container, on 2 cores without a GPU: `torch`, `sentencepiece` and `moshi.models` import; the image holds
   `locks/` with the 7 records of `llm-jp/llm-jp-moshi-v1`; the A10 host prices at $1.31 an hour; the same visit
   of 10 s passes every check (9.9 s of audio back, `closed{end}`, lease settled). Billed $0.00314.

Together the three runs are billed $0.0034 (`modal billing report --for today --json`, read after the third).

Nothing was deployed, no address was opened, no GPU was requested. After the runs `modal app list` shows the three
check apps as stopped and no app `saplex-demo`, and `modal container list` is empty.

### Before the next session: `scripts/check_stack.py`

```
MODAL_PROFILE=saplex-demo modal run scripts/check_stack.py
```

One plain function on one core, about three minutes, under a cent; nothing is deployed and nothing is reached
from outside. In its container: the region, the median time of `slot_epoch` and of `reap` on the real store, then
the worker (fake engine) and the gateway on the loopback interface with the real store and Turnstile's test key,
and four visits of `smoke_deploy.py visit`:

| Visit | Must show |
|---|---|
| 40 s, the worker reached straight | `end`; at least 2 requests of the gateway reached the worker during the conversation (one at its start, one after 30 s): the traffic that keeps the worker |
| 40 s, 150 ms on each way to the worker | `end` |
| 40 s, the microphone in bursts of 0.5 s | `end`: inside the 1 s of slack |
| the microphone in bursts of 1.2 s | `stale`: the slack is what spec 07 says |

Between them a request without `X-Forwarded-For` must get 200. After each conversation the check prints the line
that the worker logs (mic packets, largest gap, how late a packet came at most, frames) and the one of the gateway
(messages each way, largest gaps, pings). Each visit is a lease of the real ledger with a visitor of its own and
books a cent, and the day of the fake engine has 6 here: the check needs a day that holds at most 2 (with 3 it
fails with `budget`), and its four leases stay, so start the test store again (the statement of step 8) before
the check on a day that holds more, and after it before the visits of step 8, whose count of visitors must be 2.

Input waits as long as its burst and what is short of a frame: bursts of 0.5 s leave 0.44 s of the slack. On the
test clock bursts of 0.5 s (25 packets) end with `end` and 60 packets at once are `stale`
(`tests/serve/test_relay.py`): a burst and what is short of a frame must stay under 1 s.

In the workspace `s4piru-demo` (2026-12-08 00:04Z, commit a72856a): every line `ok`. The container ran in
us-west (Azure; eu-west in the two runs before, us-east in the owner's), the store is in us-east-1.

| Seen in the container | Value |
|---|---|
| `slot_epoch` / `reap` on the real store, median of 5 | 255 ms / 342 ms from eu-west, 37 ms from us-east (earlier runs) |
| 40 s, worker straight | 39.9 s back, a packet 1 ms after its frame, `end`; 2 pings reached the worker, 2 answered |
| 40 s, 150 ms on each way to the worker | 39.9 s back, 301 ms after its frame, `end`; a packet at most 11 ms later than the earliest |
| 40 s, bursts of 0.5 s | 39.5 s back, `end`; the largest gap 489 ms, a packet at most 471 ms later than the earliest |
| bursts of 1.2 s | `stale` after 1.2 s; a packet 1038 ms later than the earliest |
| A request without `X-Forwarded-For` | 200 |

The visits send a tone without a pause, so no silence was left out in the cloud: that rule is shown on the test
clock only (`tests/serve/test_relay.py`).

The slow transactions are the distance between the container and the store; they now delay an answer of
admission and no longer a frame.

## What only a deployment can show

Modal's documentation does not state these, or they were derived and not seen. No code depends on them silently:
each has a line in the smoke script or a visible failure.

| # | Open | Seen in | If it is not so |
|---|---|---|---|
| U1 | The workspace may deploy a Server (`@app.server`, client 1.7.0) [Unverified] | step 7 | `modal deploy` fails; stop |
| U2 | A WebSocket handshake with a Proxy Token passes the proxy of a Server (seen on 2026-12-07: `visit` got `ready` and 10 frames back through it) | `worker`, last three lines | stop: no other variant is built. A Server with Sticky Sessions is the documented route for a WebSocket and is tried first, then the sandbox with a connect token (decision 0012) |
| U3 | A refused request starts no container (documented: "will not contribute to autoscaler accounting") | `worker`, lines 1 to 4 | stop: the worker must not stay deployed |
| U4 | The proxy names the visitor in `x-forwarded-for`, last entry [Derived] | `visit`, which sends a made-up entry of its own, and the count of visitor hashes after visits from two networks (step 8) | without the header every POST is answered with 200 and an empty body, and `visit` stops with `answered with 200 None`: set `SAPLEX_CLIENT_HEADER` to the header that the proxy sends, deploy again. With a count of 1 the entry of the visitor wins: stop, and take the gateway down until `SAPLEX_CLIENT_HEADER` names a header that a visitor cannot set |
| U5 | The gateway finds the address of the worker by name from inside its container [Unverified] | `visit` gets past its first line | the gateway does not start (503 for good); the log shows the error |
| U6 | A connection of more than 150 s lives through both proxies [Unverified] | `visit` speaks for 160 s | the session ends early with a close that has no `closed`; `visit` prints the close code |
| U7 | A gateway without a container answers 503 until it has one (documented) | `visit`, "POST /api/session is answered after ... s" | - |
| U8 | The store: the pooled address works with `prepare_threshold=None`; how long a sleeping database takes to wake [Unverified] | step 3, and "a transaction of the ledger adds ... ms" | use the direct address |
| U9 | The cold start of the baseline, and whether 180 s (`cold_s`) cover it; the first use of an image took 167 s longer in M1b-02 | step 10 | raise `cold_s` in `cloud_app.ENGINES`; a lease then reserves more |
| U10 | The baseline in this arrangement: uvicorn and the engine in one thread next to the main thread of the container | `worker`: 4 s of audio back, a packet some 50 ms (a step) and the way there and back after its frame | - |
| U11 | Memory: the host asks for 16 GiB and the process peaked at 18.9 GiB in M1b-02 | the bill of step 12 | ask for 20 GiB (`GIB` in `cloud_app.ENGINES`; $0.03 an hour) |
| U12 | A deploy with `--strategy recreate` and without `SAPLEX_OPEN` leaves no container of the earlier, open deployment that answers [Unverified] | the two checks after the deploy of step 9, and again in step 11 | `modal app stop saplex-demo -y`, then deploy again |
| U13 | A new workspace accepts a monthly budget of $120 on its first day (seen on 2026-12-07: $42.50 at most) | step 1, way A | set the highest value that is offered and write it into "Results" |
| U14 | An open WebSocket does not keep a Server: the provider counts HTTP requests (seen on 2026-12-07: the gateway was drained 60 s after its last request and ended 35 s later, 1006 at about 100 s). The gateway now stays 300 s, and asks the worker every 30 s during a conversation; that the provider counts those requests as it counts `warm` is [Derived] | step 8: `visit` ends with `end` after 160 s, the log line `forwarded:` says `6 pings, 6 answered`, and the worker is still listed 2 minutes after the visit | a close code 1006: read the log of the gateway for `Drained`; `min_containers=1` on the gateway ($2.32 a day) is the way out |
| U15 | `compute_region` puts a container where it says, and costs the factor of the provider's page (1.15 broad, 1.75 narrow) [Unverified] | step 8: the two `region:` lines of the log; the bill of step 12 | set the region to empty and deploy again |

## The owner's session

Planned spend of the task: **$15**. Expected for the whole session: about **$1**; the sum of the bounds below is
**$3.21**. GPU spending is switched on by the owner for the session; the first GPU second is in step 10.

Before step 1: a checkout of `main` with this branch merged, Python 3.11 or newer, and
`pip install -e ".[cloud,serve]" python-dotenv` (the `--from-dotenv` of step 5 imports `dotenv`, which the Modal
client does not bring).

| Step | What | Cost: expected / at most |
|---|---|---|
| 1 | workspace and profile | 0 |
| 2 | Proxy Auth Token | 0 |
| 3 | the store | 0 (free plan) |
| 4 | Turnstile keys | 0 |
| 5 | the Modal Secret | 0 |
| 6 | the model volume, only in a new workspace | $0.14 / $0.50 (M0-09 billed 0.14) |
| 7, 8 | deploy with the fake engine, smoke | $0.03 / $0.16 (two CPU containers for an hour: $0.097 in `us-east`, $0.064 in `us`) |
| 9, 10 | deploy the baseline closed, three cold starts | $0.37 / $1.04 |
| 11 | optional: one visit on the baseline | $0.19 / $1.51 |
| 12, 13 | read the bill, take everything down | 0 |

How the bound of step 10 comes about: a container that never listens is ended after 420 s (the seconds of a
lease), the conversation takes 4 s, then 180 s of idle time and 20 s for the end: 624 s at $1.50 an hour (the A10
host in the region `us`) are $0.26, three times $0.78, and one run may have to be repeated because it met a warm
worker: $1.04. Expected per run: 90 s to start and the same 204 s, $0.12. Step 11 opens admission with the test
key of the bot check, so its bound is the cap of a day in the ledger, 151 cents; one visit is expected to keep the
GPU for 450 s.

What the regions and the longer stay of the gateway cost (decision 0062; spec 07, "Cost model"):

| Choice | Factor | Baseline: $ an hour / a lease reserves / a day at most |
|---|---|---|
| `SAPLEX_WORKER_REGION=` (no region) | 1.0 | 1.31 / 23 cents / 131 cents |
| `SAPLEX_WORKER_REGION=us`, the default | 1.15 | 1.50 / 26 cents / 151 cents |
| `SAPLEX_WORKER_REGION=us-east`, only if `stale` comes back | 1.75 | 2.29 / 40 cents / 229 cents |

The gateway (`us-east`, 1.75): $0.0968 an hour. Staying 300 s and not 60 s after its last request adds 240 s to a
visit that no other follows, 0.65 cents (0.37 at the list price); asked at least every 5 minutes it never stops,
$2.32 a day at most (list $1.33, `us` $1.53). The requests to the worker during a conversation add nothing: the
worker stops at most 180 s after a session, which a lease reserves.

### 1. Workspace and profile

Spec 07 (limit layer 1) asks for a workspace of its own for the demo with a budget of $120 a month. Two ways; the
choice is the owner's:

- **A, a new workspace** (what spec 07 says): create it in the Modal dashboard, set its monthly budget to $120,
  then `modal token new --profile saplex-demo` and `modal profile activate saplex-demo`. A new workspace may not
  accept $120 yet: the maximum that can be set grows with charges that were paid, and what it is on the first day
  is [Unverified] (U13). Set the highest value that is offered, up to $120, and write it next to "A" in "Results".
  The workspace needs a valid payment method on file before step 9, because the A10 is a GPU. Its Proxy Auth
  Tokens open nothing but the demo. It needs its own model volume (step 6).
- **B, the personal workspace**: nothing to create. The budget of the workspace then covers training too, and a
  Proxy Auth Token of it opens every endpoint with proxy auth in it.

`modal profile current` must print the profile that is meant before every later step.

### 2. Proxy Auth Token

Dashboard, Settings, Proxy Auth Tokens: create one. Its ID begins with `wk-` and its secret with `ws-`. They go
into the Modal Secret (step 5) and into the shell that runs `worker` (step 8).

Then switch the token on for the environment of the deployment: Settings, Proxy tokens, Manage, Environments,
`main` on. A new token is accepted in no environment: until this is done the worker answers a request with the
token with 401 (seen on 2026-12-07), `warm` logs `the worker answered 401` and a session stays `starting`.

### 3. The store

Accept or change `docs/decisions/0003-ledger-store.md` first. With its proposal: an account and a project at Neon
(the account and its terms are the owner's), region AWS US East, free plan. Then, with the connection string:

```
read -rs SAPLEX_LEDGER_DSN && export SAPLEX_LEDGER_DSN     # paste it; it is not shown and not in the history
python -c "import os; from saplex.serve import ledger, store; ledger.create(store.connect(os.environ['SAPLEX_LEDGER_DSN']))"
```

The second line creates the three tables and the row of the slot in an empty database, once.

### 4. Turnstile keys

For steps 7 to 11, Cloudflare's published test secret `1x0000000000000000000000000000000AA`: it needs no
account and says yes to the test token `XXXX.DUMMY.TOKEN.XXXX`, which the smoke script sends. **With this
key the bot check stops nobody**, so admission is opened only for the minutes of a check. For a public opening: a
Cloudflare account (the owner's, with its terms), a Turnstile widget for the host name of the page; its site key
goes into the page and its secret key into the Modal Secret.

### 5. The Modal Secret

Write a file outside the repository, for example `~/saplex-demo.env`, with one `NAME=value` line for each of the six
secrets of the table above. `SAPLEX_TICKET_KEY` and `SAPLEX_VISITOR_SALT` are each the output of
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Then:

```
modal secret create saplex-demo --from-dotenv ~/saplex-demo.env
rm ~/saplex-demo.env
```

### 6. The model volume (way A only)

The baseline reads `saplex-models` of its own workspace. In a new workspace: a Modal Secret `huggingface` with
`HF_TOKEN`, then

```
modal run --detach scripts/fetch_models.py::fetch --full --minutes 120
git diff --exit-code locks/models.json    # must print nothing
git restore docs/reports/M0-09-models.md  # the run stamps its own day into the table of M0-09
```

The job fetches the pinned 110 GB (8 min 38 s and $0.14 in M0-09) and writes `locks/models.json` again from what
it hashed. If `locks/models.json` differs, the hub served other files than the ones that are pinned: stop.

### 7. Deploy with the fake engine

```
SAPLEX_OPEN=1 SAPLEX_ORIGINS=http://localhost:8080 modal deploy -m saplex.serve.cloud_app
WORKER=$(python -c "import modal; print(modal.Server.from_name('saplex-demo', 'Worker').get_url())")
GATEWAY=$(python -c "import modal; print(modal.Server.from_name('saplex-demo', 'Gateway').get_url())")
```

`modal deploy` prints the addresses too [Unverified]. From here the gateway is public; what that means is in
"What is public while it is deployed". No GPU exists in this deployment.

### 8. Smoke

```
read -rs SAPLEX_WORKER_KEY && export SAPLEX_WORKER_KEY
read -rs SAPLEX_WORKER_SECRET && export SAPLEX_WORKER_SECRET
python scripts/smoke_deploy.py worker "$WORKER"
python scripts/smoke_deploy.py visit "$GATEWAY" --origin http://localhost:8080
```

```
modal container list                                   # 2 minutes after `visit` has returned
modal app logs saplex-demo | grep -E "region:|conversation:|forwarded:|ping"    # Ctrl-C to stop
```

`visit` is the proof that a conversation of 3 minutes survives on both Servers (U14). What must be seen:

- `visit` ends with `the reason end` after 160 s. A gateway that is stopped under it shows as
  `no reason: the connection closed with the code 1006` at about 100 s.
- `modal container list`, 2 minutes after `visit` has returned, still lists the worker: without the requests of
  the gateway it stops within a minute of the visit's end [Derived].
- The log: `region: the worker runs in us-... of ...` and `region: the gateway runs in us-east of ...`;
  `conversation: end after 16x s; 8000 mic packets, the largest gap ... ms at ... s, a packet at most ... ms later
  than the earliest; about 2000 frames` from the worker; `forwarded: end ...; 6 pings, 6 answered` from the
  gateway; and no line `a ping of the worker failed`. Copy the two `region:` lines and the two lines of the visit
  into "Results": `stale` ends a session once that lateness and up to 60 ms short of a frame reach 1 s: about 940 ms is the limit.

`worker` wants a worker without a container: run it first, or 4 minutes after anything else touched the worker.
Every line must begin with `ok`. Copy the lines into "Results". After the refusals and the cold start, `worker`
speaks to the worker as the gateway does: `ready`, 4 s of a tone in real time, the audio back, `closed{end}`.
Both commands print how long after its frame a packet of the answer came: the way there and back, which delays a
session and no longer ends it with `stale`. A first request with the token that is answered with 401: step 2.

For U4, run `visit` once more from another network (a phone as hotspot) and count the visitors that the ledger saw:
`SELECT COUNT(DISTINCT visitor_hash) FROM lease` in the SQL console of the store must give 2. `visit` sends
`X-Forwarded-For: 203.0.113.1` itself: a count of 1 means that the proxy does not put its own entry last, so a
visitor could choose the visitor hash and the quota of 2 sessions would stop nobody. Then stop (U4). A visitor has
2 sessions a day, the owner too. To start a test store again:
`DELETE FROM lease; DELETE FROM period; UPDATE slot SET lease_id = NULL;`

If `visit` stops with `403 {'reason': 'quota'}`, this address had its 2 sessions of the day; with
`{'reason': 'budget'}`, the day of the fake engine is used up: it has 7 cents in the region `us` and a visit
bills 1.

If `stale` comes back (`visit`, or Chrome with a real microphone): the `region:` lines and the lateness in the
`conversation:` line say whether the containers are apart. Only then deploy again with
`SAPLEX_WORKER_REGION=us-east` in front (the worker beside the gateway, 1.75 instead of 1.15 on the GPU).

### 9. Deploy the baseline, closed

```
SAPLEX_ENGINE=llm_jp_moshi modal deploy --strategy recreate -m saplex.serve.cloud_app
modal container list
curl -s -w ' %{http_code}\n' -H 'Origin: http://localhost:8080' "$GATEWAY/api/session/none"
```

`SAPLEX_OPEN` and `SAPLEX_ORIGINS` are not set: the new gateway refuses everybody. `--strategy recreate`, because
the default, `rolling`, lets the open gateway of step 7 answer until it has drained; `recreate` stops the
containers of the earlier deployment before the command returns. That it leaves none is [Unverified] (U12), so two
checks follow, and neither can make a lease or start the GPU:

- `modal container list` must list no container of `saplex-demo`.
- The `curl` line must print `{"reason": "origin"} 403`. While it prints 503 the gateway is starting: run it again.
  `{"reason": "unknown"} 404` is the open gateway of the earlier deployment, which still answers:
  `modal app stop saplex-demo -y`, then this step again.

Once both hold, nothing but a request with the proxy token can start the GPU. The addresses stay the same
[Unverified]; read them again as in step 7 if a check cannot connect.

### 10. The cold start of the baseline, three times

```
python scripts/smoke_deploy.py worker "$WORKER"
modal app logs saplex-demo | grep -E "cold start|region:"
```

Then wait 4 minutes after the last line and run both again, three runs in all. The first run includes the first
use of the image on a GPU host. `cold start: ... s` of the script is the wait as a visitor has it: from the first
request to the first 200. The two lines of the log split it: weights verified, engine open. Fill the table of
"Results", with the region of the worker in each run (the third cold start of 2026-12-07 took 179.0 s after two
of 43 s: where it ran is not known). The first four lines of the script are the proof that a request without the
token starts no GPU.

### 11. Optional: one visit on the baseline

Only if the whole path is wanted on the GPU before M1b-07. Deploy as in step 9 with
`SAPLEX_OPEN=1 SAPLEX_ORIGINS=http://localhost:8080` in front, run the `visit` line of step 8, and run step 9
again at once, with its two checks. The reply of the model is not judged here.

### 12. The bill

```
modal billing report --for today --resolution h --show-resources --json
```

The rows with the description `saplex-demo`. The report lags by up to an hour or two; read it again the next day.
Write the total into `docs/reports/costs.md` (row M1b-05, column "Billed USD").

### 13. Take everything down

```
modal app stop saplex-demo -y
modal app list
modal container list
```

Both addresses are gone and no container runs. What stays costs nothing: the Modal Secret
(`modal secret delete saplex-demo`), the Proxy Auth Token (revoke it in the dashboard), the database (delete the
project in the console of the provider) and the volume. A stopped app is deployed again with step 7 or 9.

To close admission without taking anything down: deploy again without `SAPLEX_OPEN`, with `--strategy recreate`
and the two checks of step 9 (U12). A running conversation ends within its 180 s.

## What is public while it is deployed, and what protects the budget

- **The gateway** answers anyone. While admission is closed, every POST is answered with 403 and no lease exists,
  so nothing asks the worker to start. Each request still runs the one gateway container ($0.097 an hour in
  `us-east`, $2.32 a day if a request comes at least every 5 minutes) and a poll is one transaction in the store.
- **The worker** has an address, and its proxy answers 401 without the Proxy Auth Token (U3). The token is in the
  Modal Secret and in the owner's shell, nowhere else.
- **When admission is open**, a GPU second can be caused only through a lease, and a lease exists only after the
  origin check, the bot check, the quota of 2 sessions per visitor hash a day, and a reservation that fits the
  caps of the ledger: 151 cents a day (an hour of the A10 host in the region `us`) and $100 a month. A lease reserves 26 cents: the
  420 s it may hold the slot and the 200 s that the container lives after it. One container at most; it ends
  180 s after its last request, and the relay closes its connection to the worker before it settles a lease.
- **Above the ledger:** the budget of the workspace (step 1), and `modal app stop saplex-demo`.
- **Stored:** the ledger rows (lease ID, request key, visitor hash, cents, times). No audio, no text, no address.
  The gateway writes no access log. Modal Servers do not store request payloads (decision 0012).

## What the web client needs (pull request #37)

- **Address.** The constant `SERVER` of the page is the address of the gateway (`$GATEWAY`): the page posts to
  `SERVER/api/session` and opens `wss://.../ws` on the same host.
- **Origins.** `SAPLEX_ORIGINS` is the origin of the page exactly as a browser sends it (`https://host`, no path,
  no slash at the end); several are separated by commas. Unset, nobody is let in.
- **Bot check.** The gateway asks Turnstile about the field `bot` of the POST. The page of #37 sends `bot: ""`,
  which no key accepts: the page needs the Turnstile widget and sends its token. A token is good once and for
  300 s. The gateway checks it before it looks at the request key, so a POST that is sent again after it reached
  the gateway needs a new token (with the same key, which gives the same session back).
- **A gateway without a container** answers 503 from the proxy, without CORS headers: in a browser the `fetch`
  fails instead of returning a status. The page sends its POST again for some seconds (same key). The other way,
  one gateway container that always runs (`min_containers=1`), costs $70 a month in `us-east` ($41 at the list price) and keeps the database awake
  (decision 0003).
- **Hosting of the page.** Not decided and not built: the gateway serves no files. Any static host works; the
  host name decides `SAPLEX_ORIGINS` and the Turnstile widget. The choice, and the text of the page (spec 08, open
  point 4), are the owner's.

## Results

| Date (UTC) | Workspace way (A or B) | Client | Store | Commit deployed |
|---|---|---|---|---|
| 2026-12-07 | A: workspace `s4piru-demo`, profile `saplex-demo`, usage limit $42.50 (the most it offered, U13) | 1.7.0 | Neon free plan, AWS us-east-1, pooled address | `ee7596e`; Servers at `*.us-east.modal.direct` |

Checks with the fake engine (step 8). "Seen" is the session of 2026-12-07 on `ee7596e`, which stopped here; the
causes are fixed on this branch since (decision 0061) and the next session fills the column again.

| Check | Expected | Seen on 2026-12-07 |
|---|---|---|
| deploy of two Servers (U1) | deployed | ok, in 9.4 s |
| request without a token | 401 | 401 |
| WebSocket handshake without a token | 401 | 401 |
| containers started by them | 0 | 0 |
| first request with the token | 503 | 401: the token was switched on for no environment (step 2); `worker` was not run again |
| conversation with the token (U2) | `ready`, 4 s back, `end` | not run with `worker`; `visit` got 10 frames through it |
| `visit`: POST answered after | some seconds if the gateway was cold | 8.5 s; ready at 268.2 s (the token was fixed during it) |
| `visit`: a transaction adds | ms | 662.3 ms (U8) |
| `visit`: 160 s up, audio back, reason | about 160 s, `end` | 0.8 s back in 10 packets, `stale` |
| `visit`: lease in the ledger | settled, 1 cent | settled, 1 cent |
| the page of #37 in Chrome, fake engine | a session | connects, then ends with the text of `stale` |
| log of the gateway | no error | a 500 every 10 s: the probe of the provider, without `x-forwarded-for` (19 times) |
| visitor hashes after visits from two networks (U4) | 2 | not run |
| after the deploy of step 9: containers listed, answer to the `curl` (U12) | none, `{"reason": "origin"} 403` | not run |

The owner's second session (15:47Z to 16:16Z) and third look (16:22Z) of 2026-12-07, on `76f3fce`; the causes of
the two failures are what this branch changes since (decision 0062):

| Check | Seen |
|---|---|
| `check_stack.py`, container in us-east (GCP) | every line `ok`: `slot_epoch` 37 ms, a transaction adds 84.5 ms to a poll; 20 s straight 1 ms late, with 150 ms each way 301 ms late, both `end`; the probe gets 200 |
| `worker`, fake engine | every line `ok` (U2, U3): cold start 4.3 s, a packet 164 ms after its frame (median), 185 ms at most, `end` |
| `visit` through the gateway, fake engine | **FAIL**: POST answered after 9.2 s, a transaction adds 608.5 ms to a poll; 15.9 s of 160 back, a packet 543 ms after its frame (median), 602 ms at most, then `stale`; lease settled |
| Chrome, fake engine, real microphone | the text of `stale` after 5 to 10 s, no tone heard |
| log of the gateway | no `LookupError` any more |
| step 9 (U12) | no container of the earlier deployment; `curl`: 503 `no upstreams available`, then `{"reason": "origin"} 403` |
| step 10, three cold starts of the baseline | 43.6 s, 43.4 s, 179.0 s; weights verified at 18.3, 17.6, 19.7 s; engine open at 38.4, 36.7, 42.5 s; each `end`, a packet 264, 245, 304 ms after its frame (median) |
| third look: a browser with a synthetic microphone, fake engine | the path held for 99 s: a frame back 0.41 s after its first mic packet, then 0.46 s (95th percentile 0.48 s), not growing, no `stale`; then the gateway was drained (`Drained for task`, 60 s after the last HTTP request; `draining for too long: 35 seconds`) and the socket closed with 1006 at about 100 s (U14) |
| U4, step 11 | skipped |
| bill of the day at 16:16Z | about $0.41: fetch of the weights 0.106, `saplex-demo` 0.305, `saplex-check-stack` 0.002 |

`scripts/check_stack.py` on Modal, before the next session:

| Date (UTC) | Region | `slot_epoch` / `reap` (ms) | Straight: late (ms), reason, pings at the worker | 150 ms each way: late, reason | Bursts inside the slack (0.24 s, 0.5 s since decision 0064): reason, a packet at most later than the earliest (ms) | Bursts beyond it (0.5 s, then 1.2 s): reason | Probe |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

The third session (2026-12-07, the fake engine at 4fb39a1 with the page of pull request #37; the worker in us-west
of GCP, the gateway in us-east of AWS; as the owner read it from the logs and reported it on 2026-12-07):

| Visitor | End | A packet at most late |
|---|---|---|
| A browser with a synthetic microphone (-22 dBFS) | `deadline` at 180 s, 6 pings answered: both servers stayed | 222 ms |
| Chrome, a real microphone, a normal voice | `silence` after 50.8 s: no packet above -30 dBFS after 5.8 s, though the owner spoke | 135 ms |
| Chrome, a real microphone | `stale` after 8.0 s: a gap of 249 ms from the browser, of 361 ms at the worker | over 340 ms |
| Chrome, a real microphone, a loud voice | ended by the owner at 90.9 s | 247 ms |

What followed (decision 0064): 1 s of slack with late silence left out down to 0.3 s, speech from about -42 dBFS. Nothing of
the gateway holds its event loop during a conversation (the ping, the ledger and admission run in threads); the
line `forwarded:` now says when its largest gaps were.

The fourth session (2026-12-08, the fake engine, #47 at 4353b39 with the page of #37 at 2ffde4f, workspace
`s4piru-demo`; as the owner read it from the logs and reported it; the app is stopped): every step passed.

| Step | Seen |
|---|---|
| `check_stack.py` at 4353b39 | every line `ok`: bursts of 0.5 s end with `end`, bursts of 1.2 s with `stale` |
| `smoke_deploy.py worker` and `visit` | ok; the visit ended with `end` after 160 s: both servers stayed (U14) |
| A browser with a synthetic quiet voice (-34 dBFS, 1.5 s on, 1 s off, a pause of 6 s every 25 s) | the microphone check passed; `deadline` after 180 s; at most 107 ms late; 0 frames left out; no tone (the fake engine answers above -30 dBFS) |
| Chrome, a real microphone, a normal voice, with pauses | the microphone check passed; `deadline` after 180 s; at most 144 ms late (the largest gap of the browser 137 ms); 0 frames left out; 6 pings answered |

Not seen in a deployment so far: a frame of silence left out (no session was more than 0.3 s late), a second
visitor (U4), the baseline engine (steps 9 to 12).

Cold start of the baseline (step 10):

| Run | Script: s to the first 200 | Log: weights verified at (s) | Log: engine open at (s) | A packet after its frame: median / latest (ms) |
|---|---|---|---|---|
| 1 (first use of the image) | | | | |
| 2 | | | | |
| 3 | | | | |

Bill (step 12):

| Read at (UTC) | GPU | CPU | Memory | Other | Total USD |
|---|---|---|---|---|---|
| 2026-12-07, dashboard, app stopped at about 14:22 | | | | | 0.01 |

## The page and bursts

Read in the page of pull request #37 (`web/site/app.js`, `capture-worklet.js`), not changed here. The worklet fills
a packet of 480 samples and posts it to the main thread, which sends it at once with the next number; numbering
starts at `ready` and nothing is kept from before. The relay counts lateness from the earliest packet, so what
matters is how unevenly packets leave:

| What | Can it use up the slack (0.4 s then, 1 s since decision 0064)? |
|---|---|
| The numbering from `ready` | no: no packet from before `ready` is sent, so none arrives as a burst of old audio |
| The main thread is busy (layout, the first decode and playback of audio, garbage collection) | yes: the messages of the worklet wait and leave together; a pause of more than about 0.3 s was `stale` with 0.4 s [Inferred] |
| A hidden or throttled tab | yes: the audio thread runs on, the main thread is throttled to as little as once a second [Inferred] |
| The start of capture: the first packets after `ready` | yes: if the earliest packets leave promptly and the path or the thread is slower afterwards, all later ones count as late [Inferred] |
| A device at another rate (the page then resamples), or one whose clock is slower than the page's | drift, not bursts: the slack is used up only after minutes, more than a session [Inferred] |
| Echo cancellation and noise suppression of the browser | not seen to delay packets [Inferred] |

The relay itself turns a burst of h seconds into input that waits h and up to 0.06 s more (what is short of a
frame), so the page had about 0.3 s for all of the above, less the jitter of the path (about 0.9 s since
decision 0064). The owner's Chrome ended
with `stale` after 5 to 10 s on a path that was already 0.54 s late and growing; whether a real microphone alone
does it is open until the `conversation:` line of a session in Chrome is read: its largest gap and its lateness
are the two numbers. No human listened.

## What this changes in the specs

Done in this branch: spec 07 has the sections "Deployment" and "Worker link" and names the store adapter; spec 01
has the modules and the extra `serve` in the package map; the design plan points from its Appendix E to the app
that was built; spec 07 has the two region settings, the windows of the two Servers, the requests that keep the
worker ("Worker link"), the log lines, and what a region and the gateway cost ("Cost model"). After the session: the cold start of the cost model of spec 07 ("~2 min") and `cold_s` take the
measured value, and decisions 0003 and 0012 get their final status.

## What remains unknown

- Everything in "What only a deployment can show".
- What the way between gateway and worker adds to the delay of a session, and what a visitor in Japan hears:
  the smoke lines of the next session, then M1b-07.
- Why `stale` came in the second session and not in the third look: where the containers ran is not known. The
  gateway is now in `us-east` and the worker in `us`, each prints its region, and each conversation leaves its
  numbers in the log; the worker is moved to `us-east` only if `stale` comes back (decision 0062).
- Whether an open WebSocket is "in flight" for `exit_grace_period`, and whether the provider counts the requests
  of the gateway as it counts `warm` (U14).
- Why a transaction takes 662 ms with the store and the Servers both in us-east: `check_stack.py` prints the
  region of its container and the two medians. The relay waits for the ledger in threads now, twice when a
  session starts (before `ready`) and twice when it ends (before `closed`).
