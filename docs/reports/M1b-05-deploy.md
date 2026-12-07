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
        GW["Server Gateway, public<br/>1 core, 1 GiB, at most 1 container<br/>admission + front of the relay"]
        WK["Server Worker, proxy token only<br/>the conversation beside the engine<br/>at most 1 container, ends 180 s after its last request<br/>fake: 1 core, 1 GiB / baseline: A10, 4 cores, 16 GiB"]
        VOL[(Volume saplex-models<br/>read-only)]
        GW -->|"GET (warm) and one WSS per conversation<br/>Modal-Key, Modal-Secret"| WK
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
`docs/decisions/0061-relay-beside-the-engine.md` (the conversation in the worker, after the session of 2026-12-07) and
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

One plain function on one core, about two minutes, under a cent; nothing is deployed and nothing is reached from
outside. In its container: the region, the median time of `slot_epoch` and of `reap` on the real store, then the
worker (fake engine) and the gateway on the loopback interface with the real store and Turnstile's test key, the
visit of `smoke_deploy.py visit` for 20 s, a request without `X-Forwarded-For`, and the visit again with 150 ms
on each way between the gateway and the worker. Every `ok`/`FAIL` line is printed. Each visit is a lease of the
real ledger with a visitor of its own and books a cent: on a day that already holds 5 of the 6 cents of the fake
engine the check fails with `budget`, and its two leases stay, so start the test store again (the statement of
step 8) after the check and before the visits of step 8, whose count of visitors must be 2. In the workspace `s4piru-demo` (2026-12-07, commit 69961cf): every line `ok`.

| Seen in the container | Value |
|---|---|
| Region of the container (the store is in us-east-1) | eu-west, GCP |
| `slot_epoch` / `reap` on the real store, median of 5 | 246 ms / 329 ms |
| A transaction of the ledger adds to a poll | 581 ms, 586 ms |
| Session of 20 s, worker straight | `ready` after 0.76 s, 20.0 s of audio back, a packet 1 ms after its frame, `closed{end}`, lease settled |
| Session of 20 s, 150 ms on each way to the worker | `ready` after 1.36 s, 19.9 s back, a packet 301 ms after its frame, `closed{end}`, lease settled |
| A request without `X-Forwarded-For` | 200 |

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
| U6 | A connection of more than 150 s lives through both proxies [Unverified] | `visit` speaks for 160 s | the session ends early with a close that has no `closed` |
| U7 | A gateway without a container answers 503 until it has one (documented) | `visit`, "POST /api/session is answered after ... s" | - |
| U8 | The store: the pooled address works with `prepare_threshold=None`; how long a sleeping database takes to wake [Unverified] | step 3, and "a transaction of the ledger adds ... ms" | use the direct address |
| U9 | The cold start of the baseline, and whether 180 s (`cold_s`) cover it; the first use of an image took 167 s longer in M1b-02 | step 10 | raise `cold_s` in `cloud_app.ENGINES`; a lease then reserves more |
| U10 | The baseline in this arrangement: uvicorn and the engine in one thread next to the main thread of the container | `worker`: 4 s of audio back, a packet some 50 ms (a step) and the way there and back after its frame | - |
| U11 | Memory: the host asks for 16 GiB and the process peaked at 18.9 GiB in M1b-02 | the bill of step 12 | ask for 20 GiB (`GIB` in `cloud_app.ENGINES`; $0.03 an hour) |
| U12 | A deploy with `--strategy recreate` and without `SAPLEX_OPEN` leaves no container of the earlier, open deployment that answers [Unverified] | the two checks after the deploy of step 9, and again in step 11 | `modal app stop saplex-demo -y`, then deploy again |
| U13 | A new workspace accepts a monthly budget of $120 on its first day (seen on 2026-12-07: $42.50 at most) | step 1, way A | set the highest value that is offered and write it into "Results" |

## The owner's session

Planned spend of the task: **$15**. Expected for the whole session: about **$1**; the sum of the bounds below is
**$2.83**. GPU spending is switched on by the owner for the session; the first GPU second is in step 10.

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
| 7, 8 | deploy with the fake engine, smoke | $0.02 / $0.11 (two CPU containers at $0.055 an hour, for an hour) |
| 9, 10 | deploy the baseline closed, three cold starts | $0.32 / $0.91 |
| 11 | optional: one visit on the baseline | $0.16 / $1.31 |
| 12, 13 | read the bill, take everything down | 0 |

How the bound of step 10 comes about: a container that never listens is ended after 420 s (the seconds of a
lease), the conversation takes 4 s, then 180 s of idle time and 20 s for the end: 624 s at $1.31 an hour are
$0.23, three times $0.68, and one run may have to be repeated because it met a warm worker: $0.91. Expected per run: 90 s to start and the same
204 s, $0.11. Step 11 opens admission with the test key of the bot check, so its bound is the cap of a day in the
ledger, 131 cents; one visit is expected to keep the GPU for 450 s.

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
`{'reason': 'budget'}`, the day of the fake engine is used up: it has 6 cents and a visit bills 1.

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
modal app logs saplex-demo | grep "cold start"
```

Then wait 4 minutes after the last line and run both again, three runs in all. The first run includes the first
use of the image on a GPU host. `cold start: ... s` of the script is the wait as a visitor has it: from the first
request to the first 200. The two lines of the log split it: weights verified, engine open. Fill the table of
"Results". The first four lines of the script are the proof that a request without the token starts no GPU.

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
  so nothing asks the worker to start. Each request still runs the one gateway container ($0.055 an hour, $1.33 a
  day if requests never stop) and a poll is one transaction in the store.
- **The worker** has an address, and its proxy answers 401 without the Proxy Auth Token (U3). The token is in the
  Modal Secret and in the owner's shell, nowhere else.
- **When admission is open**, a GPU second can be caused only through a lease, and a lease exists only after the
  origin check, the bot check, the quota of 2 sessions per visitor hash a day, and a reservation that fits the
  caps of the ledger: 131 cents a day (an hour of the A10 host) and $100 a month. A lease reserves 23 cents: the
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
  one gateway container that always runs (`min_containers=1`), costs $41 a month and keeps the database awake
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

`scripts/check_stack.py` on Modal, before the next session:

| Date (UTC) | Region | `slot_epoch` / `reap` (ms) | Straight: packet after its frame (ms), reason | 150 ms each way: the same | Probe |
|---|---|---|---|---|---|
| | | | | | |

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

## What this changes in the specs

Done in this branch: spec 07 has the sections "Deployment" and "Worker link" and names the store adapter; spec 01
has the modules and the extra `serve` in the package map; the design plan points from its Appendix E to the app
that was built. After the session: the cold start of the cost model of spec 07 ("~2 min") and `cold_s` take the
measured value, and decisions 0003 and 0012 get their final status.

## What remains unknown

- Everything in "What only a deployment can show".
- What the way between gateway and worker adds to the delay of a session, and what a visitor in Japan hears:
  the smoke lines of the next session, then M1b-07.
- Why a transaction takes 662 ms with the store and the Servers both in us-east: `check_stack.py` prints the
  region of its container and the two medians. The relay waits for the ledger in threads now, twice when a
  session starts (before `ready`) and twice when it ends (before `closed`).
