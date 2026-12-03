# M1b Demo stack on a baseline model

**Objective.** Build admission, ledger, relay, client and engine interface against LLM-jp-Moshi-v1, so the public path is proven before the research model exists.

Effort: 6-8 working days. Planned GPU spend: $40. Tasks: 8.

## Gate

- A 3-minute Japanese conversation with the baseline works from a real browser
- A request without a ticket does not start the GPU
- Queueing, disconnects, budget exhaustion and the cap are reproduced without a GPU
- Billed amount of one test session matches the ledger

## Task graph

Arrows point from a task to the tasks that need it. Tasks of other milestones appear when depended on.

```mermaid
flowchart LR
    M1b_01[M1b-01]
    M1b_02[M1b-02]
    M1b_03[M1b-03]
    M1b_04[M1b-04]
    M1b_05[M1b-05]
    M1b_06[M1b-06]
    M1b_07[M1b-07]
    M1b_08[M1b-08]
    M0_01 --> M1b_01
    M1b_01 --> M1b_02
    M0_09 --> M1b_02
    M1b_01 --> M1b_03
    M1b_03 --> M1b_04
    M1b_02 --> M1b_05
    M1b_04 --> M1b_05
    M1b_03 --> M1b_06
    M1b_05 --> M1b_07
    M1b_06 --> M1b_07
    M1b_07 --> M1b_08
```

## Tasks

### M1b-01 Engine interface and fake engine

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| S | no | - | no | M0-01 | `feat/M1b-01-engine-interface-and-fake-engine` |

**Goal.** Define the engine contract and a deterministic fake for tests.

**Files**

- `src/saplex/serve/engines/base.py`
- `src/saplex/serve/engines/fake.py`
- `tests/serve/test_engine.py`

**Steps**

1. `Engine` protocol and `StepOut` of spec 07.
2. `FakeEngine`: echoes a tone when the input level is above a threshold; fully deterministic.

**Tests**

- `start` clears all state (two conversations give identical output); `step` rejects a wrong frame size.

**Done when**

- Tests pass

**Spec:** `docs/spec/07-serving.md`

### M1b-02 LLM-jp-Moshi engine and offline replay

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| M | yes | $5 | yes | M1b-01, M0-09 | `feat/M1b-02-llm-jp-moshi-engine-and-offline-replay` |

**Goal.** Run the Japanese baseline behind the engine interface.

**Files**

- `src/saplex/serve/engines/llm_jp_moshi.py`
- `scripts/replay.py`
- `docs/reports/M1b-02-baseline.md`

**Steps**

1. Adapter around `moshi` (pinned version) with LLM-jp-Moshi-v1; `scripts/replay.py --engine X in.wav out.wav`.
2. Measure frame time and memory on an L4 and an A10.

**Tests**

- Replay CLI tested with the fake engine.

**Done when**

- A Japanese input WAV yields a 24 kHz reply; numbers in the report

**Spec:** -

### M1b-03 Wire protocol and relay

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| M | no | - | no | M1b-01 | `feat/M1b-03-wire-protocol-and-relay` |

**Goal.** Carry audio between a browser and an engine with strict pacing.

**Files**

- `src/saplex/serve/protocol.py`
- `src/saplex/serve/relay.py`
- `tests/serve/test_protocol.py`
- `tests/serve/test_relay.py`

**Steps**

1. `protocol.py`: pack/unpack of the 16-byte header and the JSON control messages of spec 07.
2. `relay.py`: ASGI WebSocket app; validates ticket, Origin and lease epoch; ring buffer to engine frames; closes on sequence gaps, stale input (> 400 ms), deadline, 45 s without speech.

**Tests**

- Header round trip and malformed input.
- With the fake engine and an in-process client: normal session, gap, duplicate, stale input, deadline, reused ticket, missing ticket.

**Done when**

- Tests pass without network

**Spec:** `docs/spec/07-serving.md`

### M1b-04 Admission and ledger

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| L | no | - | no | M1b-03 | `feat/M1b-04-admission-and-ledger` |

**Goal.** Reserve budget and the single slot atomically; settle after the session.

**Files**

- `src/saplex/serve/ledger.py`
- `src/saplex/serve/admission.py`
- `tests/serve/test_ledger.py`
- `tests/serve/test_admission.py`

**Steps**

1. `ledger.py`: schema of spec 07 on a DB-API connection; `reserve(request_key, visitor_hash, cents, now) -> Lease | Refusal`, `settle(lease_id, billed_cents, now)`, `reap(now)`. Integer cents only.
2. `admission.py`: HTTP API `POST /api/session`, `GET /api/session/{id}`, `DELETE /api/session/{id}`; quotas, queue (max 5), opening hours, kill switch; issues a single-use HMAC ticket when the engine is ready.
3. The store is passed in; tests use SQLite, production uses a managed store with transactions (decision record).

**Tests**

- Reserve just below, at and above the daily and monthly caps.
- Duplicate request key; cancel before start; month rollover with an outstanding reservation; abnormal exit then reap; lost settle notice; two concurrent reserves give one slot.

**Done when**

- Tests pass; no code path starts the engine before `reserve` commits

**Spec:** `docs/spec/07-serving.md`

### M1b-05 Cloud deployment of the stack

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| M | yes | $15 | yes | M1b-02, M1b-04 | `feat/M1b-05-cloud-deployment-of-the-stack` |

**Goal.** Deploy admission, relay and the GPU worker; prove the GPU cannot be started from outside.

**Files**

- `src/saplex/serve/cloud_app.py`
- `docs/reports/M1b-05-deploy.md`
- `docs/decisions/0003-ledger-store.md`

**Steps**

1. GPU class with one container, proxy auth required, scale to zero after 180 s idle.
2. First check: do WebSockets work through proxy auth? If not, switch to the sandbox-with-connect-token variant and record the decision.
3. CPU app hosts admission and relay; ledger store chosen and provisioned.

**Tests**

- Manual checks scripted in `scripts/smoke_deploy.py`: unauthenticated request to the GPU URL is rejected and starts nothing; a full fake-engine session settles in the ledger.

**Done when**

- Report with the checks and the measured cold start of the baseline

**Spec:** -

### M1b-06 Web client

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| L | no | - | no | M1b-03 | `feat/M1b-06-web-client` |

**Goal.** The page people use: consent, microphone check, queue, conversation.

**Files**

- `web/site/index.html`
- `web/site/app.js`
- `web/site/capture-worklet.js`
- `web/site/playout-worklet.js`

**Steps**

1. Plain HTML and JavaScript, no framework, no build step.
2. Local microphone level check before anything is sent; AudioWorklets with resampling to and from 24 kHz (filter state kept across calls); playout buffer 60-240 ms.
3. States: available, queued, starting, in conversation, ended, closed for today. Shows model name and revision, remaining time, token strip.
4. End button stops playback and capture immediately. Japanese UI text.

**Tests**

- Resampler unit test in Node (48 kHz and 44.1 kHz to 24 kHz, sample-count conservation over one minute).
- Protocol packing shared test vectors with `tests/serve/test_protocol.py`.

**Done when**

- Works in desktop Chrome against the fake engine and the baseline

**Spec:** `docs/spec/07-serving.md`

### M1b-07 Latency and billing measurement

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| M | yes | $20 | yes | M1b-05, M1b-06 | `exp/M1b-07-latency-and-billing-measurement` |

**Goal.** Measure what a user in Japan experiences and what a session costs.

**Files**

- `web/site/measure.js`
- `scripts/reconcile_billing.py`
- `docs/reports/M1b-07-latency.md`

**Steps**

1. One client-side clock (worklet sample indices) with loopback calibration; response latency and stop latency.
2. Compare the default route with the alternatives of design-plan 9.6; record cost per session against the provider's bill.

**Tests**

- Reconciliation logic unit-tested with a fake bill.

**Done when**

- Report with latency by route and the billed versus ledger amounts

**Spec:** -

### M1b-08 M1b gate review and optional soft launch

| Size | GPU | Planned spend | Needs the human | Depends on | Branch |
|---|---|---|---|---|---|
| S | no | - | yes | M1b-07 | `docs/M1b-08-m1b-gate-review-and-optional` |

**Goal.** Decide whether to open the baseline demo.

**Files**

- `docs/reports/M1b-gate.md`

**Steps**

1. Each gate condition with evidence.
2. If the human decides to open it: page text names the baseline model; limits set to conservative defaults.

**Tests**

- None.

**Done when**

- Human approves; nothing is public without that approval

**Spec:** -
