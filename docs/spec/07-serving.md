# 07 Serving, admission and cost control

## Components

| Component | Runs on | Responsibility |
|---|---|---|
| Static site | CDN | explanation, consent, local microphone check, sample gallery; works with zero GPUs |
| Admission | CPU | bot check, per-visitor quota, queue, the single slot, budget reservation, ticket |
| Ledger | transactional store | reservations, leases, settlement, daily and monthly totals |
| Relay | CPU | validates ticket, Origin and lease epoch; forwards audio both ways; enforces pacing and deadlines |
| GPU worker | GPU, not public | one engine, one conversation at a time; requires a proxy auth token |

## Admission sequence

```mermaid
sequenceDiagram
    participant V as Visitor
    participant A as Admission
    participant L as Ledger
    participant R as Relay
    participant G as GPU worker
    V->>A: POST /api/session (bot token)
    A->>L: one transaction: claim slot, reserve worst case, record launch, lease epoch
    alt committed
        A-->>V: 202 queued or starting
        A->>G: warm up (only now)
        V->>A: poll status
        A-->>V: ready + single-use ticket (60 s)
        V->>R: WSS /ws, then hello with the ticket
        R->>G: WSS with proxy auth token
        Note over V,G: conversation, at most 180 s
        R->>L: settle actual seconds, release slot
    else refused
        A-->>V: reason (budget, quota, closed) and the sample gallery
    end
```

A request that never passed admission cannot start the GPU: the GPU endpoint rejects anything without the
proxy token, and only the relay holds it. Whether proxy auth works with WebSockets on the chosen provider is
verified first in M1b-05; the fallback is a sandbox created by admission and reached with a connect token.

## Engine interface

```python
class Engine(Protocol):
    name: str  # shown on the page with its revision
    frame_samples: int  # 1920 (12.5 Hz) or 3200 (7.5 Hz)

    def open(self) -> None: ...  # load weights, compile, warm up
    def start(self, seed: int) -> None: ...  # new conversation: reset every state
    def step(self, pcm: np.ndarray) -> StepOut: ...  # float32 [frame_samples] in
    def close(self) -> None: ...


@dataclass
class StepOut:
    pcm: np.ndarray  # float32 [frame_samples], agent audio of this step
    token: int | None  # fed token for display (None for engines without one)
    kind: str  # content | pause | ss | se | pend | none
```

Adapters: `fake` (tests), `llm_jp_moshi` (baseline, M1b), `paper_ja` (M6, wraps the authors' engine with the
Japanese profile). `start` must leave no state from the previous conversation (a test asserts it).

## Wire protocol v1 (browser <-> relay)

- Binary audio: 16-byte little-endian header `<BBHIQ` = `version=1, kind (1 mic, 2 agent), flags=0, seq,
  first_sample`, then mono PCM16LE at 24 kHz. Uplink packets carry 480 samples (20 ms).
- JSON control: client `hello{v, ticket}`, `end`; server `ready{engine, revision, frame_samples, deadline}`,
  `token{frame, id, kind, text}`, `closed{reason}`.
- The relay closes on a gap or duplicate in `seq`, when the oldest unread input is more than 400 ms old,
  at the deadline, after 45 s without user speech, and on any engine error. It never replays late input fast.
- The End button stops local playback and capture immediately, without waiting for the model.

### Messages

Audio is a binary WebSocket message, control a text message. `saplex.serve.protocol` packs and unpacks both; its
test vectors are in `tests/serve/protocol_vectors.json`, which the tests of the web client read too.

- **Audio.** Each direction numbers its packets from `seq` 0, and `first_sample` is the place of the first sample
  of the packet in the stream of its direction, counted from 0. A mic packet has exactly 480 samples, so its
  `first_sample` is `480 * seq`. An agent packet carries the audio of one step of the engine, `frame_samples`
  samples, so its `first_sample` is `frame_samples * seq`. A sample `x` of the engine (full scale is 1.0) goes on
  the wire as the integer nearest to `32768 * x`, limited to -32768..32767; a sample `s` of the wire is
  `s / 32768` for the engine.
- **Control.** One JSON object: `type` names the message and the other keys are its fields, for example
  `{"type": "hello", "v": 1, "ticket": "..."}`. The relay refuses a message of a client with a key missing or a
  key too many.

  | Message | Fields |
  |---|---|
  | `hello` | `v`: 1, the version of the protocol. `ticket`: the string that admission issued; it travels here, never in the URL |
  | `end` | none |
  | `ready` | `engine`, `revision`: the name of the engine and the revision of its weights. `frame_samples`: of the engine. `deadline`: seconds from this message until the relay ends the session |
  | `token` | `frame`: the `seq` of the agent packet of the same step, which is sent just before. `id`, `kind`: `token` and `kind` of that step. `text`: the token as text, for display |
  | `closed` | `reason`: why the relay closes the connection |

- **Size.** No message of a client is longer than 1024 bytes (a mic packet has 976). The server that hosts the
  relay is set to refuse longer ones, and the relay refuses a longer control message.

## Ledger

```sql
CREATE TABLE lease (
  id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, epoch INTEGER NOT NULL,
  state TEXT NOT NULL,              -- queued | reserved | starting | ready | active | closing | settled
  visitor_hash TEXT NOT NULL, reserved_cents INTEGER NOT NULL, billed_cents INTEGER,
  created_at TEXT NOT NULL, deadline_at TEXT NOT NULL, settled_at TEXT);
CREATE TABLE slot (id INTEGER PRIMARY KEY CHECK (id = 1), lease_id TEXT, epoch INTEGER NOT NULL);
CREATE TABLE period (key TEXT PRIMARY KEY, reserved_cents INTEGER NOT NULL, billed_cents INTEGER NOT NULL);
```

Rules: integer cents; `reserve` is one transaction (claim slot, check day and month totals including
outstanding reservations, insert lease, bump epoch); `settle` replaces the reservation with the actual cost;
a reaper settles leases past `deadline_at`; any accounting mismatch closes admission.
Reserved amount = price per second x (cold start + conversation + idle + teardown) for the worst case.
Tests use SQLite; production uses a managed store with transactions and unique keys.

## Limits (defaults, all configurable)

| Layer | Mechanism | Default |
|---|---|---|
| 1 | Provider workspace budget, separate workspaces for demo and training | $120 a month for the demo |
| 2 | Ledger with reserve-then-settle | $100 a month, 60 GPU-minutes a day |
| 3 | One GPU container; one conversation enforced by the slot and the engine | 1 |
| 4 | Session | 180 s cap, 45 s without speech, GPU stops after 180 s idle |
| 5 | Visitor | 2 sessions per visitor hash per day, bot check, Origin check, single-use ticket |
| 6 | Switches | opening hours, kill switch; auto-close on accounting mismatch, repeated silent replies, playback faults |

Failure paths tested without a GPU: cancel before start, duplicate request, month rollover, abnormal GPU
exit, lost termination notice, failed connection (still billed), ticket reuse, request without a ticket.

## Cost model

`isolated visit = P x (t_cold + 3 + 3) / 60`, `back-to-back visit = P x 3 / 60`, P = GPU + CPU + memory per hour.

| Configuration | P ($/h) | t_cold | Isolated | Visits per $100 (isolated / back-to-back) |
|---|---|---|---|---|
| Baseline LLM-jp-Moshi-v1 on L4 (4 cores, 16 GiB) | 1.06 | ~2 min | $0.14 | ~700 / ~1,900 |
| Paper engine on H200 (8 cores, 64 GiB) | 5.88 | ~8 min | $1.37 | ~70 / ~340 |
| Same with 192 GiB host memory | 6.90 | ~8 min | $1.61 | ~62 / ~290 |

Cold start and host memory are unmeasured; M0-10 measures them. Prices as of 2026-12-02 live in
`locks/prices.json`. Privacy: no audio or text of public sessions is stored; only metrics.
Routing: provider functions enter through US East by default; options and costs are in
`design-plan.md` section 9.6 and are measured in M1b-07.
