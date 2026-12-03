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

`llm_jp_moshi` is `LlmJpMoshiEngine(root)`: `root` is the directory with the files of `llm-jp/llm-jp-moshi-v1`, and
`open` needs the extra `moshi` (`moshi==0.2.13`), which nothing else in `saplex.serve` imports. The `token` of a
step is the text token that the model writes in that frame, with the kind `content`; a frame without text (the
tokens 0 and 3, `<unk>` and `[PAD]`) has no token and the kind `none`. `token_text(token)` of the engine is the
text of a token for display. The model never reads the audio of the first step of a conversation, so `start` runs
that step: every `step` returns a frame, and the model hears the user from the first frame on
(`docs/decisions/0011-baseline-first-frame.md`).

## Wire protocol v1 (browser <-> relay)

- Binary audio: 16-byte little-endian header `<BBHIQ` = `version=1, kind (1 mic, 2 agent), flags=0, seq,
  first_sample`, then mono PCM16LE at 24 kHz. Uplink packets carry 480 samples (20 ms).
- JSON control: client `hello{v, ticket}`, `end`; server `ready{engine, revision, frame_samples, deadline}`,
  `token{frame, id, kind, text}`, `closed{reason}`.
- The relay closes on a gap or duplicate in `seq`, when the oldest unread input is 400 ms old,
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
  | `closed` | `reason`: why the relay closes the connection, one of the reasons under "A connection" |

- **Size.** No message of a client is longer than 1024 bytes (a mic packet has 976). The server that hosts the
  relay is set to refuse longer ones, and the relay refuses a longer control message.

### A connection

1. **Origin.** The relay answers the WebSocket handshake with HTTP 403 unless the `Origin` header is exactly one of
   the allowed origins.
2. **Hello.** The first message is `hello`, within 10 s of the handshake.
3. **Ticket.** The relay redeems the ticket, which takes it out of use, and checks that the lease of the ticket
   still holds the slot: its epoch is the epoch of the slot. The seconds of the session count from here.
4. **Start.** `engine.start(seed)` with the epoch of the lease as the seed, then `ready`.
5. **Conversation.** The browser sends mic packets from the moment it has `ready`, each one when its 20 ms are
   captured. Audio that was captured earlier and is sent in one go arrives late by its length (see Pacing). For
   every frame that the engine reads, the relay sends one agent packet and, if the step gave a token, one `token`.
6. **Close.** The relay sends `closed{reason}` and closes with code 1000. It ends a connection that it accepted in
   no other way: a close without `closed` means that the connection or the relay broke.

| `reason` | The relay closes when |
|---|---|
| `end` | the browser sent `end` |
| `deadline` | the seconds of the session are over (the cap of 180 s) |
| `silence` | 45 s have passed since the last mic packet with a sample beyond ±1024, which is 1/32 of full scale or about -30 dBFS (since step 3 if there was none) |
| `sequence` | a mic packet does not carry the next `seq` and the next `first_sample`: a gap or a duplicate |
| `stale` | input is still unread 400 ms after it was due (see Pacing) |
| `protocol` | a message has no place: a first message other than `hello` of version 1, or later anything but a mic packet of 480 samples and `end` |
| `ticket` | no message came within the 10 s of step 2, the ticket is unknown, expired or used, or its lease has lost the slot |
| `engine` | `start` or `step` of the engine raised |

### Pacing

The mic stream is the clock of the session: sample `n` is due at `origin + n / 24000`, where `origin` is the
smallest `arrival - first_sample / 24000` over the packets received so far (the packet that travelled fastest
sets it). The reasons and the consequences are in `docs/decisions/0006-relay-pacing.md`.

- **Stale input.** The relay closes when the oldest sample that the engine has not read was due 400 ms ago. The
  delay counts wherever it arises: in the network, in a queue of the server, in an engine slower than real time.
  Time that the browser itself loses counts too: a capture that stalls, or a clock that runs slow (0.1 % is
  180 ms in 180 s).
- **No fast replay.** The engine reads one frame per frame time (80 ms for 1920 samples), never sooner. When it
  has to wait for input, the frame times count on from the arrival of that input, and when a step and its sends
  take longer than a frame time, from the moment these are over: lost time is not made up, and input that came
  late is read equally late until the session ends.
- **Bounded buffer.** Unread input waits in a ring of 400 ms and one packet (10 080 samples). A browser that sends
  faster than real time moves `origin` back, so its input is stale as soon as more than 400 ms are unread.

## Relay interface

`saplex.serve.relay` is an ASGI app for WebSocket connections and needs no web framework. Admission and the ledger
reach it only through the arguments below: the tests of the relay pass small fakes, M1b-04 passes the real ones.

```python
@dataclass(frozen=True)
class Grant:
    """What a redeemed ticket grants: one session on a lease of the ledger."""

    lease: str  # id of the lease, handed back to `ended`
    epoch: int  # epoch of the slot when the lease claimed it
    seconds: float  # the session ends this long after the ticket was redeemed


def relay_app(
    engine: Engine,
    *,
    revision: str,
    token_text: Callable[[int], str],
    origins: Collection[str],
    redeem: Callable[[str], Grant | None],
    slot_epoch: Callable[[], int],
    ended: Callable[[str, str, float], None],
):
    """Return the ASGI WebSocket app of the relay for `engine`, which the caller opens and closes.

    revision    revision of the weights of the engine, shown on the page next to `engine.name`
    token_text  the text of a token of the engine, for display
    origins     the values of the Origin header that may connect
    redeem      takes a ticket out of use and returns its grant, or None if the ticket is unknown, expired or used
    slot_epoch  returns the epoch that the slot of the ledger has now
    ended       is told once after every session: the lease, why the session ended and how many seconds it lasted
    """
```

- The relay calls, in this order: `redeem(ticket)`, `slot_epoch()`, `engine.start(grant.epoch)`, `engine.step`
  once per frame, `ended(lease, reason, seconds)`. Only then does it tell the browser.
- `ended` is called exactly once for every grant whose epoch is the epoch of the slot, whatever ends the session.
  `reason` is a reason of `closed`, or `disconnect` (the browser went away) or `error` (the relay itself failed;
  the exception goes on to the server), and `seconds` counts from the redemption. A grant with another epoch
  starts nothing and `ended` does not hear of it: the ledger has given the slot to a later lease.
- `Grant.seconds` is a duration, and every time of the relay is on the monotonic clock of the event loop: the
  relay never reads the wall clock, and a test runs it on a fake clock. Admission sets `seconds` to the cap of
  180 s, or to what is left of the lease if that is less.
- The callables and `engine.step` are plain functions that run on the event loop: while one of them runs, nothing
  else in the process does, and a session cannot end before a step returns. The relay reads input and checks
  `stale` and `silence` between its sends: while a send to the browser does not return (a browser that has
  stopped reading), only the deadline ends the session. M1b-05 decides where the engine runs, mounts the app at
  `/ws` and sets the limit of 1024 bytes per message in the server.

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
| Baseline LLM-jp-Moshi-v1 on A10 (4 cores, 16 GiB) | 1.31 | ~2 min | $0.17 | ~570 / ~1,500 |
| Baseline on L4 (4 cores, 16 GiB): no margin against the frame | 1.06 | ~2 min | $0.14 | ~700 / ~1,900 |
| Paper engine on H200 (8 cores, 64 GiB) | 5.88 | ~8 min | $1.37 | ~70 / ~340 |
| Same with 192 GiB host memory | 6.90 | ~8 min | $1.61 | ~62 / ~290 |

The baseline was measured in M1b-02 (`docs/reports/M1b-02-baseline.md`). One step of the engine takes 48.1 ms on an
A10 and 77.5 ms on an L4 (means over 303 frames; the slowest step took 49.0 and 80.2 ms), and a frame lasts 80 ms:
the L4 leaves the relay 2.5 ms per frame. The measurement points to the A10; the choice is the owner's (open point 2
of the report) and M1b-05 fixes the GPU class. The model has 16.8 to 16.9 GiB of the 22.1 GiB of either GPU in use.
The high-water mark of the host memory of the process (`ru_maxrss`, read at the end of the job) is 18.9 GiB, above
the 16 GiB of the row; it is the same after 100 and after 303 frames, so it is probably reached while the model
loads (the moment was not recorded). 4 GiB more are $0.03 an hour. The cold start of the baseline is still an
assumption (the job loaded the model in 18 to 29 s); M1b-05 measures it.

Cold start and host memory of the paper engine are unmeasured; M0-10 measures them. Prices as of 2026-12-03 live in
`locks/prices.json`. Privacy: no audio or text of public sessions is stored; only metrics.
Routing: provider functions enter through US East by default; options and costs are in
`design-plan.md` section 9.6 and are measured in M1b-07.
