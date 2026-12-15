# 07 Serving, admission and cost control

## Components

| Component | Runs on | Responsibility |
|---|---|---|
| Static site | CDN | explanation, consent, local microphone check, sample gallery; works with zero GPUs |
| Admission | CPU | bot check, per-visitor quota, queue, the single slot, budget reservation, ticket |
| Ledger | transactional store | reservations, leases, settlement, daily and monthly totals |
| Relay | CPU, and the GPU worker for the conversation | validates ticket, Origin and lease epoch; forwards audio both ways; enforces pacing and deadlines |
| GPU worker | GPU, not public | one engine, one conversation at a time, paced beside the engine ("Worker link"); requires a proxy auth token |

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
        A->>G: warm up (only now, and only for the lease that holds the slot)
        A-->>V: 202 queued or starting (ready at once if the engine is warm)
        V->>A: poll status
        A-->>V: ready + single-use ticket (100 s)
        V->>R: WSS /ws, then hello with the ticket
        R->>G: WSS with proxy auth token
        Note over V,G: conversation, at most 60 s
        R->>L: settle the time that the lease held the slot, release slot
    else refused
        A-->>V: 403 and the reason (budget, quota, closed, ...), the page shows the sample gallery
    end
```

A request that never passed admission cannot start the GPU: the GPU endpoint rejects anything without the
proxy token, and only the gateway (admission and the relay) holds it. The worker is a Modal Server, whose proxy
refuses a request without the token before it reaches a container (`docs/decisions/0012-demo-on-modal-servers.md`).
That a WebSocket passes with the token is the first check of the first deployment
(`docs/reports/M1b-05-deploy.md`); the fallback is a sandbox created by admission and reached with a connect token.

## Admission API (browser <-> admission)

`saplex.serve.admission.Admission` is an ASGI app for HTTP requests and needs no web framework. The body of a request
and of an answer is one JSON object; the server does not read `Content-Type`.

| Request | Answer |
|---|---|
| `POST /api/session` with `{"key": "...", "bot": "..."}` | `202` and the session |
| `GET /api/session/{id}`, `GET /api/session/{id}?wait` | `200` and the session |
| `DELETE /api/session/{id}` | `200` and the session as the request leaves it |

Every other answer is `{"reason": "..."}`: `403` for a refusal (table below), `400` with `request` for a POST whose
body is not the object above, `404` with `unknown` for a session or a route that does not exist.

- **Limits.** The answer to a POST from an allowed origin, a session or not, also carries
  `"limits": {"session_s", "silence_s", "visitor_sessions", "head_s", "head_wait_s"}`: the cap of a session and the
  silence that ends one, in seconds, the sessions of a visitor a day, as they are in force (`SAPLEX_SESSION_S`,
  `SAPLEX_SILENCE_S`, `SAPLEX_VISITOR_SESSIONS`), and the estimate of the head's build and the most that a visitor
  waits for it ("While the head is built"). The page writes its texts from them ("Web client"). No other answer
  and no message of the relay names them.

- **Request.** `key` is the request key: 1 to 64 ASCII characters that the browser draws at random (a UUID) when the
  visitor presses start. A POST that is sent again with the same key is answered with the same session and reserves
  nothing twice. `bot` is the token of the bot check; a token is good for one request, so a POST that is sent again
  carries a new one. A body has at most 4096 bytes.
- **Session.** `{"id": "...", "state": "..."}` and what the state adds. The server draws `id` at random, and it is
  all that GET and DELETE ask for, so the browser keeps it to itself. It travels in the path of those requests: who
  reads an access log while a session is `ready` could ask for its ticket, so the gateway writes no access log
  (see "Deployment").

  | `state` | The session | Added |
  |---|---|---|
  | `queued` | waits for the slot | `position`: 1 is next; `estimate`: a session of 60 s for each place before it |
  | `starting` | holds the slot; the engine has been asked to start and is not ready | `estimate`: `START_S` (the measured whole start, with or without a head), or `RESTORE_S` where the worker starts from its memory snapshot (`SAPLEX_SNAPSHOT`), less the seconds since the claim, at least 0 |
  | `ready` | holds the slot and the engine is ready: the browser connects to the relay | `ticket`: goes into `hello`; while the head is built, `phase` and `left` ("While the head is built") |
  | `active` | has redeemed a ticket: the conversation runs | |
  | `ended` | is over, however it ended | |

  `estimate` is in whole seconds, information only: no wait holds the slot longer for it. While the worker builds its
  head behind its start ("The head's switch"), the answer of a session that is `queued`, `starting` or `ready` also
  has `"building": true`; the gateway knows it from the body of the worker's last answer to HTTP, and with a head
  pack from no answer at all: a cold start ends with the head to build ("Worker link").

- **Polling.** The answer to the POST has any of the states: `ready` when the slot is free and the engine warm,
  `ended` when the key is that of a session that is over. Unless it is `ready` or `ended`, the browser sends a GET
  every 2 s until the state is one of the two. The GET moves the queue: the first session of the queue takes the
  slot when it asks and the slot is free. A session that is `queued` and has not asked for 30 s loses its place and
  is `ended`. While admission is closed (opening hours, kill switch) nobody takes the slot from the queue: the GET
  of a session that is `queued` ends it, at no cost. Every answer with `ready` carries a new ticket.
- **Time.** From the moment it takes the slot, a session has the seconds of its lease (`Limits.lease_seconds`: cold
  start, 100 s for the ticket, 60 s of conversation) to be over. The 100 s (`TICKET_S`) are the longest wait for the
  head (20 + 60 + 15 s) and 5 s to ask again and connect, so that a conversation after it has its 60 s. A session whose engine is not ready or whose ticket
  is not redeemed in that time is `ended`, and a ticket that is redeemed late opens a shorter conversation.
- **DELETE** cancels a session that has not begun. `queued`: it leaves the queue and costs nothing. `starting` and
  `ready`: it gives up the slot, its tickets are void, and its lease is billed the whole reservation, because the
  start of the engine cannot be taken back; but a session on a countdown ("While the head is built") is billed the
  time for which it held the slot and is no session of its visitor but a wait ("Quota"). `active` stays as it is (the browser ends a conversation with `end` on
  the WebSocket), and `ended` stays `ended`.
- **Refusals.** A request is checked in the order of this table, and the first check that fails answers.

  | `reason` | The request is refused when |
  |---|---|
  | `origin` | (any request) the `Origin` header is not exactly one of the allowed origins |
  | `closed` | it comes outside the opening hours, or the kill switch is on; a session that holds the slot runs on, one that waits is `ended` at its next GET |
  | `bot` | the bot check does not accept the token |
  | `mismatch` | the books of the ledger do not agree (see Ledger) |
  | `budget` | the reservation would take the day or the month above its cap |
  | `quota` | the visitor has had the sessions of the day |
  | `full` | 5 sessions wait for the slot |

- **Origins.** The page lives on another origin than the API, so the browser sends `Origin` with every request and
  asks with `OPTIONS` before a POST with a JSON content type and before a DELETE. An answer to an allowed origin
  names it in `Access-Control-Allow-Origin` and allows the methods POST, GET and DELETE and the header
  `Content-Type`; `OPTIONS` is answered with `200` and `{}`. Every answer carries `Cache-Control: no-store`.

### Admission interface

```python
class Admission:
    """The ASGI app of the HTTP API of admission; its `redeem` and `ended` are those that the relay asks for.

    ledger     the ledger; its `slot_epoch` is the third thing that the relay asks for
    key        key of the HMAC of the tickets, from the secret store of the deployment
    salt       key of the HMAC that turns the address of a visitor into the visitor hash
    origins    the values of the Origin header that may call the API
    cost       the price in cents of holding the engine for the given seconds, with the idle time and the teardown
               that follow them; `cost(ledger.limits.lease_seconds)` is what a lease reserves
    bot_check  says whether the token of the bot check is good
    is_open    says whether admission is open at the given time: the opening hours and the kill switch
    warm       asks the engine to start, as often as it is called, and says whether the engine is ready
    building   says whether the engine, as it said last, builds its head behind its start: a conversation that
               begins meanwhile runs with the head off (spec 07, "The head's switch")
    start_s    the estimate of the start of the engine, for the page
    now        the wall clock, as an aware datetime
    """

    def __init__(
        self,
        ledger: Ledger,
        *,
        key: bytes,
        salt: bytes,
        origins: Collection[str],
        cost: Callable[[float], int],
        bot_check: Callable[[str], bool],
        is_open: Callable[[datetime], bool],
        warm: Callable[[], bool],
        building: Callable[[], bool],
        start_s: float,
        now: Callable[[], datetime],
    ) -> None:
```

- What admission cannot work out itself comes in as an argument, and the gateway passes the real ones (see
  "Deployment"): the bot check of the provider, the opening hours with their time zone and the kill switch behind
  `is_open`, the prices behind `cost`, the start of the GPU worker behind `warm`, and what the worker's last answer
  said of its head behind `building`. The relay gets
  `redeem=admission.redeem`, `slot_epoch=ledger.slot_epoch`, and an `ended` that closes the connection to the
  worker and then calls `admission.ended`.
- **No engine before the commit.** `warm` is called in one place only, and a ticket is made there only: for a lease
  that a committed transaction of the ledger has returned as the holder of the slot. The relay starts the engine
  only after `redeem`, which needs such a lease too.
- **Visitor hash.** HMAC-SHA256 under `salt` of the address in `scope["client"]`, which the gateway sets to the
  address of the visitor as the proxy of the provider names it (see "Deployment"). The address itself is neither
  stored nor logged.
- **Billing.** A session that the relay ends is billed `cost(seconds)` for the seconds from the claim of the slot
  until `ended` is called, on the wall clock: the cold start and a wait for the browser cost as much as the
  conversation. So is a lease whose countdown ends without a conversation, by `expire` or DELETE ("While the head
  is built"), and it is no session of its visitor but a wait ("Quota" of "Ledger"). A lease that held the slot and is over in any other way
  (cancelled, or reaped at its deadline because the notice of the relay was lost, the GPU died or the browser never
  came) is billed its whole reservation.
- The callables are plain functions that may wait. The gateway answers every request in a thread (see
  "Deployment"), so their wait holds up no conversation; `redeem` and `ended` are called by the relay, on its
  event loop. Every call of the ledger is a transaction that writes to the store, also the one of a GET.

### Ticket

`<lease>.<epoch>.<expiry>.<mac>`: the id of the lease, the epoch of the slot when the lease claimed it, the time
from which the ticket is refused (whole seconds since 1970-01-01 UTC: 100 s after the second in which the ticket was
made), and the HMAC-SHA256 of the text before the last dot as hexadecimal digits. The key is passed to `Admission`
and never logged.

- `redeem` compares the MAC in constant time, then the expiry with the clock, releases what `expire` releases, then
  asks the ledger to begin the session of the lease (`Ledger.activate`), whose countdown ends there. The grant has the cap of 60 s, or what is left of the lease if that is
  less.
- **Single use** is that step of the ledger: one transaction moves the lease from `reserved` to `active` if it still
  holds the slot with the epoch of the ticket. It lives in the store, so a ticket stays used across a restart of the
  process, and of the tickets of one lease the first that is redeemed voids the others.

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

An engine may also have `rest(seconds)`: the relay calls it behind every step with the time that is left until
the next frame is due, and the engine may use that time and no more (`paper_ja` gives it to its head). An engine
whose `head_pack` is not None offers the visitor its head, and the relay starts it `start(seed, head=...)` (see
"The head's switch").

Adapters: `fake` (tests), `llm_jp_moshi` (baseline, M1b), `paper_ja` (offline since M2-07, served in M6: wraps the
authors' engine with the Japanese profile). `start` must leave no state from the previous conversation (a test asserts it). What an engine
does slowly once (a compilation, a lazy import, the first step of a kind), it does in `open` or `start`, before the
relay sends `ready`: the relay gives a slow early step no grace (`docs/decisions/0020-late-frame.md`).

`llm_jp_moshi` is `LlmJpMoshiEngine(root)`: `root` is the directory with the files of `llm-jp/llm-jp-moshi-v1`, and
`open` needs the extra `moshi` (`moshi==0.2.13`), which nothing else in `saplex.serve` imports. The `token` of a
step is the text token that the model writes in that frame, with the kind `content`; a frame without text (the
tokens 0 and 3, `<unk>` and `[PAD]`) has no token and the kind `none`. `token_text(token)` of the engine is the
text of a token for display. The model never reads the audio of the first step of a conversation, so `start` runs
that step: every `step` returns a frame, and the model hears the user from the first frame on
(`docs/decisions/0011-baseline-first-frame.md`).

`paper_ja` is `PaperJaEngine(profile, base, tokens)`: `profile` is in the authors' format, with the paths and MD5
of the files that `scripts/run_paper.py::pack` writes. The worker loads `configs/serve/profile_ja_live.yaml`: the
profile of the offline evaluations, `configs/serve/profile_ja.yaml`, with the authors' room tone of -78 to
-63 dBFS laid under the user's channel in the engine (`frontend.floor_bands`), as in the training of stage 4. A
browser's noise suppression leaves digital silence between two utterances; the records of the evaluations carry
their own room tone and get none (`docs/decisions/0071-room-tone-under-the-served-microphone.md`). `base` is the
file of `llm-jp/llm-jp-moshi-v1` and the file of Qwen3-Omni with the embedding table, for our talker; `tokens`
are the bytes of the ordinary tokens. It runs in the authors' environment (their package, Python 3.10) on a GPU. The authors'
session, codec and stepping of the talker are theirs; ours are the talker (candidate D with its trained parts,
behind the prefix of its training as the voice prompt) and the content mask, under which their state machine
samples. Since M3-04 the thinker is full-duplex (stage 3a or later): their runner reads the user's frame and the
thinker's own token at every frame, and the thinker takes the floor by itself (the half-duplex runner of
`docs/decisions/0046-half-duplex-paper-engine.md` is gone, as its undo says). Where the user has just ended a turn (6 or more frames above the relay's microphone threshold while the agent is
silent, then 8 to 25 quiet frames), the logit of SE can gain a bias (`Ear.bias`), so that a thinker that is unsure of
an unfamiliar voice takes the floor (`docs/decisions/0072-a-nudge-to-take-the-floor.md`: 4). Both profiles name the
C2 pack (decision 0151) at temperature 1.0 while the agent is silent, and the nudge is off, 0 (decision 0160). `open` runs a dry conversation, so
that no first step is left for a served one; `start` re-arms the authors' session (about 1 s) and resets the mask.
`report()` ends the conversation and returns what their session measured of it. `end()` ends it too, when the
relay says that it is over, and returns the level of its room tone for the log; an engine that was given a folder
writes the recording of the conversation there at that moment ("Debug recording" below).

The step is ours too (`saplex.serve.engines.paper_step`: the tick of their session, the step of their thinker runner
and the state machine with the content mask and the nudge, in one function). It gives the same fed tokens, kinds,
sampled tokens, codes and PCM as theirs, bit for bit, with fewer waits of the host for the GPU
(`docs/reports/M7-A5-step.md`); `tune(ours=())` brings theirs back, part by part (`PARTS`); the thinker step is theirs while their graph is not
compiled. Mimi runs under CUDA
graphs where the profile key `frontend.mimi_cuda_graph` says so (both served profiles do), and the garbage collector rests from `start` to
the end of the conversation. `start(seed, deltas)` runs a conversation on other trained parts of the thinker: None
(the profile's), `"bare"` (without their LoRA) or the file of a checkpoint of the trainer; they are copied in place
by the authors' `swap_deltas` (about 20 ms once read, 0.4 s the first time), the compiled graph stays.

### The streaming ear

A thinker whose file has `ear.*` hears through the streaming ear (decision 0099, spec 04 "Streaming ear"); one
with `user_in_proj.*` hears through the authors' Mimi encoder, and for it nothing below exists.

- **The pack.** `pack` writes such a thinker as `paper_ja.folded` gives it: the whole ear in bf16 under `ear.*`,
  every LoRA of the ear in the weights of its layer (`lora.merge`), and the three keys of the audio adapter as
  zeros of one byte (the authors' loader asks for them). The trainer's checkpoint itself is not a file of the
  engine: `start(seed, deltas)` takes the `model.pt` of another pack of the same ear, and copies its ear in place
  too. A set of the other ear raises ValueError, changes nothing and does not stay on the device.
- **The step.** `paper_step.Hearing` stands in the place of the authors' encoder and gives the thinker a vector a
  frame where Mimi gives codes: `ear.down` to 16 kHz, `ear.mel` behind the 240 samples before the frame with the
  floor under the largest value so far, `ear.step` under the autocast of training, as one CUDA graph. These are
  the functions that training calls, in its order (`duplex_data.user_wave`, `thinker_loss.user`), and the tests
  hold the engine's vectors against `thinker_loss.user` on the whole wave. The room tone of the profile is laid
  under the frame before the ear, as before Mimi. Our tick and our step are needed (`tune(ours=())` raises); the
  record of a conversation has zeros for the user's codes. `report()["ear"]` is `student` or `mimi`.
- **State.** `Hearing.kept`, on the GPU, of fixed sizes however long the conversation is: the last 48 samples at
  24 kHz and 240 at 16 kHz, 8 mel frames, the largest log-mel value, and the keys and values of every layer for
  the last 103 frames (8.3 s). The thinker's offline encoder stays beside the ear, for the head.
- **Reset.** The authors' `new_session` resets it when a conversation starts, and the engine empties it when one
  ends (`end`, `report`, the next `start`), on the GPU thread. A reset empties `kept`, steps once on silence and
  empties `kept` again: the step writes over what the CUDA graph holds of the last frame (its own copy of the
  1,920 samples, the vector, and what is between them). It is written nowhere: not to a file, not to a log. What
  the thinker itself read of a conversation stays in the authors' engine until the next `start`, as with Mimi.

Measured (`docs/reports/M7-B10-engine-student.md`): the ear is 3.2 ms of a step of 49 to 51 ms (p99 51 to 58 by
the container, 53 with the head in slices); in the mean its vectors are 1.0% of the mean value from training's on
dev audio, as far as training's own bf16 is from float32 in the mean (1.03%), and the worst frame is 5.1% from it
where training's own worst is 2.7%. Over 10 minutes its time and its memory do not move and the mean stays (0.97%
in the first minute, 1.03% in the last); the worst frame is 2.1% in the first minute and 6.6% in the last, and
training's own worst in those minutes was not measured. `profile_step` passes the ear when the mean and the worst
frame are both at most twice training's own on the same frames (`within`).

### The head

The head (`saplex.serve.engines.head`, an engine built with `head=<persona>`; without it nothing below exists and
the engine is as before) is the same thinker without its LoRA, behind the thinker's own offline ear, writing the
answers that the mouth delegates. It has no weights of its own: `twin` is the thinker's tree again with the frozen
layers in the place of the LoRA wrappers, and `Head` keeps a cache (2,048 tokens, the persona read once) and a
compiled token step on it. Its work is cut into slices that a job names before doing each: `mel` (the features of
one window, on the host), `hear` (one 8 s window of the ear), `read` and `part` (12 layers over a piece of
prompt), `step` (one token). `fill(job, kind, due, costs)` runs slices on the mouth's GPU thread and starts one
only if its budget ends before `due` (`budgets`: 1.25 times the 99th percentile measured). `Beside.warm`
measures them once, behind the start (`build`, "The head's switch"), on 50 turns of noise, behind one pass over
every length that the rest of a turn can have (a length that is new is slow once), a turn at a time; they stay as
they are, so a slice that is slow in a conversation
delays the next step by the excess and does not keep its kind from starting again. A slice that raises ends the
head for the conversation, logged; the mouth goes on.

- **When the head works.** `PaperJaEngine.rest(seconds)`, which the relay calls behind every step, gives the head
  the time until the next frame is due; `step` itself only tells it the frame and its level (`Beside.hear`).
- **Hearing.** The ear attends inside windows of 8 s (100 frames), so a window that is whole is final: the head
  hears it and reads it into its cache while the user speaks (`Head.listen`), never again. The rest of the turn
  (under 8 s) is heard when a script is written, and again if the user goes on. A turn is capped at 4 windows
  (`script.CAP`, 32 s, the quiet frames before the script is written included: 1 of a delegated turn, else 3): a
  longer one gets no script, and its first 32 s stay in the cache as a turn.
- **History.** The cache keeps the conversation in the layout of the native runner (`saplex.eval.native`): each
  turn of the user and behind it the script that the head wrote for it, whole or as far as it got; a turn without
  a script keeps its whole windows. When a new turn might not fit (`ROOM`, 512 slots), everything but the persona
  is forgotten. When a conversation starts or ends, the slots behind the persona are zeroed and the last script
  is dropped (`Head.clear`, on the GPU thread): nothing of a conversation stays in the head for the next one.
- **The three tokens** (`saplex.serve.engines.script`, `docs/decisions/0101-the-script-as-text-between-two-frames.md`):
  delegate `<tool_call>` 151657, script-start `<tool_response>` 151665, confirmed `</tool_response>` 151666. The
  mouth emits delegate as a word piece of its channel: the content mask allows it where the turn may end, in a
  conversation with a head alone, as the first word piece of a turn of the mouth and once in each turn of the
  user (`Mask.asks`: set when the mouth takes the floor in a turn of the user that is not delegated, nor was,
  and cleared by the first word piece of the mouth's turn; never set once the head has failed); the engine
  returns no token for it and tells the head. The token is no
  word piece of the reply: the repetition rules do not remember it, and the talker reads PAD for it (the row
  of the canonicalizer's table, which `_head` adds to a table without it). The mask
  gets the row once the head is built (`Mask.delegate`, `PaperJaEngine._head`): until then the engine is the one
  without a head to the last tensor on the device, which the mouth's sampled tokens depend on.
- **The turn and the rule** (`script.advance`, `script.feed`, pure). A frame is loud above `MIC_PEAK`. The head
  starts a script behind 3 quiet frames (`LIKELY`), or behind 1 if the mouth has delegated. A loud frame before
  8 quiet ones (`END`) throws the script away: it was written from half a turn. Behind 8 quiet frames the turn
  has ended, and a loud frame opens the next turn. The mouth is fed only if it has delegated, the script is of
  the whole turn and the turn has ended: script-start, the tokens as they are written, and confirmed only behind
  the last token of a whole script. A script that the next turn overtakes is never confirmed; the delegation
  goes over to that turn. Behind 100 frames (`LATE`, 8 s: a whole script at a position every other frame) of
  waiting the delegation is given up, and one made before anybody has spoken is dropped at once: there is no
  turn to answer. The mouth is never held: with no script it goes on by itself.
- **The feed.** A position of the script is text between two frames, as the prompt is read: the token's own
  embedding through the mouth's layers into the mouth's cache, no user frame, nothing sampled, the talker not
  stepped (`position`: a twin of the mouth's tree with the token's 8 routed experts and each LoRA merged into
  its projection, 1.8 GB of weights that are made again when `start` swaps the trained parts, and a compiled
  graph of its own; the mouth's own graph computes all 128 experts and each LoRA beside its layer, 31 ms a
  position, the thinker's graph in `docs/reports/M7-A5-step.md`). As many positions are fed between two steps as
  fit their budget. A script takes at most 42 positions (`MOST` 40 tokens and the two markers); the
  conversation's frames are counted without them, and a script is not begun when the cache has no room for it:
  the head is then off until the conversation ends.

- **The bias and the safety net** (settings of `tune`, off unless set; decisions 0116 and 0117).
  `delegate=<bias>` is added to the logit of the delegate token wherever the mouth may delegate. With `net=True`
  the mouth may sample nothing but that token there while `script.must` holds: the head's script of the whole
  turn so far (it writes one for every turn, from the third quiet frame) has a number, a time or a name by the
  rule `script.FACT` (digits, numerals, a numeral before a counter, katakana, a title behind a name; no
  dictionary, so loan words count), and the turn is not delegated and was not. The head has no transcript: the
  net reads what the head would answer. Neither acts without the head, behind the first word piece of the
  mouth's turn (a script that has its fact only then is not caught), or once the head has failed.
- **What was fed.** `PaperJaEngine.fed` has every position of text of the conversation, (the frame it stands
  before, the token), for the measures (`06-evaluation.md`).

Measured (`docs/reports/M7-A6-co-location.md`, `docs/reports/M7-D1-head.md`), not guaranteed by the rule: without
the head, and with a head that hears and writes but is never asked, the mouth leaves what it leaves alone; with
scripts its step p99 stays under 61 ms, and the rare steps of 80 ms or more are as frequent without a head. A
script's first token is fed 0.7 to 0.8 s behind the turn and CONFIRMED 0.12 s a token behind that (3.2 s at the
median, 20 tokens) on the fastest of three containers, up to 18% later on the others (about 0.14 s a token, a
median near 3.8 s): a frame holds two tokens of the head or one position (16 ms), not both. The table of the
report is of the code of M7-B10 (0.136 s a token on its container). The head adds 2 GB; with the compiler's cache
about 20 s before the worker listens and 32 to 35 s of turns of noise behind it (`docs/reports/M7-C7-cold-start.md`). On a slower container (the mouth's step at 54 ms) a position is at the edge of what
a frame leaves, and the head may feed nothing.

### The head's switch

The visitor chooses the head on or off before a conversation, in `hello` (`head`), and the choice holds for the
whole conversation: a later `hello` is a message without a place and closes the session with `protocol`. The
worker of the paper engine offers the choice only with a head pack (`SAPLEX_HEAD`, the file of the thinker with
the head LoRA): `paper_worker` then opens the engine with its head (the persona of `configs/persona_ja.txt`) and
sets `head_pack`; `open` reads the pack and swaps it in and back, so one that is missing, of the other ear or of
another LoRA stops the worker at its start, and no conversation waits for the file. `open` also stops for a head
pack that differs from the profile's thinker in more than its `lora.*`: the two arms of the switch are one mouth. **On** is `start(seed, head=True)`: the head pack's trained parts over the base weights (swapped
in place as other `deltas` are) and the head beside the mouth. **Off** is `start(seed, head=False)`: the profile's
thinker, the start pack, alone, with the delegate token banned and the head fed nothing: the mouth of stage C, to
the token (`tests/serve/test_paper_engine.py`). A swap that fails after its first copy leaves no set marked as in
place: the next `start` copies its own whole. An engine without a head pack offers no choice: the relay starts it
as ever for `head: false`, and closes a `hello` with `head: true` with `protocol` before any start, with an error
in the log: the page offers what the worker lacks (`HEAD` of `app.js` is true and `SAPLEX_HEAD` is empty). The page
shows the choice only where `HEAD` says that the server offers it. The line `conversation` of the log says
`the head on` or `the head off`.

**While the head is built** (M7-C7). The worker opens the engine with `open(later=True)`: the mouth, then the head
with its positions of text and the check of its pack, and listens; `Beside.warm`'s turns of noise come behind,
one turn a piece (`PaperJaEngine.build`), which `worker_app` runs from the server's start (the ASGI lifespan), each
under the lock of the conversations: a piece never runs while a conversation does, and a connection waits for the
piece that runs, no more. Until the last piece `beside` is None, and every conversation runs with the head off,
whatever `hello` chose, never refused: its `ready` has `building: true`, and the line `conversation` says
`the head off, not built yet` if the head was chosen. Meanwhile the worker's answer to HTTP is
`{"building": true}` and admission's answers carry `building` (Admission API). The page asks for the head only once
admission says that it is built, so that `ready` is a race; the page then shows the owner's earlier line ("Web
client"). A piece that fails ends the build, logged: the worker serves with the head off and no longer says
`building`, so that admission holds nobody for a head that will not come; every `ready` then says `building` (a
head chosen runs off). `open()` without `later` builds it all, as before.

**The window: the visitor chooses** (the owner, 2026-12-10). A session that is `ready` while the head is built holds
the slot without a conversation on a countdown of admission, whose `phase` and whole seconds `left` its answers
carry; 3 s after a countdown is over (`GRACE_S`: the page shows the `left` of its last answer, up to a poll old and
rounded up, and a press while it shows some is not refused), admission releases the slot (`Admission.expire`, before
every request and every second from the gateway, whether or not the page still asks):

| `phase` | Begins | Lasts | Then |
|---|---|---|---|
| `choose` | with the first `ready` answer while `building` | 20 s (`CHOOSE_S`) | released |
| `wait` | with a `GET ...?wait` in `choose` (or that first answer, if it is one) | 60 s (`HEAD_WAIT_S`), from the end of `choose` at the latest | `late` |
| `press` | with an answer that finds the head built in `choose` or `wait` | 15 s (`PRESS_S`) | released |
| `late` | at the end of `wait` | 15 s | released |

In `wait` the answer also has `estimate`: `HEAD_S` (34.5 s, the window as measured) less the seconds since the
countdown began, at least 0. A redeemed ticket ends the countdown (the page asks for the head only in `press`); a
DELETE gives the slot up at once. A lease whose countdown ends without a conversation is billed `cost` of the seconds
since its claim, as a session is, and is no session of its visitor but one of its 3 waits of the day
(`Ledger.cancel` with `held_cents`; "Quota" of "Ledger"); the
countdown goes only once the ledger has done so, so that a transaction that fails is tried again by the next sweep.
The countdowns live in the gateway's memory: a restart of the gateway leaves the lease its deadline, as before. A
countdown ends `CUT_S` (2 s) before the deadline of its lease at the latest, and its `left` reaches 0 `GRACE_S`
before that: an engine ready late leaves a wait, not a lease that the reaper settles at its deadline as a session. The
longest hold without a conversation is 20 + 60 + 15 + 3 = 98 s; `TICKET_S` is 100 s, those and 2 s for the page to
ask once the engine is ready, so that a conversation after it has its 60 s within the lease. The build moves whenever
no conversation runs, the countdowns and the gaps between sessions included: after a cold start, a visitor who waits
for the head behind a first session of 60 s has it 30 s after that session (`docs/reports/M7-C7-cold-start.md`).

The head pack of a head LoRA is `paper_ja.head_pack(profile, run)`: the file of the profile's thinker with the
`lora.*` of the run's `model.pt` in the place of its own, written once as `<run>/pack.pt` (the measures of
`06-evaluation.md` write it, under another name first); a run whose rows or `proj` are not the profile's is
refused, and so is, at every call, a `pack.pt` that was written from another profile. A head LoRA is
**provisional** unless the `result.json` beside its pack says `"provisional": false` (`04-thinker-training.md`):
`paper_worker` does not start with a provisional one in an open deployment (`SAPLEX_OPEN=1`,
`paper_ja.released`; decision 0118). The code has no other notion of a release candidate.

## Wire protocol v2 (browser <-> relay)

Version 2 adds the choice of the head to `hello`. A client of version 1 is refused as any other version is: its
`hello` closes the session with `protocol`, and the page of that version tells the visitor that the connection
failed.

- Binary audio: 16-byte little-endian header `<BBHIQ` = `version=2, kind (1 mic, 2 agent), flags=0, seq,
  first_sample`, then mono PCM16LE at 24 kHz. Uplink packets carry 480 samples (20 ms).
- JSON control: client `hello{v, ticket, head}`, `end`; server `ready{engine, revision, frame_samples, deadline[, building]}`,
  `token{frame, id, kind, text}`, `closed{reason}`.
- The relay closes on a gap or duplicate in `seq`, when the oldest unread input is 1.5 s old,
  at the deadline, after 20 s without user speech, and on any engine error. It never replays late input fast;
  late silence it leaves out.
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
  `{"type": "hello", "v": 2, "ticket": "...", "head": false}`. The relay refuses a message of a client with a key missing or a
  key too many.

  | Message | Fields |
  |---|---|
  | `hello` | `v`: 2, the version of the protocol. `ticket`: the string that admission issued; it travels here, never in the URL. `head`: true or false, the visitor's choice of the head for the whole conversation ("The head's switch") |
  | `end` | none |
  | `ready` | `engine`, `revision`: the name of the engine and the revision of its weights. `frame_samples`: of the engine. `deadline`: seconds from this message until the relay ends the session. `building`: true, only while the engine builds its head: the conversation runs with the head off ("The head's switch") |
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
4. **Start.** `engine.start(seed)` with the epoch of the lease as the seed (`start(seed, head=...)` for an engine
   that offers the head), then `ready`.
5. **Conversation.** The browser sends mic packets from the moment it has `ready`, each one when its 20 ms are
   captured. Audio that was captured earlier and is sent in one go arrives late by its length (see Pacing). For
   every frame that the engine reads, the relay sends one agent packet and, if the step gave a token, one `token`.
6. **Close.** The relay sends `closed{reason}` and closes with code 1000. It ends a connection that it accepted in
   no other way: a close without `closed` means that the connection or the relay broke.

| `reason` | The relay closes when |
|---|---|
| `end` | the browser sent `end` |
| `deadline` | the seconds of the session are over (the cap of 60 s, a hard stop: the gateway ends the session then, whatever the page or the worker does) |
| `silence` | 20 s have passed since the last mic packet with a sample beyond ±256, which is 1/128 of full scale or about -42 dBFS (since step 3 if there was none) |
| `sequence` | a mic packet does not carry the next `seq` and the next `first_sample`: a gap or a duplicate |
| `stale` | input is still unread 1.5 s after it was due (see Pacing) |
| `protocol` | a message has no place: a first message other than `hello` of version 2, or later anything but a mic packet of 480 samples and `end` (a second `hello` too: no switch of the head in mid-conversation), or a `hello` with `head: true` for an engine without a head pack |
| `ticket` | no message came within the 10 s of step 2, the ticket is unknown, expired or used, or its lease has lost the slot |
| `engine` | `start` or `step` of the engine raised, or the worker was not reached or went without a reason ("Worker link") |

### Pacing

The mic stream is the clock of the session: sample `n` is due at `origin + n / 24000`, where `origin` is the
smallest `arrival - first_sample / 24000` over the packets received so far (the packet that travelled fastest
sets it). The reasons and the consequences are in `docs/decisions/0006-relay-pacing.md` and, for the slack and the
silence that is left out, in `docs/decisions/0064-a-second-of-slack-and-quiet-speech.md` and
`docs/decisions/0113-stale-after-one-and-a-half-seconds.md`.

- **Stale input.** The relay closes when the oldest sample that the engine has not read was due 1.5 s ago (0.4 s
  until decision 0064: one lost packet between Japan and the gateway holds the stream back for about 0.25 s; 1 s
  until decision 0113: an uplink gap of 0.93 s in the load test of M6-03 was within 10 ms of that limit). The
  delay counts wherever it arises: in the network, in a queue of the server, in an engine slower than real time.
  Time that the browser itself loses counts too: a capture that stalls, or a clock that runs slow (0.1 % is
  60 ms in 60 s).
- **No fast replay.** The engine reads one frame per frame time (80 ms for 1920 samples), never sooner. When it
  has to wait for input, the frame times count on from the arrival of that input, and when a step and its sends
  take longer than a frame time, from the moment these are over: lost time is not made up by reading faster.
- **Late silence is left out.** While a frame and 0.3 s wait unread and neither they nor the frame before them
  hold a mic packet with speech (the level of `silence`), the oldest frame of them is not read; the frames beside
  speech are always read. Input that came up to 1.5 s late is so read about 0.3 s late again once the user pauses,
  and the pause is that much shorter for the engine. The 0.3 s are kept on purpose: they carry the steps, and
  with them the audio of the agent, over the next hiccup of that size; a longer one makes a step wait. A step
  that is due first takes what has already arrived, so this also holds behind an engine whose steps take a frame
  time or more. Input faster than real time is not late: once `origin` lies more than 1.5 s before the session,
  nothing is left out and the input is stale as below. The packets and the tokens of the agent count the frames
  stepped, so its audio has no gap.
- **Bounded buffer.** Unread input waits in a ring of 1.5 s and one packet (36 480 samples). A browser that sends
  faster than real time moves `origin` back, so its input is stale as soon as more than 1.5 s are unread.
- **Where the clock is read.** In a deployment the conversation is paced in the worker ("Worker link"), and
  `arrival` is the arrival there. The time of the way from the gateway to the worker delays every packet alike, so
  it is not counted: a session over a slow way runs late by the way there and back and is not stale. What varies
  on that way counts as what varies in the network of the browser does.

## Web client

`web/site/` is the page of the demo, in plain files with no build step: `index.html` holds every text that a visitor
reads and one section per state, `app.js` moves between the states, and two AudioWorklets carry the audio.
`protocol.js` and `resampler.js` are modules that the page, the worklets and the tests (`tests/web/`) share. The page
keeps nothing (no recording, no storage, no cookie of its own). It talks to one server, admission and the relay,
whose address is the constant `SERVER` of `app.js`. It loads one file that is not of the site, the script of the bot
check, and not before the visitor presses start (see "Bot check" below).

| State | The page |
|---|---|
| `available` | lists the notices, asks for consent, then checks the microphone on the device: a level meter, and the start button once 0.5 s of the last 2 s of mic packets had a sample beyond ±256, the level that the relay takes for speech; after 5 s without that, a hint to come closer or to raise the input level. Nothing has left the device so far, and nothing but the files of the site has been loaded |
| `queued` | has a session that waits for the slot: it shows the position and the estimate of the wait, and asks admission every 2 s |
| `starting` | has a session that holds the slot: the engine starts (with the estimate of its start), then the page connects to the relay and says `hello`. Also while its POST has no answer yet (see "A POST without an answer") |
| `ready` | has a session that is `ready` on a countdown, and a visitor who wants the head: the choice ("The head" below) |
| `conversation` | from `ready` on: it sends every mic packet as it is captured and plays the agent packets. It shows the engine and its revision, the time left (with a warning for the last 20 s), whether the agent speaks, the text of the agent and the strip of its tokens |
| `ended` | a session or a wait is over; a text gives the reason: one of `closed`, or `cancelled`, `suspended`, `connection` and `expired` (a countdown ran out) of the page itself. With the owner's contact unless the reason is `end`, `cancelled`, `deadline` or `silence` |
| `closed` | admission has refused, or the bot check has given no token; a text gives the reason, with the owner's contact |

- **Audio.** One `AudioContext`, at 24 kHz where the browser gives one. At any other rate the worklets resample with
  a windowed sinc that keeps its state across calls and counts samples exactly: one minute in is one minute out. The
  capture worklet cuts the mic packets by the sample count, never by a timer. The playout worklet keeps 60 to 240 ms:
  playback starts 60 ms after a packet finds the queue empty, and when more than 240 ms wait, the oldest audio is
  dropped until the newest packet is 60 ms away again. The microphone is opened with echo cancellation, noise
  suppression and automatic gain on: without the gain a normal voice stayed under the level of speech on the
  owner's microphone (issue #19, 2026-12-07; the plan had it off, as the authors' client has).
- **The end.** The End button, the cancel button of a wait, leaving the page, an `AudioContext` that stops running
  and a microphone that goes away end the session at once: the page stops the microphone and closes the
  `AudioContext`, sends `end` if it is connected to the relay, and sends admission a DELETE if the relay has not said
  `ready`, so that a session which has not begun gives up its place or the slot. It waits for no answer. A connection
  that closes without `closed`, or a message that the protocol does not have, ends the session as `connection`. So
  does a relay that has not closed the session 3 s after the deadline of `ready`: the page keeps that time itself, so
  that the microphone does not stay open when the relay hangs.
- **A hidden tab** ends nothing: the page goes on asking, sending and playing.
- **The text.** No explanation of the system: the owner's blog post gives it. Above the states, one line of usage
  (headphones) and the link to the post, whose address is `BLOG` of `app.js` and whose text is in `index.html`;
  while `BLOG` is empty the page shows no link.
- **Limits in the text.** No text states a limit in fixed words. `app.js` holds `limits`, the five numbers of the
  `limits` of admission with the defaults of the server (`tests/serve/test_admission.py` holds them equal), takes
  those of the answer to its POST, and writes them where `data-fill` names one: the cap of a session in the
  notice, as minutes if it is a whole number of them and else as seconds, the silence in the notice and in the
  text of `silence`, the sessions of a visitor a day in the text of `quota`, and in the owner's line of the head the
  estimate of its build rounded to 10 s and the most to wait for it in minutes. The notice is read before any request
  and so always says the numbers of `app.js`: a deployment for visitors that sets `SAPLEX_SESSION_S`,
  `SAPLEX_SILENCE_S` or `SAPLEX_VISITOR_SESSIONS` changes `limits` of `app.js` with it, and
  `scripts/smoke_deploy.py refused` fails while the limits of the answer are not those of `app.js`.
- **The day's turn.** The texts of `budget` and `quota` say when the visitor may come again: the next 00:00 UTC,
  at which the day of the ledger turns over, written by the browser in the time and the time zone of the visitor
  (`Intl.DateTimeFormat` of `ja-JP`: month, day, hour, minute, short name of the zone). A month's cap that is
  reached is refused with `budget` too, and the text then names a day too early.
- **The owner's contact.** One line below the states asks a visitor who is turned away to write to the owner, with
  a `mailto:` link: on `closed` for every reason, on `ended` for every reason but `end`, `cancelled`, `deadline`
  and `silence` (a fault: of the engine, the connection, the audio, the protocol, and any reason added later), and
  with the message of the microphone check for a browser in which the page does not work and for a check that
  failed otherwise (a worklet that does not load, an audio device that does not open). Not on `available`
  otherwise, not during a wait or a conversation, and not for a microphone that is refused or missing. No file of
  the site holds the address: `app.js` has it in three parts (`CONTACT`), joins them when the line shows and takes
  the address out of the page when it hides. No phone number is on the page.
- **The head.** Where `HEAD` of `app.js` (next to `SERVER`) is true, the server offers the head ("The head's
  switch") and the page shows a check box for it before the start button, with its label alone; it is on or off at
  first as `HEAD_ON` says, a setting decided at M7-D5 (off until then). It stays above the button of the state
  that shows (start, or cancel and end) until the conversation is over; the page disables it when it connects to
  the relay, and `hello` says what it was then: the mode never changes in a conversation (the owner, 2026-12-10).
  A session that is `ready` without a countdown connects at once, with the head if the box is on. While the server
  builds the head ("While the head is built") and the box is on, the page shows the choice under it: from the queue
  or the start of the engine (`queued` or `starting` with `building`) the owner's line
  (じっくり答えるモードは準備中です（あと約30秒、最大1分）。ここで待つか、今回は通常モードで始めて、続けてもう1回話すときに使ってください。)
  with the buttons wait and start without the head; once `ready`, the paragraph and buttons of the `phase` and the
  seconds `left` (in `wait` the estimate and the most, as her line has them; start with the head only in `press`; in
  `late` start without it alone). Wait sends a `GET ...?wait` at once, and every later GET asks so; start without the head turns the box off.
  The switch and these buttons redraw the choice at once, or connect, and move no POST or GET. The paragraphs of
  `press` and `late` are in a live region (`role="status"`), read out once; the seconds are not.
  The page shows what the server says is left; a wait that admission ends on a countdown ends as `expired`. Those
  texts but hers are the lead's drafts (`docs/reports/M7-D4-switch.md`). A `ready` of the relay with `building` (a
  race) turns the box off and shows the owner's earlier line under it (じっくり答えるモードは準備中のため、この会話では
  使えません). The estimates of the queue and the start show whatever `HEAD` says; while `HEAD` is false, as in the
  repository, the page shows no choice and every `hello` says `head: false`.
- **Bot check.** The bot check of a deployment is Turnstile of Cloudflare, and `bot` of the POST is the token of its
  widget. `SITE_KEY` of `app.js`, next to `SERVER`, is the site key of the widget that the owner makes for the host
  name of the page. When the visitor presses start, the page adds the script
  `https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit` and renders the widget below the state that
  shows (`turnstile.render`). The widget shows while it works out a token, because it may ask the visitor for a
  click. A token is good once and for 300 s, and the gateway spends it before it looks at the request key: the page
  asks for a new token before every POST (`turnstile.reset` from the second one on) and keeps none, and the widget
  neither tries again nor renews a token by itself. A script that does not load or brings no Turnstile, a widget
  that cannot be rendered, or a widget that reports an error, ends the visit as `closed` with the text of `bot`, and
  no request goes to the server. From the start button on, the browser of the visitor talks to Cloudflare; the page
  says so in the text that the visitor consents to.
- **Without a site key.** While `SITE_KEY` is empty, as it is in the repository until the owner has made the widget,
  the page has no widget, loads nothing from Cloudflare and sends an empty `bot`. This is for the tests and for a
  server whose bot check is a stand-in; the gateway of a deployment refuses the empty token.
- **A POST without an answer.** While the gateway has no container, the proxy of the provider answers 503 without
  the CORS headers, so the `fetch` of the page fails as it does without a network, and the page cannot tell the two
  apart. It shows `starting` and sends the POST again 2 s later, with the same request key and a new token, until
  60 s have passed since the first POST without an answer: the deployment gives a container of the gateway 60 s to
  start. Then the visit ends as `connection`. An answer with a status is final: a refusal shows as `closed`, and an
  answer that is not JSON ends the visit as `connection`. A visitor who cancels meanwhile sends nothing more. If
  one of the POSTs did reach admission, the page has no `id` to give up, and that session ends as one whose browser
  has gone: after 30 s in the queue, or at the deadline of its lease.
- **Measurement mode.** With `?measure` in its address the page measures what a visitor waits for (`measure.js`);
  without it none of this happens. The one clock is the sample frame of the `AudioContext`: the playout worklet gets
  the microphone as an input that it does not play, and tells the page one line per call (128 frames): the frame at
  which the call begins, the peak of the microphone, and the peak of what it plays, behind its queue. A line holds no
  audio, the lines stay in the page, and no time of the server or clock of the page is used. A side speaks in a call
  with a sample beyond its level (the visitor ±256, the agent ±1024, of 32768). A **turn** is speech of at least
  1.04 s in which quiet of at most 0.48 s ends nothing: the take-over of spec 06, for both sides. **Response
  latency** runs from the end of a turn of the visitor that ends in quiet to the start of the next turn of the
  agent, if that comes before the visitor's next turn. **Stop latency** runs from the start of a turn of the visitor
  that begins inside a turn of the agent to the end of that turn, if it ends before the visitor's does; the other
  cases are counted as not stopped. An engine that echoes the visitor, as the fake engine does, gives neither;
  there the **path delay** runs from the start (the end) of a turn of the visitor to the start (the end) of the
  agent's. **Calibration:** before the microphone check the page plays five bursts (0.1 s of 1 kHz, 1 s apart) and
  listens on a second stream of the microphone without echo cancellation, noise suppression and automatic gain,
  because echo cancellation takes the sound of the page out of the stream of the session. The loopback delay of a
  burst runs from the call in which it leaves the worklet to the first call in which the microphone, quiet until
  then, is beyond its level, at most 0.5 s later. The median is added to every latency, which moves it from the
  worklets to the mouth and the ear of the visitor: it is the delay of the output and of the input, and the air
  between loudspeaker and microphone stands for the air between visitor and device. When no burst comes back
  (headphones), the sum of `baseLatency` and `outputLatency` of the context and `latency` of the microphone track
  is added. The ended page shows every latency in ms, with the median and the 90th percentile by the nearest rank.
  The targets in the browser are those of E3 and E4 of spec 06, a median of at most 1.0 s for each, measured from
  the owner's device (the owner, 2026-12-08; `docs/reports/M1b-07-latency.md`).
- **No sample gallery yet.** The gallery that Components and the admission sequence give the static site is not on
  the page: no sample exists and no task builds one, so `closed` shows the reason and the owner's contact.

## Relay interface

`saplex.serve.relay` is an ASGI app for WebSocket connections and needs no web framework. `relay_app` is the front
of a session (steps 1 to 3 of "A connection", the cap of the session and the close) and takes the conversation
(steps 4 and 5) as its first argument. Admission and the ledger reach it only through the other arguments: the
tests of the relay pass small fakes, and the real ones are `Admission.redeem`, `Ledger.slot_epoch` and
`Admission.ended` (see "Admission interface").

```python
@dataclass(frozen=True)
class Grant:
    """What a redeemed ticket grants: one session on a lease of the ledger."""

    lease: str  # id of the lease, handed back to `ended`
    epoch: int  # epoch of the slot when the lease claimed it
    seconds: float  # the session ends this long after the ticket was redeemed
    head: bool = False  # the visitor chose the head in `hello`, for the whole conversation


def relay_app(
    converse: Callable[[Grant, float, Callable, Callable], Awaitable[str]],
    *,
    origins: Collection[str],
    redeem: Callable[[str], Grant | None],
    slot_epoch: Callable[[], int],
    ended: Callable[[str, str, float], None],
):
    """Return the ASGI WebSocket app of the relay: the front of every session, around its conversation.

    converse    holds the conversation of a grant: `await converse(grant, began, receive, send)` talks to the
                browser through the ASGI callables of its connection from `ready` on, and returns why it ended
                (a reason of `closed`, or `disconnect`). `began` is when the ticket was redeemed
    origins     the values of the Origin header that may connect
    redeem      takes a ticket out of use and returns its grant, or None if the ticket is unknown, expired or used
    slot_epoch  returns the epoch that the slot of the ledger has now
    ended       is told once after every session: the lease, why the session ended and how many seconds it lasted
    """
```

- The relay calls, in this order: `redeem(ticket)`, `slot_epoch()`, `converse(grant, began, receive, send)`,
  `ended(lease, reason, seconds)`. Only then does it tell the browser.
- `conversation(engine, revision, token_text)` returns the `converse` of an engine of the same process, which the
  caller opens and closes: `engine.start(grant.epoch)` (with `head=grant.head` if the engine offers the head; if it does not and the grant
  has the head, `protocol` and no start),
  `ready`, `engine.step` once per frame, with the pacing
  above. `revision` is the revision of the weights, shown on the page next to `engine.name`, and `token_text`
  gives the text of a token for display. The worker of a deployment runs it, and the gateway passes
  `saplex.serve.gateway.forward` to `relay_app` (see "Worker link"). When a conversation ends, it calls
  `engine.end()` if the engine has one and writes three lines of numbers to the log, for every session, open or
  closed, and nothing else: no audio, no text, no token. The lines are the times of the engine's steps; `turns`,
  the turns of the user (stretches of speech of 0.5 s or more above -42 dBFS), which of them the agent answered
  before the next one (1 or 0, in their order), the audible delay of the answers, the counts of SS and SE and the
  level of the room tone, and with the head how often the mouth delegated and how many scripts it was fed and
  confirmed (`PaperJaEngine.end`); and how the mic packets came, with whether the head ran (`the head on` or `off`).
- `ended` is called exactly once for every grant whose epoch is the epoch of the slot, whatever ends the session.
  `reason` is a reason of `closed`, or `disconnect` (the browser went away) or `error` (the relay itself failed;
  the exception goes on to the server), and `seconds` counts from the redemption. A grant with another epoch
  starts nothing and `ended` does not hear of it: the ledger has given the slot to a later lease.
- `Grant.seconds` is a duration, and every time of the relay is on the monotonic clock of the event loop: the
  relay never reads the wall clock, and a test runs it on a fake clock. Admission sets `seconds` to the cap of
  60 s, or to what is left of the lease if that is less. The relay ends `converse` when they are over, whatever
  it is doing then.
- `redeem`, `slot_epoch` and `ended` are plain functions, and each call runs in a thread of the event loop
  (`asyncio.to_thread`): the loop goes on while the store of the ledger answers. `engine.step` of `conversation`
  runs on the loop: while it runs, nothing else in that process does, and a conversation cannot end before a step
  returns. The conversation reads input and checks `stale` and `silence` between its sends: while a send does not
  return (a browser that has stopped reading), only the deadline ends the session. "Deployment" says where the
  app is mounted and how the servers limit a message to 1024 bytes.

## Worker link (gateway <-> GPU worker)

The model runs in the worker and the front of the relay in the gateway, on a CPU
(`docs/decisions/0012-demo-on-modal-servers.md`). The conversation runs in the worker, beside the engine
(`docs/decisions/0061-relay-beside-the-engine.md`): a frame of 80 ms then pays no way through a network before the
engine reads it. `saplex.serve.worker.worker_app(engine, revision, token_text, build)` is the ASGI app that the worker
serves around its open engine, and `saplex.serve.gateway.forward(url, headers, ping)` is the `converse` of the
gateway.
One WebSocket connection is one conversation.

| Direction | Message | Meaning |
|---|---|---|
| gateway to worker | text `{"epoch": n, "seconds": s, "head": h}`, once, first | what the ticket grants: the seed of `engine.start`, the seconds of the session that are left, and the visitor's choice of the head (missing: off) |
| gateway to worker | every message of the browser, as it came | wire protocol v2: mic packets and `end` |
| worker to gateway | every message for the browser | wire protocol v2: `ready`, agent packets, `token`, and `closed` last |

- **Two pumps.** The gateway opens the connection when a ticket is redeemed, says what it grants, and then passes
  messages on in both directions, each as it comes: no direction waits for the other, and nothing is awaited per
  frame. The worker holds the conversation as `conversation` does, with every limit of "A connection" and
  "Pacing". Its `ready` says the seconds that were left when the grant arrived, so `deadline` is late by the time
  of the way to the worker and back.
- **Reason.** The session ends with the reason of the `closed` of the worker, which the gateway tells the browser
  once, after it has closed the connection to the worker and told `ended`. `engine` if the worker is not reached
  within 5 s or its connection ends without `closed`; `disconnect` when the browser leaves, also when it leaves
  after `end` and before the `closed` of the worker has come; `deadline` is the gateway's. In each case the
  gateway closes the connection to the worker at once: an open connection would keep the worker from scaling to
  zero. A close that has not ended after 1 s (the way to the worker takes no more, as behind a browser that has
  stopped reading) is cut off, and `ended` is told then.
- **One at a time.** The worker holds one conversation: a second connection waits until the first has ended. It
  ends a connection that is 70 s old with `deadline`, whatever the gateway does, and waits 2 s at most for the
  gateway to take that `closed`, so nothing holds the GPU longer than a session. A first message that grants nothing fails the connection.
- **Ready.** The worker answers any HTTP request with 200. Its server listens only when the engine is open, so the
  proxy of the provider answers for it until then, and `warm` reads 200 as ready. The body is `{"building": true}`
  while `build` (the rest of the head, "The head's switch") runs, and empty otherwise; the gateway keeps what the
  last answer said for `building` of admission. With a head pack (`SAPLEX_HEAD`) it holds `building` from its own
  start and whenever the worker does not answer (a status of the proxy or an error): a worker that does not answer
  has not built its head, since a cold start without the memory snapshot ends with the head still to build (one
  from the snapshot answers with its head built).
- **Kept awake.** The provider stops a server by its HTTP requests: an open WebSocket keeps none (seen on
  2026-12-07). While the gateway holds a conversation it sends the worker the request of `warm`, from a thread, at
  once and then every 30 s. A request that fails is a line of the log with the status or the class of the error,
  and ends nothing. The last one is sent before the conversation ends, so the worker still stops at most 180 s
  after a session: the requests add no GPU second that a lease does not reserve.
- **Log.** Neither end logs or keeps a frame. Each writes when a conversation ends, numbers and the reason only.
  The worker, in a line of its own: the steps, what the engine took for one at the median, at p90, p95 and p99
  (nearest rank), the longest step and its frame, and the time beyond a frame time summed over the steps that
  took longer. In its second line: the seconds, whether the head ran, the mic packets, the largest gap between two of them and when, how much
  later than the earliest a packet came at most (on the clock of `stale`, which ends a session once that and the
  up to 0.06 s of packets short of a frame reach 1.5 s: about 1440 ms is the limit), the frames stepped and the late
  frames of silence left out. The
  gateway: the seconds, the messages of the browser and of the worker with the largest gap between two of each and when,
  and the requests sent and answered. Besides that the gateway logs the class of an error of the connection.

## Ledger

`saplex.serve.ledger.Ledger` keeps the slot, the queue and the money in a store with transactions: a DB-API
connection that the caller opens and passes in. `create(db)` runs this schema once in an empty store.

```sql
CREATE TABLE lease (
  id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, epoch INTEGER NOT NULL,
  state TEXT NOT NULL,              -- queued | reserved | active | settled
  visitor_hash TEXT NOT NULL, reserved_cents INTEGER NOT NULL, billed_cents INTEGER,
  created_at TEXT NOT NULL, deadline_at TEXT NOT NULL, settled_at TEXT);
CREATE TABLE slot (id INTEGER PRIMARY KEY CHECK (id = 1), lease_id TEXT, epoch INTEGER NOT NULL);
CREATE TABLE period (key TEXT PRIMARY KEY, reserved_cents INTEGER NOT NULL, billed_cents INTEGER NOT NULL);
INSERT INTO slot VALUES (1, NULL, 0);
```

```mermaid
stateDiagram-v2
    [*] --> queued: reserve
    queued --> reserved: reserve or poll, when the slot is free and the lease is first: slot epoch + 1
    reserved --> active: activate (a ticket is redeemed)
    active --> settled: settle (billed as the caller says)
    queued --> settled: cancel, a poll while admission is closed, or 30 s without a poll (billed 0)
    reserved --> settled: cancel or deadline (billed its reservation), or cancel at the end of a countdown (billed the time held, epoch -1: a wait)
    active --> settled: deadline (billed its reservation)
```

| Method | One transaction that |
|---|---|
| `reserve(request_key, visitor_hash, cents, now) -> Lease \| Refusal` | returns the lease of a request key that it has seen; else checks the books, the caps, the quota and the queue, inserts the lease, adds `cents` to the reservations of the day and the month, and gives the lease the slot if it is free and nobody waits |
| `poll(lease_id, now, is_open) -> Lease \| None` | while admission is open: keeps a queued lease for 30 s more and gives it the slot when its turn has come; while it is closed: settles a queued lease and gives the slot to nobody; returns the lease |
| `activate(lease_id, epoch, now) -> Lease \| None` | moves the lease from `reserved` to `active`, once |
| `cancel(lease_id, now, held_cents=None) -> Lease \| None` | settles a lease that is `queued` or `reserved`, and returns the lease; with `held_cents` a `reserved` one is billed those and its epoch is set to -1: a wait, not a session |
| `settle(lease_id, billed_cents, now)` | replaces the reservation of the lease by `billed_cents` and frees the slot; the first settlement of a lease stands |
| `reap(now)` | settles every lease past `deadline_at` |
| `slot_epoch() -> int` | reads the epoch of the slot |

- **Integer cents.** `reserve` and `settle` raise `ValueError` for an amount that is not an `int` or is negative: no
  float enters the books, not even a whole one.
- **Time.** The ledger reads no clock: `now` is an aware datetime that the caller passes in. The store keeps times as
  UTC text of one width (`2026-12-03T04:05:06.000000+00:00`). Days and months are those of UTC, and the keys of
  `period` are `2026-12-03` and `2026-12`. A lease belongs to the day and the month of its `created_at`: its
  reservation is added there and its bill replaces the reservation there, also when it is settled after midnight or
  after the end of the month.
- **One at a time.** Every transaction begins by writing to the row of the slot, so a second one waits there until
  the first has committed: two concurrent `reserve` give one slot. Every transaction then reaps before it does
  anything else, so no decision is made on a slot or a reservation that is past its deadline. A sweep that calls
  `reap` every minute keeps the totals current when nobody asks.
- **Deadline.** A queued lease has 30 s from its last poll. A lease that takes the slot has `Limits.lease_seconds`
  from that moment, and nothing extends them. A lost notice of the relay or an abnormal exit therefore keeps neither
  the slot nor the reservation: the reaper bills the lease its reservation, the worst case.
- **Queue.** Leases wait in the order of `created_at`, at most `Limits.queue` of them. A lease that finds the slot
  free and nobody waiting takes the slot at once and is not counted. The slot is never handed to a lease that does
  not ask: a visitor who has left the queue cannot hold it.
- **Caps.** A reservation is refused with `budget` when the reserved and billed cents of the day or of the month,
  plus the new reservation, are above the cap; a total that reaches the cap exactly is allowed. Leases that wait in
  the queue have reserved too.
- **Quota.** A visitor hash gets `Limits.visitor_sessions` leases a day. A lease that left the queue without ever
  holding the slot does not count. A wait (a lease that gave the slot up unused at the end of a wait for the head,
  epoch -1) is no session either, but a visitor hash gets `Limits.visitor_waits` of them a day (the owner,
  2026-12-10); its held time is billed to the day as any. With the sessions or the waits of its day used up, a
  visitor hash is refused with `quota` until the next day (UTC), sessions left or not; a wait that has begun is
  never cut by it. A lease that is not settled counts as a session and as a wait, since it may end as either: a
  second tab gets no wait past the cap. A lease that held the slot and was cancelled while the engine started, or reaped at its
  deadline, is a session, as before.
- **Books.** The books agree when every row of `period` is the sum over the leases of its day or month (the
  reservations of those not settled, the bills of those settled), every lease has the rows of its day and its
  month, and no lease is billed more than it reserved. `reserve` checks every period of the store, not only the day
  and the month of `now`, and refuses with `mismatch` until the owner has corrected the store: a mismatch does not
  go away at midnight or at the end of the month. Leases that exist are polled, settled and reaped as before.

```python
@dataclass(frozen=True)
class Limits:
    day_cents: int  # cap of a day (UTC): the price of 60 GPU-minutes of the engine
    lease_seconds: float  # a lease holds the slot at most this long: cold start, ticket and session
    month_cents: int = 10_000  # cap of a month (UTC): $100
    visitor_sessions: int = 2  # sessions of one visitor hash a day
    visitor_waits: int = 3  # waits for the head that end without a conversation, of one visitor hash a day
    queue: int = 5  # leases that may wait for the slot
```

Reserved amount = `cost(lease_seconds)` = price per second x (cold start + ticket + conversation + idle + teardown),
the worst case (the paper engine in `us-west`: 300 + 100 + 60 + 180 + 20 = 660 s, 206 cents). Tests use SQLite. A deployment uses PostgreSQL: `saplex.serve.store.connect(dsn)` returns a connection
of psycopg (the extra `serve`) that takes the `?` marks of the ledger and that is opened again for the next
transaction when the server or the network has ended it. Which provider holds the database is proposed in
`docs/decisions/0003-ledger-store.md` and decided by the owner.

## Deployment

`saplex.serve.gateway.build(environ, db, worker, usd_per_second, cold_s)` returns the ASGI app of the gateway:
admission, the front of the relay and the way to the worker, wired as "Admission interface", "Relay interface" and
"Worker link" say. It imports nothing of the provider. What only the provider knows is passed in: the store, the
address of the worker, the price of the host of the worker, and the seconds that the worker may take to start.

A setting is read from the environment of the command that deploys and travels into the containers. A deployment
that sets nothing runs the fake engine and admits nobody.

| Setting | Unset | Meaning |
|---|---|---|
| `SAPLEX_APP` | `saplex-demo` | the name of the app: a test deploys under one of its own, and its gateway asks for the worker of that app; `scripts/smoke_deploy.py` counts the containers of the app it names |
| `SAPLEX_ENGINE` | `fake` | the engine of the worker: `fake`, or `llm_jp_moshi` for the baseline |
| `SAPLEX_GATEWAY_REGION` | `us-west` | the region of the container of the gateway (Oregon; `docs/decisions/0120-release-limits-and-region.md`). Empty pins none |
| `SAPLEX_WORKER_REGION` | that of the gateway | the region of the container of the worker: beside the gateway unless set; `us` lets it be anywhere in the US. Empty pins none. A pinned region of which neither it nor that of the gateway lies within the other deploys nothing |
| `SAPLEX_SNAPSHOT` | `0` | `1`: the worker of the paper engine starts from a GPU memory snapshot ("The memory snapshot of the paper engine's worker"); any other value starts it whole every time. Off until a deployed worker has tried it (M7-C5, which then makes it the default). No other engine has one |
| `SAPLEX_OPEN` | `0` | the kill switch: admission is open only while this is `1` |
| `SAPLEX_HOURS` | empty | the opening hours in Japan time, as `19:00-23:00` (from the first minute until just before the second, over midnight if the first is the later one); empty is the whole day |
| `SAPLEX_ORIGINS` | empty | the origins of the page that may call the gateway, separated by commas; empty lets nobody in |
| `SAPLEX_CLIENT_HEADER` | `x-forwarded-for` | the header in which the proxy of the provider names the address of the visitor |
| `SAPLEX_DAY_CENTS` | empty | for a test of the caps: the cap of a day in cents; empty is the price of 60 GPU-minutes of the worker's host |
| `SAPLEX_MONTH_CENTS` | empty | for a test of the caps: the cap of a month in cents; empty is 10000 |
| `SAPLEX_VISITOR_SESSIONS` | empty | for a load test: the sessions of one visitor a day; empty is 2 |
| `SAPLEX_RECORD` | `0` | `1`: the worker of the paper engine keeps its conversations ("Debug recording"); refused together with `SAPLEX_OPEN=1` |
| `SAPLEX_HEAD` | empty | the head pack: the file of the thinker with the head LoRA on the volume of the runs. The worker of the paper engine then has the head and offers the visitor the choice ("The head's switch"); empty offers none |
| `SAPLEX_SESSION_S` | empty | for a measurement that needs longer sessions (`scripts/check_live.py`, `scripts/measure_live.py`): the cap of a session in seconds; empty is 60. Read by each process when it imports `saplex.serve.admission` |
| `SAPLEX_SILENCE_S` | empty | for the same: the seconds without user speech that end a session; empty is 20. Read with `saplex.serve.relay` |

A secret is read by its name from the secret store of the provider (the Modal Secret `saplex-demo`), and its value
is never logged or printed. The gateway does not start with a secret that is empty, with a proxy token that has
white space in it, or with a connection string that the driver cannot open: the error names the secret or the
class of the driver's error, never a value.

**Debug recording.** For the owner's own sessions only. With `SAPLEX_RECORD=1` the worker of the paper engine keeps
every conversation in a folder `<UTC time>-<seed>` of the private volume `saplex-debug` of its workspace (mounted
at `/recordings`): what the authors' session records, of which `stereo.wav` has the user's channel as the encoder
heard it, room tone included, on the left and the agent on the right, and `frames.json`, one row per frame (the
kind, the sampled token, whether the agent was silent, and the logits of SS, SE, PAD and the best pause token).
A public visitor is never recorded: `SAPLEX_RECORD=1` together with `SAPLEX_OPEN=1` raises where the deployment
is made (`modal deploy` fails) and where a worker starts. A closed deployment admits nobody through the gateway,
so a recorded session comes through the proxy token of the worker (`scripts/smoke_deploy.py`) or a gateway on
the owner's machine. A function of every deployment deletes a folder 14 days after its conversation began, once
a day. `python scripts/fetch_recording.py` lists the folders and fetches one; its files stay out of the repository.

| Secret | Use |
|---|---|
| `SAPLEX_TICKET_KEY` | key of the HMAC of the tickets |
| `SAPLEX_VISITOR_SALT` | key of the HMAC that turns the address of a visitor into the visitor hash |
| `SAPLEX_LEDGER_DSN` | connection string of the store of the ledger |
| `SAPLEX_WORKER_KEY` | the proxy token that opens the worker: its ID |
| `SAPLEX_WORKER_SECRET` | the secret of that token |
| `SAPLEX_TURNSTILE_SECRET` | secret key of the bot check |

- **Routing.** An HTTP request goes to admission, whatever its path; a WebSocket at `/ws` goes to the relay, and a
  WebSocket anywhere else is refused with 403.
- **Address of the visitor.** The last entry of the header `SAPLEX_CLIENT_HEADER`: the one that the proxy added. An
  earlier entry is what the visitor sent. An HTTP request without the header is not a visitor's (the probe of the
  provider sends one every 10 s): it is answered with 200 and an empty body, and reaches neither admission nor
  the ledger.
- **Cost.** `cost(seconds)` is the price of the host of the worker for those seconds, the 180 s of idle time and
  20 s for the end of the container, rounded up to a cent. The price is `saplex.locks.usd_per_second` of
  `locks/prices.json` times what the region of the worker costs ("Cost model"). A lease lasts the start of the
  worker, 100 s and 60 s, and the cap of a day is an hour of the host. The baseline on its host (1.31 USD an hour
  at the list price, 2.29 in the region `us-west`, 180 s for the start): a lease of 340 s reserves 35 cents, and a
  day has 229.
- **`warm`.** A GET to the worker with the proxy token, 2 s at most. 200 is ready. While the worker has no
  container the proxy answers 503, and that request has asked for one.
- **Bot check.** Turnstile: the token goes to its `siteverify` with the secret key, and nothing of the visitor
  with it. Anything but its yes within 3 s is a no.
- **Sweep.** While the server of the gateway runs, it calls `Ledger.reap` once a minute and `Admission.expire`
  every second (the ASGI lifespan).
- **Threads.** The event loop of the gateway passes the messages of a conversation on, and nothing may hold it
  up. So the gateway reads the body of an HTTP request on the loop and lets admission answer it in a thread, the
  sweep runs in one, and so does every call of the relay to the ledger: the bot check, `warm` and the transactions
  of the ledger wait there. The ledger is one connection and takes one call at a time
  (`docs/decisions/0012-demo-on-modal-servers.md`).

`saplex.serve.cloud_app` is the Modal app `saplex-demo`, and the only module that imports the client of the
provider. `modal deploy -m saplex.serve.cloud_app` deploys it into the workspace and the environment of the Modal
profile of the command. It is two Modal Servers. Each is a container that serves its ASGI app with uvicorn on port
8000, from the thread that built the app, so an engine is stepped by the thread that opened it.

| Server | Reached by | Host | Containers | Serves |
|---|---|---|---|---|
| `Worker` | a request with the proxy token; the proxy answers any other with 401 and starts nothing for it | of its engine. `fake`: 1 core, 1 GiB. `llm_jp_moshi`: an A10, 4 cores, 16 GiB, the model volume read-only | at most 1, in `SAPLEX_WORKER_REGION`; it ends 180 s after its last HTTP request | `worker_app` around the engine, with the revision of its weights |
| `Gateway` | anyone | 1 core, 1 GiB | at most 1, in `SAPLEX_GATEWAY_REGION`; it ends 220 s after its last HTTP request, with 90 s for what is in flight then | `gateway.build` |

- **Stopping.** The provider counts HTTP requests, not open WebSockets. The last request of a visitor to the
  gateway comes before the ticket (100 s) and the session (60 s), so the gateway stays 220 s
  (`scaledown_window`), and has the time of a session and 30 s for what is in flight when it is stopped all the
  same (`exit_grace_period`). The worker has no such period: whether an idle container waits it out is not known,
  and no lease reserves those GPU seconds. Its 180 s are kept open by the requests of "Worker link".
- **Regions.** A region is a name of the provider's table (`cloud_app.REGIONS`, with the factor that it puts on
  every price: 1.15 for a broad region as `us`, 1.75 for a narrow one as `us-west`); a deployment with any other
  name stops before it deploys, and so does one that pins the worker and the gateway to two regions of which
  neither lies within the other (`us-east` and `us-west`, `us` and `eu`). The worker is beside the gateway by
  default: every packet of a conversation takes the way between them (plan v2, C5). The provider routes the
  requests of a server through a region that is named apart (`routing_region`, `us-east` unless told): both servers
  are routed through the narrow region that is pinned, `us-west` by default. Each container prints the region and the cloud in which it runs when it starts.

- **Start of the worker.** It verifies the files of its model against `locks/models.json`
  (`saplex.cloud.volume.drift`), opens the engine, and listens only then: a 200 says that the engine is ready. It
  prints the seconds of both steps. A lease gives the worker of the baseline 180 s to start (`cold_s`), and that of
  the fake engine 60 s. A container that does not listen after the seconds of a lease (340 s for the baseline) is
  ended by the provider. The container that a lease asks for when it takes the slot is then billed at most the
  lease, the idle time and the end, which is what the lease reserves. A second container that a later poll of the
  same lease asks for, after the first one failed, is not covered.
- **Worker of the paper engine** (`SAPLEX_ENGINE=paper_ja`). The host is that of its evaluation: an H200, 8 cores,
  128 GiB; a lease gives it 300 s to start. Its image is the one of `scripts/run_paper.py`, layer for layer (the
  authors' checkout at the commit of the code lock and their environment), with `configs/serve`. The container
  starts one process of the authors' Python, `python -m saplex.serve.paper_worker <profile> <port> [<ready>]`, with the
  environment of the authors' processes (`saplex.cloud.upstream.environment`), and is ready when that process
  listens; it has ended if the process ends first, and it ends with the process if that ends later. The process builds the engine of the profile on the pinned
  models (`saplex.serve.engines.paper_ja.served`), opens it, and serves the app of the worker with the server of
  the authors' environment (uvicorn 0.49.0, websockets 16.0). The authors' loader checks every file of the profile
  against its MD5, unless the worker has loaded the compiler's cache of its key: the job that built it hashed the
  same files then (decision 0137). The pinned models are not hashed at a start (the files of Qwen3-Omni are about
  70 GB). The thinker of Qwen3-Omni is read straight to the device (`saplex.serve.engines.weights`): 16 threads
  read its tensors in blocks of 64 MiB, each into a page-locked buffer and from there to the device, and
  transformers builds the thinker from them there, with no copy of it in host memory; built, it gives back to
  the device what its experts left in the cache of torch's allocator. The files of the profile are read from the volume of the runs, mounted read-only like the models. The revision that
  a client is told is the run of `pack` that the profile names, as `<task>/<run id>`. While the engine opens, the
  process says every phase of its cold start in a line of the log as it ends (`paper_worker.phases`, the phases
  are `paper_worker.POINTS`): `cold start: <phase> at <seconds since the process began> s`, then how many of these
  seconds `torch.compile` has compiled and how many it has captured CUDA graphs so far. The last line is `the
  engine is open`, or with a head `the head is built`, behind it ("The head's switch"). `scripts/measure_start.py` starts the worker on its host and stores these lines by start
  (`docs/reports/M7-C7-cold-start.md`).
- **The memory snapshot of the paper engine's worker** (`SAPLEX_SNAPSHOT=1`, off by default; decision 0138). The
  provider keeps a GPU memory snapshot of the container (`enable_memory_snapshot` with `enable_gpu_snapshot`, an alpha
  option) and starts a container from it with the engine open and its head built: 42 to 49 s from a call to that
  engine in the test app of the decision, not yet measured on the worker. Before the snapshot (`Worker.start`,
  `@modal.enter(snap=True)`) the container starts the process with `<ready>`, a pipe on which the process writes a
  line once the engine is open and the head built, with torch.compile in the process itself
  (`TORCHINDUCTOR_COMPILE_THREADS=1`). After it (`Worker.listen`), in that container and in every one restored from
  it, the container writes a line on the process's input, and the process starts its server and listens. A piece of
  the head that fails ends the build, logged, as behind the server ("While the head is built"): the process still
  writes its line, and every container restored from that snapshot serves with the head off until it is taken again.
  The first starts after each deploy, and after the provider recaptures the snapshots (for changes of its runtime),
  take them (2 to 3 per GPU type): each pays the whole start, the head built before ready, and about 77 s of snapshot.
  The snapshot holds no conversation, lease, ledger connection or secret: the worker has neither secret nor store, a
  conversation takes its seeds from its lease's epoch and its clocks when it starts, and the server and its event loop
  start after the restore. Without the snapshot one method, `Worker.start`, starts the container: the process gets no
  `<ready>`, and the container is ready when it listens.
- **Before a deploy of the paper engine's worker** (the release checklist, M7-C5, which turns the snapshot on with
  `SAPLEX_SNAPSHOT=1` in its temporary app and then makes it the default):
  - `scripts/precompile.py` has published the compiler's cache of the current key: any change to the engine's
    files, even a comment, changes the key, and a worker without its cache compiles everything: with the snapshot
    about 6 minutes to its line (377.9 s in the test app: one compiler thread, the head built first), past the 300 s
    that a lease gives it, and about 455 s with the snapshot taken, against the 460 s after which the provider ends a
    container that does not listen; without the snapshot not measured since steps 2 and 3.
  - The first starts after each deploy and after the provider's recaptures are whole and take the snapshots (2 to
    3): about 2 minutes with the cache (inferred: the test app had none), 6 without, plus about 77 s of snapshot
    each, past the page's `RESTORE_S`; a restore then takes 42 to 49 s (the test app).
  - One start and one restore are tried on the deployed worker, which has not yet run on the provider (a server,
    whose snapshot differs from the test app's class: `<ready>`, the line on its input, the server and the proxy
    after a restore, the process's log); without `SAPLEX_SNAPSHOT=1` the snapshot is off.
  - On a restored worker, the first conversation with the head on is compared with the same after a start with
    the snapshot off: its step p99 and its delegation. The worker's snapshot holds an engine that has held no
    conversation with the head on, where the test app's had held its check.
- **The compiler's cache of the paper engine** (`saplex.serve.engines.compiled`). What `torch.compile` makes of
  the engine's steps is built offline: `scripts/precompile.py` starts the engine twice in one container of the
  worker's image and host, saves what the first start compiled as torch's portable cache artifacts
  (`torch.compiler.save_cache_artifacts`), loads them in the second, and copies the file to the volume of the runs
  as `compiled/<key>.bin` only if the second start left the tokens, the scripts and the codes of the first in the
  conversations of its check. The key is a hash of the Python and every package of the environment, torch's CUDA,
  the GPU, the sources of the authors' package and of `saplex/serve/engines`, and the profile with the MD5 of its
  files: a worker loads the file of its own key and no other, before it opens the engine, into the compiler's
  folder of its process, and never writes to the volume. Without that file, or with one that torch cannot read,
  it compiles as before; the first line of its cold start says which. Torch looks every graph up by its own key
  too, so a graph that the file has not is compiled. The job is run again after a change of the image, of the
  compiled code or of the pack, before a deployment.
  `scripts/measure_live.py` runs this worker in one container with a client on the loopback interface, without a
  deployment (`docs/reports/M6-01-live.md`).
- **Start of the gateway.** It asks the provider for the address of `Worker` by name, reads the price of the host
  of the worker from the `locks/prices.json` of its image, times the factor of the region of the worker, and
  connects to the store.
- **Servers.** Both refuse a WebSocket message of more than 1024 bytes: the gateway of a client, and the worker
  of the gateway, which passes on what a client sent. They write no access log: the path of a poll is the lease
  ID of a visitor. The log of a container has the warnings of the package and the lines of "Worker link", and no
  line that names a lease.
- **Images.** Debian with Python 3.12, the package, the directory `locks`, and pinned versions of what
  `pyproject.toml` declares: the extra `serve`, and for the worker of the baseline `moshi` and `torch`.
- **Checks.** From outside: `scripts/smoke_deploy.py worker <address>` and `scripts/smoke_deploy.py visit <address>`
  (`docs/reports/M1b-05-deploy.md`). Without a deployment: `modal run scripts/check_stack.py` serves the worker
  and the gateway on the loopback interface of one container, on the real store, and is four visitors there (two
  of them with a microphone that sends in bursts, inside and beyond the 1 s of "Pacing"); its app has one plain
  function and nothing that is reached from outside.

### Release of the weights

The released files (`saplex.release.files`: every file below `/runs` that `profile_ja_live.yaml` pins with an MD5, and
the head pack `M7-D3/20261214T062358Z/pack.pt`) are in the model repository `s4piru/saplex-ja` on Hugging Face at their
paths below `/runs`, with `MODEL_CARD.md` as its README (decision 0174). `scripts/release.py::push` checks their MD5s on
the volume of the runs, uploads them in one commit to a private repository and checks the size and hash that the hub
states, and the files it holds beyond them; `push --public` downloads the repository whole again, checks every MD5 and
only then makes it public; a public repository is checked and never written (`saplex.release.push`). A user takes the
three base models with `scripts/fetch_models.py::fetch --release --full` (`saplex.release.BASES`; the lock and its
report stay as they are); `pull` downloads into the user's `saplex-runs` the files it lacks, each checked before it
takes its name, and never overwrites one with another MD5. `talk --wav <file> [--head]` lets the engine as it is served
(`profile_ja_live.yaml`; with `--head`, the head pack, its MD5 checked first, as the worker sets it) answer one mono
PCM16 file at 24 kHz at real-time pace on one H200; the question reaches the job as its input and no volume.

## Limits (defaults, all configurable)

| Layer | Mechanism | Default |
|---|---|---|
| 1 | Provider workspace budget, separate workspaces for demo and training | $120 a month for the demo |
| 2 | Ledger with reserve-then-settle | $100 a month, 60 GPU-minutes a day (given to the ledger in cents at the price of the region of the worker, in `us-west`: 1119 for the paper engine, 229 for the baseline) |
| 3 | One GPU container; one conversation enforced by the slot and the engine | 1 |
| 4 | Session | 60 s cap, a hard stop (`SAPLEX_SESSION_S`), 20 s without speech (`SAPLEX_SILENCE_S`), GPU stops after 180 s idle. While the head is built (estimate 34.5 s), a visitor who wants it holds the slot without a conversation 20 s to choose, at most 60 s for the head, 15 s to press start, each released 3 s after it ends |
| 5 | Visitor | 2 sessions per visitor hash per day, and 3 waits for the head that end without a conversation, bot check, Origin check, single-use ticket |
| 6 | Switches | opening hours, kill switch; auto-close on accounting mismatch, repeated silent replies, playback faults |

Failure paths tested without a GPU: cancel before start, duplicate request, month rollover, abnormal GPU
exit, lost termination notice, failed connection (still billed), ticket reuse, request without a ticket
(`tests/serve/test_ledger.py`, `test_admission.py` and `test_relay.py`).

**Operating mode: on demand**, for the baseline demo of M1b and for the paper engine of M6
(`docs/decisions/0021-operating-mode.md`). The GPU starts for the lease that holds the slot and stops 180 s after
the last session. The first visitor after a stop waits for the cold start (from the memory snapshot if it is on, with the head:
42 to 49 s on the H200 in the test app of decision 0138, not yet measured on the worker; without it 1.2 to 1.7
minutes with the compiler's cache, the head built half a minute later;
about 2 minutes are assumed for the baseline), and visitors who follow within the idle time find the engine warm. Opening
hours are a switch of admission (`is_open`): they say when a session may be reserved and keep no container
running. Every GPU second then belongs to a lease, so the caps of the ledger bound the spend. Keeping a container
warm for announced hours is not built: its time would be in no lease, and two such hours of an H200 are $12.78,
twice the daily cap.

## Cost model

`isolated visit = P x (t_cold + 1 + 3) / 60` (the cold start, a session of 60 s and the 3 minutes of idle time),
`back-to-back visit = P x 1 / 60`, P = GPU + CPU + memory per hour.

| Configuration | P ($/h) | t_cold | Isolated | Visits per $100 (isolated / back-to-back) |
|---|---|---|---|---|
| Baseline LLM-jp-Moshi-v1 on A10 (4 cores, 16 GiB) | 1.31 | ~2 min | $0.13 | ~760 / ~4,600 |
| Baseline on L4 (4 cores, 16 GiB): no margin against the frame | 1.06 | ~2 min | $0.11 | ~940 / ~5,700 |
| Paper engine on H200 (8 cores, 128 GiB) | 6.39 | 3.5 min | $0.80 | ~125 / ~940 |

The table is at list prices. A pinned region multiplies every price of its container (the provider's page
"Region selection", read on 2026-12-07), and the ledger reserves and caps at the price of the region of the
worker, so a day stays 60 GPU-minutes (`docs/decisions/0062-regions-and-servers-that-stay.md`,
`docs/decisions/0120-release-limits-and-region.md`):

| Baseline worker (A10) in | Factor | P ($/h) | A lease of 340 s reserves | A day at most | Isolated visit |
|---|---|---|---|---|---|
| no region (`SAPLEX_WORKER_REGION=`) | 1.0 | 1.31 | 20 cents | 131 cents | $0.13 |
| `us` | 1.15 | 1.50 | 23 cents | 151 cents | $0.15 |
| `us-west`, beside the gateway, the default | 1.75 | 2.29 | 35 cents | 229 cents | $0.23 |

The paper engine on its H200 in `us-west` costs 11.19 USD an hour: a lease of 460 s reserves 206 cents and a day
has 1119 (`docs/reports/M7-C5-release.md` has the sessions that a day allows).

`scripts/reconcile_billing.py` sets the leases of the store beside the provider's report, per UTC day. The ledger
matches the bill when every lease is settled and the leases were billed at least what the provider billed for the
worker on the days of the leases: the bill of the GPU times what the whole worker costs for each USD of its GPU
(`--engine`: 1.32 for the baseline on the A10, 1.28 for the paper engine on the H200), because the report does not tell the worker's cores and memory from the
gateway's (`docs/decisions/0065-the-bill-of-the-worker.md`). The ledger may bill more, up to what the leases reserved ("Billing"). The
provider bills by the hour and a worker that is started with the proxy token has no lease, so `--since` names the
UTC hour from which on the app did nothing but sessions.

The gateway (1 core, 1 GiB) is outside the ledger. It costs $0.0553 an hour at the list price and $0.0968 in
`us-west` (its default; $0.0636 in `us`). Staying 180 s and not 60 s after its last request adds 120 s to each
visit that no other follows: 0.18 cents at the list price, 0.32 in `us-west`. A gateway that is asked at least
every 3 minutes never stops: at most $1.33 a day at the list price, $2.32 in `us-west` (about $70 a month: inside
the $120 of layer 1, above the $42.50 that the workspace of the demo offered on 2026-12-07;
`SAPLEX_GATEWAY_REGION=us` makes it $1.53 a day, empty $1.33, about $41 a month). The requests that keep the worker awake during
a conversation change nothing: the worker stops at most 180 s after a session, as a lease reserves.

The baseline was measured in M1b-02 (`docs/reports/M1b-02-baseline.md`). One step of the engine takes 48.1 ms on an
A10 and 77.5 ms on an L4 (means over 303 frames; the slowest step took 49.0 and 80.2 ms), and a frame lasts 80 ms:
the L4 leaves the relay 2.5 ms per frame. The baseline demo runs on the A10
(`docs/decisions/0014-baseline-demo-gpu.md`), and M1b-05 builds its worker for it. The model has 16.8 to 16.9 GiB
of the 22.1 GiB of either GPU in use.
The high-water mark of the host memory of the process (`ru_maxrss`, read at the end of the job) is 18.9 GiB, above
the 16 GiB of the row; it is the same after 100 and after 303 frames, so it is probably reached while the model
loads (the moment was not recorded). 4 GiB more are $0.03 an hour. The cold start of the baseline is still an
assumption (the job loaded the model in 18 to 29 s). The first deployment measures it, three times, with
`scripts/smoke_deploy.py worker`; `docs/reports/M1b-05-deploy.md` has the table.

The row of the H200 is measured with the authors' English demo (`docs/reports/M0-10-english-baseline.md`):

- Cold start: 159.0, 163.5 and 209.5 s from the start of the container to the first "ready" of the server, in
  three new containers, after 2.3 to 4.5 s in the provider's queue. The row uses the slowest. A second load in a
  container that still holds the compiled code took 76.8 to 119.1 s.
- Host: the load holds 119.5 to 120.2 GiB at its peak (54.9 to 55.6 GiB anonymous, the rest pages of the weight
  files) and keeps about 8 cores busy; a loaded server holds less than 10 GiB and keeps less than one core busy.
  A host with less than 128 GiB was not tried.

Prices as of 2026-12-03 live in `locks/prices.json`. Privacy: no audio or text of public sessions is stored; only
metrics. Of a visitor the ledger keeps the hash, never the address. The bot check is a service of Cloudflare: from
the start button on, its widget runs in the browser of the visitor and talks to Cloudflare, which the page says
before it asks for consent (see "Web client").
Routing: provider functions enter through US East by default; options and costs are in
`design-plan.md` section 9.6 and are measured in M1b-07.
