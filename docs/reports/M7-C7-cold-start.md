# M7-C7 The worker's cold start

Steps 1 to 3 of 4 and the window (2026-12-10), nothing deployed. `scripts/measure_start.py` starts the closed worker
twice on a new H200 container (first read on that host / read again; seconds since the process began); head pack
`M7-D3/20261210T010654Z` (provisional). Runs `M7-C7/20261210T045227Z` to `…070718Z`, two a column, the first with
the head.

| Phase | Before | With the cache | Mouth ready first |
|---|---|---|---|
| The cache's file (39 MB) with the imports; the profile hashed (MD5) | none; 8.1 to 8.7 / 5.1 to 6.2 with the imports | 4.5 to 7.7; 1.1 to 1.6 | 4.2 to 7.0; 1.1 to 1.9 |
| Thinker into host memory (70.5 GB); onto the device | 36 to 46 / 20 to 21; 11 to 14 | 41 to 44 / 19 to 21; 11 to 12 | 36 to 43 / 21; 12 to 13 |
| Talker, ear and codec onto the device | 8.6 to 10.8 / 5.3 to 6.1 | 9.1 to 9.5 / 5.1 to 5.3 | 9.0 to 9.6 / 5.4 to 6.1 |
| Mouth: its step compiled and warm | 67.3 to 73.4 | 15.4 to 16.3 / 14.8 to 15.0 | 16.0 to 16.2 / 15.3 |
| Talker warm; codec warm | 5.9 to 7.1; 7.9 to 10.6 | 2.8 to 2.9; 2.7 to 3.5 | 2.9 to 3.1; 3.1 to 3.5 |
| Prefills and the first conversation (decision 0020) | 4.3 to 4.6 | 4.2 to 4.5 | 4.2 to 4.4 |
| **Mouth alone: ready** | **153 to 171 / 128 to 134** | **99.6 / 68.9** | **93.1 / 70.4** |
| Head: persona read, its step compiled and warm | 49.5 to 53.9 | 9.1 / 8.5 | 9.7 / 9.0 |
| Head: the positions of text merged, compiled and warm | 52.4 to 55.9 | 8.5 / 8.5 | 9.8 / 9.3 |
| Head pack read, swapped in, checked, swapped back | 0.5 to 1.0 | 2.3 / 0.5 | 0.8 / 0.6 |
| **With the head: ready** | **294 to 318 / 270 to 281** | **146.6 / 113.2** | **120.5 / 89.0** |
| Head: 150 turns of noise (100 lengths untimed, 50 timed) | 32 to 34, before ready | 29.2 / 29.1, before ready | 34.5 / 31.6, behind ready |
| **With the head: the head built** | = ready | = ready | **155.0 / 120.6** |

Plus 6 to 8 s of container and job. Peaks with the cache: 104.3 GiB on the device, as before (106,703 to 106,841
MiB against 106,839 to 106,841: the cache saves no device memory), 119.7 GiB of host memory. Compiling left: 14 s
of the mouth, 30 s with the head (Dynamo's tracing, which torch 2.8 does not cache).

## What the measure says

- Step 1: compiling was the largest part; a new host reads the files 22 to 33 s slower than a warm one.
- **The compiler's cache** (`engines/compiled.py`, built offline by `scripts/precompile.py`, one file per key of
  code, environment, GPU and profile) takes 53 to 71 s off the mouth alone, 148 to 172 s off the start with the head.
  **Mouth ready first** takes the turns of noise out of the time to ready: ready 26.1 / 24.2 s sooner (untouched
  phases differ by 4.6 / 4.8 s between the containers). They run behind it, one a piece (151, the longest 0.47 s),
  each only while no conversation runs. **The window** (ready until built): **34.5 s new host, 31.6 s warm**.
- **Identical outputs** (`precompile.py`, `…064721Z`, `same: true`): a start that loads the cache and holds a
  conversation in the window (head off; step p99 57.4 ms) leaves the outputs of one that built the head in `open`;
  its other conversations equal `…054519Z` (before step 2) to the token; step p99 55.3 to 55.7 ms (53.6 to 56.7).
- **Not adopted: fewer turns of noise.** Not for identical outputs (no checked conversation depends on the budgets;
  two starts with all turns differ as much, `read` 22.8 and 25.0 ms). For the budgets: `read` reached 33.0 and 35.4
  ms at 20 and 40% against 22.8 to 26.5 with all, above the about 27 ms that a step of about 53 ms leaves in a frame
  of 80 ms. Behind ready now, fewer would only shorten the window.

## Step 3: the thinker read straight to the device

| Phase (`…094006Z`, the head on; new host / again) | Mouth ready first (step 2) | Step 3 |
|---|---|---|
| The cache's file with the imports; the profile hashed (MD5) | 4.2 to 7.0; 1.1 to 1.9 | 6.7 / 4.1; none (decision 0137) |
| Thinker into host memory; onto the device | 36 to 43 / 21; 12 to 13 | none; 29.2 / 13.2 |
| **With the head: ready**; the head built | **120.5 / 89.0**; 155.0 / 120.6 | **91.7 / 67.4**; 121.7 / 97.9 |
| Peaks: device; host memory | 104.3 GiB; 119.7 GiB | 104.4 GiB (113.1 the second start); 24.9 GiB |

- 16 threads read the thinker's 63.4 GB in 64 MiB blocks through page-locked buffers onto its tensors on the device,
  where transformers builds it (`engines/weights.py`); it then gives back the about 30 GiB that its experts, read one
  by one and fused, leave in torch's allocator (without: 133.8 GiB, `…091423Z`; 113.1 is that moment of a start).
  The host could be smaller than 128 GiB (not changed here).
- **Identical.** The 1,411 tensors equal the authors' loader's to the bit (`…090033Z`; 60.2 GiB allocated at most).
  Both loaders, one container, one cache (`…090425Z`): identical outputs and `written`. The final code's precompile
  (`…092304Z`, key 5e7a7f784432b394, `same: true`) equals step 2's `…064721Z` in both.
- **Outputs vary between containers** with the same code and cache, each consistent in itself: `…084656Z` (key
  5d1849bd64ec1469) differs from `…064721Z` in all four conversations from frame 62, the A/B in `written` at 2 of 17
  turns. Not the loader: a check of identical outputs holds within one container.

## The window: the visitor chooses (the owner, 2026-12-10)

Ready with the head at 120.5 / 89.0 s (294 to 318 before); the mouth alone 93.1 / 70.4. Admission's countdowns
(spec 07, "While the head is built") release the slot 3 s after they run out (the page's number is up to a poll old);
the page shows what the server says is left. Held on a ready engine without a conversation (the cold start before it
is the same on every path):

| Path | At most / typical | The visitor sees |
|---|---|---|
| Switch off, or the head built (today's path, unchanged) | 1 to 4 s / 2 s; no countdown | the conversation |
| Start now (`choose`, then without the head) | 23 s / a few s | her line, two buttons, 残り 20 秒 |
| Wait, the head built, start with it | 98 s / about 35 s (window, 2 s of polling, the press) | あと約 N 秒、最大 M 秒, then 15 s |
| Wait, the 60 s over, start without it | 98 s / 75 to 98 s | only 通常モードで始める, 15 s |
| A countdown runs out (`choose` / `press` / `late`) | 23 / 98 / 98 s | 時間切れ… and the contact |
| A closed tab | at once (DELETE on `pagehide`); if lost or the ledger fails, the countdown's end and 3 s | |
| Queue or cold start (`queued`, `starting`) | the wait itself: no countdown, no extra hold; 待つ there skips the 20 s | 目安：あと約 N 秒; her line |
| A build that failed | none: no countdown, as with the head built; `ready` says `building` | the switch, then the earlier line |

- **Books.** A lease that leaves a countdown without a conversation is billed `cost` of the seconds since its claim
  (cold start and hold, plus 200 s of idle and end), as a session is, the rest of its reservation freed, and its
  epoch set to -1: the 2 sessions a day do not count it, but it is one of the visitor's 3 waits a day. A DELETE while
  the engine starts and a reap at the deadline stay as before (the whole reservation, a counted session). No schema
  change. Uncounted waits would let one address spend the day's GPU budget: closed by the cap of 3 waits a day (the
  owner, 2026-12-10; `Limits.visitor_waits`, spec 07 "Quota").
- **Ticket** 100 s (was 60): the longest hold (98 s, with the grace) and 2 s to ask once ready, so that a
  conversation after the longest wait has its 60 s. A lease of 460 s reserves 206 cents (193); a day still admits 7 cold / 12 warm / 5 at worst
  (baseline 35 cents, worst 6, was 7). The gateway stays 220 s after its last request. In the worst case (a cold
  start that uses its whole allowance, then the longest hold) the conversation can be about 1 s shorter than 60 s.
  The cut 2 s before the lease's deadline (`CUT_S`, #276) shortens a hold only for an engine ready more than 58 s
  after its allowance of 300 s (ready + 2 + 98 > 460 - 2): the times above stand (its process is ready in about 92 s).
- **Second session after a cold start.** A first visitor who starts at once, 2 s after ready, leaves 2.4 s of build
  before the session; the head is built 30.2 s after it ends (`test_worker.py`, 151 pieces as measured): a visitor who
  waits from then has it within the 60 s. Back to back without the head, each gap (0 to 2.5 s) alone moves the build:
  12 to 30 sessions.
- **Today's path** has no "admitted, not pressed start" state (start comes before the POST), so the 15 s do not apply;
  a tab gone without its DELETE holds the slot to the lease's deadline (460 s, was 420). Left for the coordinator.
- **Fixed at the connection** (the owner, 2026-12-10). The earlier line stays for the race alone (the coordinator's
  reading, for the owner to confirm). A gateway restart loses the countdowns: the lease's deadline holds.

**Cost** (`task` = M7-C7): step 1 $3.12 (8 starts), step 2 $4.16 (2 cache builds, 8 starts), the window none,
step 3 $4.40 (2 cache builds, a check of the weights, the A/B, 2 measures of 2 starts): $11.68.
