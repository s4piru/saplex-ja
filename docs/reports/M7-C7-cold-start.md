# M7-C7 The worker's cold start

Steps 1 to 4 and the window (2026-12-10), nothing of the demo deployed. `scripts/measure_start.py` starts the closed
worker twice on a new H200 container (first read on that host / again; seconds since the process began, plus 6 to 8 s
of container and job), with the provisional head pack `M7-D3/20261210T010654Z`.

| Phase | Step 1 (before) | Steps 2 and 3 (`…094006Z`) |
|---|---|---|
| The cache's file with the imports; the profile hashed (MD5) | none; 8.1 to 8.7 / 5.1 to 6.2 | 6.7 / 4.1; none (decision 0137) |
| Thinker onto the device (63.4 GB) | 47 to 60 / 31 to 35, through host memory | 29.2 / 13.2, straight |
| Mouth: its step compiled and warm | 67.3 to 73.4 | 15.8 / 14.8 |
| Head: persona, positions of text, pack | 102 to 111 | 18.8 / 18.4 |
| **With the head: ready** | **294 to 318 / 270 to 281** | **91.7 / 67.4** |
| Head: 150 turns of noise | 32 to 34, before ready | 30.0 / 30.5, behind ready (the window) |
| **The head built** | = ready | **121.7 / 97.9** |
| Peaks: device; host memory | 104.3 GiB; 119.7 GiB | 104.4 GiB; 24.9 GiB |

- **Step 2**: the compiler's cache (`engines/compiled.py`, built by `scripts/precompile.py` per key of code,
  environment, GPU and profile; Dynamo's tracing, 14 / 30 s, is left) and the mouth ready first, the turns of noise
  behind it while no conversation runs (151 pieces, the longest 0.47 s). Fewer turns not adopted (`read` 33 to 35 ms).
- **Step 3**: the thinker read straight to the device (`engines/weights.py`, 16 threads, 64 MiB page-locked blocks);
  the build gives back the about 30 GiB that its fused experts leave in torch's allocator (`…091423Z`: 133.8 GiB
  without). A second start reaches 113.1 GiB for a moment. A host smaller than 128 GiB would do (not changed).
- **Identical outputs, within one container**: cache and compile (`…064721Z`), the thinker's tensors to the bit
  (`…090033Z`), both loaders (`…090425Z`); the final precompile `…092304Z` equals `…064721Z`. Between containers
  they vary (`…084656Z` from frame 62; the A/B in `written`), so a run keeps its host beside its hashes
  (`upstream.host`: cloud, region, GPU, driver, torch with its CUDA, CPU).

## Step 4: a GPU memory snapshot

Calls of the app `saplex-snapshot-check` (`scripts/snapshot_check.py`, deployed by the owner; results in
`M7-C7/20261210T122500Z/snapshot.jsonl`). Every host: H200, driver 620.70.06, torch 2.8.0+cu128, the CPU hidden.

| Call | Host | From the call to an engine with its head built | Check: hash of `outputs` and `written` |
|---|---|---|---|
| 1: started, then snapshotted | AWS us-west | 377.9 s (no cache for its key), then 76.8 s of snapshot | db39c029 before and after |
| 2: restored | AWS us-east | **48.7 s** | db39c029 |
| 3: restored, then a cold start beside it | AWS us-east | **42.0 s**; the cold start 364.9 s | db39c029, both |

- **Identical** in each container, across the snapshot, its restores and a cold start on a restore's host, and
  equal to `…092304Z` in the three conversations of CHECK: same fingerprint or another region, they agree. Step p99
  after a snapshot or a restore 52 to 59 ms, against 50 to 52 before it and beside it (the head +3 to +7 ms).
- The engine's child process is kept whole. Warm and new hosts cannot be told apart (no host in the fingerprint; two
  restores in one region). After a second deploy: not measured.
- **Adopting** would change: the worker's server with the GPU snapshot (alpha), its child building the head before
  the snapshot and listening after the restore, one compile thread. A deploy pays its first starts whole and about
  77 s of snapshot (2 to 3 per GPU type); the snapshot holds the head pack.
- A comment in `engines/paper_ja.py` changed the key: main's 944e88d5f6f98c63 has no cache until `precompile.py` runs.

## The window: the visitor chooses (the owner, 2026-12-10)

Admission's countdowns (spec 07, "While the head is built") release the slot 3 s after they run out; the page shows
what the server says is left. Held on a ready engine without a conversation (the cold start is the same on every path):

| Path | At most / typical | The visitor sees |
|---|---|---|
| Switch off, or the head built (today's path, unchanged) | 1 to 4 s / 2 s; no countdown | the conversation |
| Start now (`choose`, then without the head) | 23 s / a few s | her line, two buttons, 残り 20 秒 |
| Wait, the head built, start with it | 98 s / about 35 s (window, 2 s of polling, the press) | あと約 N 秒、最大 M 秒, then 15 s |
| Wait, the 60 s over, start without it | 98 s / 75 to 98 s | only 通常モードで始める, 15 s |
| A countdown runs out (`choose` / `press` / `late`) | 23 / 98 / 98 s | 時間切れ… and the contact |
| A closed tab | at once (DELETE on `pagehide`); if lost or the ledger fails, the countdown's end and 3 s | |
| Queue or cold start (`queued`, `starting`) | the wait itself: no countdown, no extra hold | 目安：あと約 N 秒; her line |
| A build that failed | none: no countdown; `ready` says `building` | the switch, then the earlier line |

- **Books.** A wait without a conversation is billed as a session is, and is one of the visitor's 3 waits a day (the
  owner; `Limits.visitor_waits`); a DELETE while the engine starts and a reap at the deadline are counted sessions.
- **Ticket** 100 s (98 s of hold, 2 s to ask); a lease of 460 s reserves 206 cents (7 cold / 12 warm a day). At worst
  the conversation is about 1 s short of 60 s; the cut 2 s before the deadline binds only past 358 s to ready.
- **A second session after a cold start** starts 2.4 s into the build; the head is built 30.2 s after it. A tab gone
  without its DELETE holds the slot to the lease's deadline; so does a gateway restart. The choice is fixed at the
  connection (the owner); the earlier line stays for the race alone (for the owner to confirm).

**Cost** (`task` = M7-C7): step 1 $3.12, step 2 $4.16, step 3 $4.40, step 4 $2.95, the window none: $14.63.
