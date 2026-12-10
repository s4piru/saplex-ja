# M7-C7 The worker's cold start

Steps 1 to 4 and the window (2026-12-10), nothing of the demo deployed. `scripts/measure_start.py`: the closed worker
twice on a new H200 (first read on the host / again; seconds since the process began, plus 6 to 8 s), head pack
`M7-D3/20261210T010654Z`.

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

- **Step 2**: the compiler's cache (`engines/compiled.py`, built by `scripts/precompile.py`; Dynamo's tracing, 14 /
  30 s, is left); the mouth ready first, 151 turns of noise behind it while no conversation runs (longest 0.47 s).
- **Step 3**: the thinker read straight to the device (`engines/weights.py`); the build gives back the ~30 GiB that
  its fused experts leave in torch's allocator (`…091423Z`: 133.8 GiB without; a second start 113.1 GiB at peak).
- **Identical outputs within one container** (`…064721Z`, `…090033Z`, `…090425Z`, `…092304Z`); between containers
  they vary (`…084656Z` from frame 62), so a run keeps its host (`upstream.host`) beside its hashes.
- **Admission's estimates** (`admission.py`): `START_S` keeps step 2's whole start on a new host (the mouth alone
  ready at 93.1 s, with the head 120.5 s) and `HEAD_S` its window (34.5 s); `RESTORE_S` step 4's longer restore.

## Step 4: a GPU memory snapshot

Calls of the app `saplex-snapshot-check` (`scripts/snapshot_check.py`, deployed by the owner; results in
`M7-C7/20261210T122500Z/snapshot.jsonl`). Every host: H200, driver 620.70.06, torch 2.8.0+cu128, the CPU hidden.

| Call | Host | From the call to an engine with its head built | Check: hash of `outputs` and `written` |
|---|---|---|---|
| 1: started, then snapshotted | AWS us-west | 377.9 s (no cache for its key), then 76.8 s of snapshot | db39c029 before and after |
| 2: restored | AWS us-east | **48.7 s** | db39c029 |
| 3: restored, then a cold start beside it | AWS us-east | **42.0 s**; the cold start 364.9 s | db39c029, both |

- **Identical** in each container, across the snapshot, its restores and a cold start on a restore's host, and
  equal to `…092304Z` (CHECK's three conversations). Step p99 after a snapshot or restore 52 to 59 ms, against 50 to
  52 before it and beside it. Not measured: the worker itself (a server, not this class: `<ready>`, its input,
  server and proxy after a restore); a snapshotting start with the cache; after a second deploy; a warm host against
  a new one; the first head-on conversation after a restore (this snapshot came after CHECK, the worker's before).
- **Adopted** (decision 0138; spec 07, `SAPLEX_SNAPSHOT`). A comment in `engines/paper_ja.py` changed the key: main's
  944e88d5f6f98c63 has no cache until `precompile.py` runs (the release checklist of M7-C5).

## The window: the visitor chooses (the owner, 2026-12-10)

Admission's countdowns (spec 07) release the slot 3 s after they run out. Held on a ready engine without a
conversation; a worker restored from the snapshot has its head built, so it takes the first row:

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

- **Books.** A wait without a conversation is billed as a session and is one of the visitor's 3 waits a day
  (`Limits.visitor_waits`). **Ticket** 100 s; a lease of 460 s reserves 206 cents. At worst the conversation is
  about 1 s short of 60 s; the cut 2 s before the deadline binds only past 358 s to ready.
- A second session after a cold start starts 2.4 s into the build. A tab gone without its DELETE, or a gateway
  restart, holds the slot to the lease's deadline. The choice is fixed at the connection (the owner).

**Cost** (`task` = M7-C7): step 1 $3.12, step 2 $4.16, step 3 $4.40, step 4 $2.95, the window none: $14.63.
