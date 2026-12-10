# M7-C7 The worker's cold start

Steps 1 and 2 of 4 (2026-12-10), nothing deployed. `scripts/measure_start.py` starts the closed worker twice on a
new H200 container: first read of the files on that host / read again. Seconds since the process began
(`paper_worker.phases`); head pack `M7-D3/20261210T010654Z` (provisional). Runs `M7-C7/20261210T045227Z`, `…050926Z`,
`…050313Z`, `…051920Z` (before), `…055913Z`, `…060454Z` (cache), `…070150Z`, `…070718Z` (mouth ready first); the
first of each pair with the head.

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

- Step 1: compiling was the largest part; a new host reads the files 22 to 33 s slower than a warm one (a first
  start is 25 to 38 s longer).
- **The compiler's cache** (`engines/compiled.py`, built offline by `scripts/precompile.py`, one file per key of
  code, environment, GPU and profile) takes 53 to 71 s off the mouth alone, 148 to 172 s off the start with the head.
  **Mouth ready first** takes the 150 turns of noise (29.2 / 29.1 s) out of the time to ready; measured, ready is
  26.1 / 24.2 s sooner, one container on each side (the cache's in us-east, the others us-west AWS), whose untouched
  phases differ by 4.6 / 4.8 s. The turns of noise run behind ready, one turn a piece (151 pieces,
  the longest 0.47 s), each only while no conversation runs: a conversation waits for one piece at most.
- **Identical outputs** (`scripts/precompile.py`, run `…064721Z`, `same: true`): a start that loads the cache and
  holds a conversation in the window (head chosen, run off: step p99 57.4 ms, longest 73.8) leaves the tokens,
  codes, scripts and head's answer of the start that compiled and built the head in `open`; its three other
  conversations equal run `…054519Z` (the code before step 2) to the token; step p99 55.3 to 55.7 ms (both starts of
  `…054519Z`: 53.6 to 56.7).
- **The window** (ready until the head is built): **34.5 s on a new host, 31.6 s on a warm one**, plus every
  conversation held in it, which the build waits for. It reads no files.

## The first visitor of a cold worker

- **Gains**: with the head the worker is ready at 120.5 s on a new host (294 to 318 before, 146.6 with the cache
  alone) and 89.0 s on a warm one (270 to 281; 113.2). The mouth alone, with nothing to build behind: 93.1 / 70.4.
- **Loses**: the head for that conversation. Connecting 1 to 4 s after ready (the page asks every 2 s), it runs
  with the head off; admission's answers say `building` for the whole wait (a worker with a head that does not
  answer has not built it), and so does `ready`: the page shows the switch off and disabled with the owner's line. The head comes after it; with a queue the build moves only in the gaps between sessions.

## Not adopted

- **Fewer turns of noise.** Not for identical outputs: no checked conversation depends on the budgets (`head` and
  `delegated` run unpaced, `mouth` and `window` with the head off), and two starts with all turns differ as much
  (`read` 22.8 and 25.0 ms in `…064721Z`, both `same: true`). For the budgets themselves: with few slices the p99 is
  about their largest, and `read` reached 33.0 and 35.4 ms at 20 and 40% (`hear` 34.9 and 39.0 in `…054519Z`),
  against 22.8 to 26.5 with all, above the about 27 ms that a step of about 53 ms (p50) leaves in a frame of 80 ms:
  in a paced conversation that slice could never start. Behind ready now, fewer would only shorten the window.

## Cost

| Step | Jobs | List price | Billed (`task` = M7-C7) |
|---|---|---|---|
| 1 | 4 containers, 8 starts | $3.15 | $3.12 |
| 2 | 2 cache builds ($1.11, $1.26), 4 containers of starts ($0.30 to $0.50) | $3.95 | $4.16 |
| Task so far | | $7.10 | $7.28 |
