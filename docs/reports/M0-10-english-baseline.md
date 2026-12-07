# M0-10 English baseline: the authors' demo on one H200

Status: measured on 2026-12-03. One smoke start and three cold starts ran on an H200 at Modal; every table below is
filled from the files of those runs. Step 4 of the task, the owner's impression, is closed without one: the owner
decided on 2026-12-04 not to talk to the demo and not to listen to the sessions, and a second recognizer stands in
("In place of the owner's impression"). No human has listened to any audio of this task.

| What | Measured in the three cold starts of the full run | Assumed before |
|---|---|---|
| Cold start: start of the container to the server's first "ready" | 159.0, 163.5 and 209.5 s | about 8 min (spec 07) |
| GPU memory at its peak | 130,461 MiB (127.4 GiB) of 143,771 MiB on the device; 111.58 GiB allocated and 126.5 GiB reserved in the allocator | "about 112 GB" (the authors) |
| Host memory at its peak | 119.5 to 120.2 GiB in use during the load, 54.9 to 55.6 GiB of it anonymous; 9.6 to 9.8 GiB while a session runs | 64 GiB, or 192 GiB (spec 08) |
| Cores busy | 7.9 at the peak of the server's load, 1.8 to 2.5 over the whole load, 0.9 to 1.0 during a session | 8 |
| Frame time at real-time pace, p50 / p90 / p99 | 62.79 to 68.94 / 65.35 to 72.31 / 72.69 to 80.63 ms | p90 52.6 ms (the authors) |
| Frame time unpaced, p50 / p90 / p99 | 59.15 to 63.41 / 60.58 to 65.85 / 61.79 to 71.31 ms | |
| Bytes read until "ready" | 9.47 GiB through read calls, and 64.6 GiB of file pages at the peak | |
| List price of a start with both sessions | $0.56, $0.57 and $0.74 at $6.39 an hour | |

## Purpose

Run the authors' English demo unchanged, through their own entry points, and measure what the cost model needs
before any training starts: the time from the start of a container until the server is ready (three cold starts),
the peak of GPU memory, the peak of host memory, the cores it keeps busy, the time of a frame (p50, p90, p99) and
the bytes it reads. Before this report spec 07 ("Cost model") stated the cold start as "~8 min" and spec 08 said
"Host memory is unmeasured".

## Environment

- Provider: Modal, client 1.7.0, the owner's one workspace, environment `main`. App `saplex-run-upstream`, tag
  `task=M0-10`. `modal run` only: no deployment, no web endpoint. No secret is attached to any function.
- One container per start: one H200, 8 cores requested and at most 24, 128 GiB requested and at most 192 GiB,
  `retries=0`, `max_containers=1`, `single_use_containers=True`, no region, preemptible. List price
  (`locks/prices.json`): $6.39 an hour for the request, $7.66 an hour if all 24 cores and 192 GiB are
  used. Specs 07 and 08 assumed 8 cores and 64 GiB ($5.88) before this report; 128 GiB is asked for because of
  check 3 below.
- What the containers of the GPU runs reported: `NVIDIA H200`, driver 620.70.06, 143,771 MiB; 24 cores visible.
  Modal placed the smoke start in us-east at AWS and the three starts of the full run in us-east at AWS, us-west at
  AWS and us-east at OCI.
- Image `im-uZwM3SrXCRyoskVMWKELNn` in every start: `debian_slim` with Python 3.12 (the client refuses an image on
  3.10), `git`, `ffmpeg`, the compiler that `debian_slim` brings (gcc 14.2.0), `uv` 0.13.12, the authors'
  repository at `a83ed751d316e8d94302dd6e8b4362f341399e91` (`locks/code.json`) in `/opt/awaken`, and their
  environment from `uv sync --locked` on a Python 3.10.22 that uv fetches: 84 packages, torch 2.8.0+cu128, 6.9 GB.
  Every `meta.json` of a session states the same commit with `git_dirty` false, and `md5_check.verified` true.
- Weights: volume `saplex-models`, read-only at `/models`, `HF_HOME=/models/huggingface`, `HF_HUB_OFFLINE=1`
  (spec 01). The demo loads `openmartdev/AwakenFullDuplex-Qwen3Omni` at `d4f5f5295fe483e6437148a3663b86b51fcc96fc`
  (7.91 GB), `Qwen/Qwen3-Omni-30B-A3B-Instruct` (70.53 GB) and the codec of `kyutai/moshiko-pytorch-bf16`
  (0.38 GB); revisions and hashes are in `locks/models.json`.
- Outputs: volume `saplex-runs` at `/runs`, below `M0-10/<run id>/start<k>/`.
- Terms: the owner allowed the upstream English weights for private verification. Nothing that holds audio is
  committed: this report gets numbers only.

## Method

`scripts/run_upstream.py::main` starts the starts one after the other. A start is one new container that runs
`saplex.cloud.upstream.measure`:

1. `claim` a marker on the volume of the runs, `check_deadline`. A start that Modal starts a second time finds the
   marker and raises; nothing is paid twice.
2. Cut the input: the left channel (the user) of demo recording `k` of the authors' repository, as 24 kHz mono
   (`ffmpeg`). The three recordings have 42.5 s, 41.0 s and 44.4 s. The smoke run keeps the first 10 s.
3. Server: start `awaken-server` on 127.0.0.1:8998 and ask `/api/status` every 0.5 s until it says "ready". Then
   `awaken-client` feeds the input at real-time pace, with 3 s of silence after it. SIGTERM ends the server.
4. Offline: `awaken-offline` with the same input in a second process, which loads everything again and feeds the
   frames as fast as they are computed. Only that process knows the peaks of its allocator, so it is started with
   a few lines of Python that call the authors' `offline.main`, as their console script does, and then print
   `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`.

Nothing of the authors' code is imported, copied or changed; both programs run in their own environment as child
processes and are measured from outside.

| Number | Where it comes from |
|---|---|
| `queued_s` | first statement of the job minus `/proc/uptime` (the start of the container), minus the time of the call on the caller's clock: two clocks |
| `body_s`, `spawned_s` | from the start of the container to the first statement of the job, and to the start of the server process |
| `listening_s`, `ready_s` | to the first answer of `/api/status`, and to its first answer "ready". `ready_s` is the cold start |
| `compiling_s` | to the first entry in the folder of the compiler's cache (`TORCHINDUCTOR_CACHE_DIR`): the first compilation of `torch.compile` starts there |
| GPU memory | `nvidia-smi --query-gpu=memory.used --loop-ms=500`, largest sample of the server phase and of the offline phase; `arm_gb` is the authors' own figure (`arm.mem_gb` of `meta.json`) |
| `torch_gib` | allocated and reserved peaks of the allocator in the offline process |
| host memory | `/proc/meminfo` every 0.5 s: `MemTotal - MemFree`, `AnonPages`, `Cached`. The sandbox counts the whole container and keeps no high-water mark (check 2), so the largest sample stands for it |
| cores busy | `/proc/stat` (whole container), CPU seconds over wall seconds: during the load, during the paced session, and the largest average over ten samples in a row (4.5 s) |
| frame time | the authors' `meta.json` of a session: `tick_ms_ex_first5` (p50, p90, p99 without the first five frames), `rtf_p90`, the p50 of every component. `in_out_ms` and `max_queue` are from their client |
| bytes read | `rchar` in `/proc/<pid>/io` of the server when it is ready, and the peak of `Cached`: weights that are mapped are not read calls (check 3) |
| USD | seconds since the start of the container times the list price of the request; the billed amount is read from the billing report afterwards |

Where the weights are hashed: not in this job. The caller runs `verify` first (spec 01 "Locks",
`docs/decisions/0009-gpu-jobs-do-not-hash.md`); the md5 pass of the authors' loader over its own pinned files is
part of their load and stays in the cold start.

Kept on `saplex-runs` for every start: `claimed`, `result.json` (everything measured, with all samples),
`server.log`, `offline.log`, and of both sessions `timing.json`, `meta.json`, `stream.json`, `codes.npz` and
`agent.wav`. `transcript.txt` is kept for the offline session only, because the authors' server writes none; the
agent's text of the server session is `summary.text` of `client.json`, which is kept with it. The recordings of
the input that the authors' server writes (`user.wav`, `stereo.wav`) stay in the container and end with it.

## Commands

Run from the repository root with the extra `cloud` installed, by the orchestrator, in this order on 2026-12-03.
Each command was started only after the one before it had ended with status 0.

```
modal run scripts/fetch_models.py::verify
modal run scripts/run_upstream.py::main
modal run scripts/run_upstream.py::main --starts 3 --seconds 0 --minutes 40
```

All three ran in the working copy of this branch with the code of commit `3ece4ff`. A run does not record the
commit; it follows from the times: `3ece4ff` was committed at 16:20 UTC, the commands ran from 16:21 to 16:47 UTC,
and the next commit is from 17:02 UTC. The only change that the branch made to `scripts/` or `src/` after
`3ece4ff`, before `main` was merged into it, is one line of the docstring of `scripts/run_upstream.py`
(`--minutes 75` became `--minutes 40`).

| Command | What it is | Run | Time in containers, list price | Hard upper bound |
|---|---|---|---|---|
| `verify` | the volume against `locks/models.json`, one core, no GPU | ended at 16:24 UTC with status 0 and no line of drift | less than $0.01 | 10 min |
| `main` | smoke run: one cold start, 10 s of recording 0 through both entry points | run `20261203T162415Z`, status 0 | 277.3 s, $0.49 | 30 min after the command starts: $3.83 |
| `main --starts 3 --seconds 0 --minutes 40` | full run: three cold starts, the whole recordings 0, 1, 2 | run `20261203T162915Z`, status 0 | 317.9 + 321.6 + 416.8 = 1,056.3 s, $1.87 | 40 min after the command starts: $5.11 |

- The smoke run is the same path as the full run with one start and 10 s of input. Its line holds `whole_s` and
  `whole_usd`, the time and price of one start with a whole recording: 341.4 s and $0.61, so $1.83 for three
  starts. That is far below the planned 25 USD, so the full run was started, with a deadline of 40 minutes in
  place of the 75 that were planned before any number existed.
- How the extrapolation held: the three starts took 1,056.3 s and $1.87, which is 3% more than 3 x 341.4 s. Start
  by start it was 7% and 6% less and 22% more: the third start was slower in every phase, and one start cannot
  show such a spread.
- The estimates written before any GPU ran (9 to 11 minutes of container for the smoke run, 30 to 36 minutes for
  the full run) were about twice the 4.6 and 17.6 minutes that were measured.
- The bounds are the deadline times the price of a container that uses all 24 cores and 192 GiB. The deadline is
  absolute and is passed to every start; the provider's timeout of a start is the time left to it. Time in the
  queue for a GPU counts against the deadline and costs nothing.
- Success: exit status 0 and, for every start, a line `start <k>: function call <id>` followed by one line of JSON
  with numbers in `ready_s`, `compiling_s`, `server.tick_ms`, `offline.tick_ms` and `offline.torch_gib`.
  `modal volume ls saplex-runs M0-10/<run id>/start<k>` then shows `claimed`, `offline`, `offline.log`,
  `result.json`, `server`, `server.log`. Both runs showed all of it.
- Failure: the command ends with the error of the start; the last 30 lines of both logs are in its output, and
  the logs and a `result.json` with what was measured before the failure are on the volume. A run is never
  repeated with its run ID. A start that the provider preempts is lost in the same way: its second attempt meets
  the marker. No start failed and none was preempted.
- The command has to stay alive: it starts each start after the one before it returned.
- After the runs `modal app list` showed every app of this task stopped and `modal container list` was empty
  (16:47 UTC).
- The billed amount comes from `modal billing report --for today --resolution h --show-resources --tag-names task
  --json` once the provider's hour has closed, and is written into `docs/reports/costs.md`.

## Checks without a GPU (2026-12-03)

Six steps on Modal before the GPU runs, all with tag `task=M0-10`; four of them are function runs, none had a GPU.
Billed for the tag by then: $0.032 (billing report read at 15:37 UTC).

| # | What ran | Result | Time |
|---|---|---|---|
| 1 | image build only | the builder sets `UV_INDEX_URL` to a mirror, which `uv sync --locked` takes for a change of the lock; with `env -u UV_INDEX_URL` the lock is used as it is | build 49 s |
| 2 | function, 2 cores, 4 GiB (the container was preempted once and started again by Modal) | `/proc/uptime` is 1.7 s at the first statement; cgroup v1 only; `/proc/stat` and `/proc/meminfo` count the whole container; `read_bytes` is always 0. The three recordings convert (240,000 samples for 10 s). `--help` of the three entry points works. Offline, on the read-only mount: the release resolves to the pinned snapshot, the md5 pass of the authors' pinned files finds no difference in 13.9 s, the tokenizer loads in 5.5 s, the persona has 634 tokens, the codec file resolves, `torch.compile(mode="reduce-overhead")` works on the CPU in 15.4 s. Writing to the mount fails with error 30 | about 51 s |
| 3 | function, 4 cores, 80 GiB requested, no limit | `from_pretrained` of the thinker (bf16, 31,719,205,488 parameters, 63.4 GB) on the read-only cache: 56.5 s. Memory in use by the container peaked at 119.1 GiB (127.8 GB): 54.6 GiB anonymous and 64.5 GiB pages of files. `rchar` of the process: 157 MB | 78.3 s |
| 4 | function, timeout 20 s in the decorator, called with `with_options(timeout=60)`, sleeps 40 s | returned after 40.0 s: the larger timeout applies (an open point of the M0-09 report) | 40.0 s |
| 5 | function, 8 to 24 cores, 4 to 16 GiB, both volumes, the wrapper against the authors' real server with a stand-in for `nvidia-smi` | 24 cores visible and usable, `OMP_NUM_THREADS=8`, `MemTotal` is the limit. The port refuses at 0.25 s, the server says "loading" at 6.3 s and "error" at 6.5 s ("load failed: Found no NVIDIA driver"), stays alive, and ends 0.27 s after SIGTERM with status -15. `measure` raises "the server did not load: ..." after 6.6 s and leaves `claimed` and `server.log` on `saplex-runs`; a second call with the same folder is refused. The offline process fails at the device and not at its arguments. The child processes see neither `PYTHONPATH` nor any `MODAL_` variable | 18.8 s |
| 6 | the app of `scripts/run_upstream.py` created at Modal without calling a function | accepted: one H200, 8.0 to 24.0 cores, memory limit 196,608 MiB, timeout 600, no retries, preemptible, no region, `single_use_containers`, `/models` read-only, no secret, no web endpoint, `max_containers` 1 | 2.2 s |

Check 3 is the reason for the memory request. The thinker alone, before it moves to the GPU, held 54.6 GiB that
cannot be dropped and 64.5 GiB of file pages that the kernel may drop; whether a 64 GiB container loads it is
therefore not known, and a container that is stopped for memory costs a whole start. 128 GiB with a limit of
192 GiB lets the load finish. The GPU runs saw the same peak: 119.5 to 120.2 GiB, 54.9 to 55.6 GiB of it anonymous.

`tests/cloud/test_cloud_upstream.py` (22 tests) and `tests/test_run_upstream.py` (4 tests) cover the logic with
small programs in the place of the server, the client, the offline run, `nvidia-smi`, `ldconfig` and `ffmpeg`.

## Results

One row per start; the names are the keys of the line that `main` prints. Every printed line was computed again
from the `result.json` of its start on `saplex-runs` and is the same. Smoke run: `M0-10/20261203T162415Z/start0`;
full run: `M0-10/20261203T162915Z/start0` to `start2`.

Cold start (seconds since the start of the container; `queued_s` is the time before it):

| Run | Start | Recording | `queued_s` | `body_s` | `spawned_s` | `listening_s` | `compiling_s` | `ready_s` | `seconds` |
|---|---|---|---|---|---|---|---|---|---|
| smoke | 0 | roommate-conflict | 2.8 | 1.1 | 2.1 | 5.6 | 137.7 | 169.0 | 277.3 |
| full | 0 | roommate-conflict | 2.3 | 1.8 | 2.9 | 6.5 | 131.2 | 159.0 | 317.9 |
| full | 1 | sick-dog | 2.8 | 1.5 | 3.1 | 6.6 | 136.4 | 163.5 | 321.6 |
| full | 2 | solo-trip | 4.5 | 2.1 | 3.0 | 7.4 | 178.2 | 209.5 | 416.8 |

`ready_s` of the full run: median 163.5 s, largest 209.5 s. With the queue a caller waited 161.3, 166.3 and 214.0 s.

Phases of the load, read from the samples of `result.json` (seconds since the start of the container). The
thinker is first loaded into host memory, which ends at the peak of host memory; its weights are on the GPU at the
first later sample with less than 8 GiB of host memory in use, when the device holds 61,181 to 61,699 MiB:

| Run | Start | Peak of host memory | Weights on the GPU (host memory below 8 GiB) | First compilation (`compiling_s`) | Ready (`ready_s`) |
|---|---|---|---|---|---|
| smoke | 0 | 61.3 | 72.4 | 137.7 | 169.0 |
| full | 0 | 56.6 | 67.1 | 131.2 | 159.0 |
| full | 1 | 61.7 | 72.2 | 136.4 | 163.5 |
| full | 2 | 86.9 | 104.9 | 178.2 | 209.5 |

8 to 13 s after that sample (at 81.9, 75.1, 81.3 and 117.5 s) the device rises from one sample to the next by
45,658 to 45,718 MiB, to about 119,800 MiB, while the host stays at 5.0 to 5.4 GiB. A step of that size comes once
more before "ready" and a third time when the session starts (below), where it is the prefill of the persona. The
two steps of the load fit the prefill and the second prefill of the authors' warm-up
(`inference/thinker/engine.py`); that is a reading of their code and not a measured cause, but neither step is
weights.

`offline.load_s`, the second load of a start: the duration of the offline process minus the `wall_sec` of its
session. The folder of the compiler's cache (`TORCHINDUCTOR_CACHE_DIR`, the same for both processes) held 39
entries when the offline process started and 39 when it ended, so this load compiled nothing. The page cache was
not warm: `Cached` was about 4 GiB or less when the offline process started and rose to 64.6 GiB again.

| Run | Start | `offline.load_s` |
|---|---|---|
| smoke | 0 | 82.1 |
| full | 0 | 76.8 |
| full | 1 | 78.4 |
| full | 2 | 119.1 |

GPU memory. `gpu_mib_peak` is the largest sample of `nvidia-smi` (the device has 143,771 MiB), `torch_gib` the
peaks of the allocator in the offline process (119,807,207,936 bytes allocated and 135,830,437,888 reserved in
every start), `arm_gb` the authors' own figures in GB of 10^9 bytes, reserved before and after the persona is
prefilled:

| Run | Start | `gpu_mib_peak` server / offline | `offline.torch_gib` allocated / reserved | `arm_gb` reserved, server / offline |
|---|---|---|---|---|
| smoke | 0 | 130,461 / 130,325 | 111.58 / 126.5 | 88.0 -> 136.0 / 87.9 -> 135.8 |
| full | 0 | 130,461 / 130,325 | 111.58 / 126.5 | 88.0 -> 136.0 / 87.9 -> 135.8 |
| full | 1 | 130,461 / 130,325 | 111.58 / 126.5 | 88.0 -> 136.0 / 87.9 -> 135.8 |
| full | 2 | 130,461 / 130,325 | 111.58 / 126.5 | 88.0 -> 136.0 / 87.9 -> 135.8 |

In every start the server held at most 119,915 MiB during the load and 84,745 MiB when it said "ready". The
client connects at once, and within 0.6 s the device held more than 130,000 MiB, where it stayed for the session.
The other fields of `arm_gb` are the same everywhere: `free_gb` 61.3, `cached_gb` 16.2, `need_gb` 51.9 in the
server.

Host memory (KiB, largest sample; server phase / offline phase) and cores:

| Run | Start | `used_kib_peak` | `anon_kib_peak` | `cached_kib_peak` | `cores` | `cores_busy` load / session / peak |
|---|---|---|---|---|---|---|
| smoke | 0 | 125,310,104 / 125,305,828 | 57,559,484 / 57,555,220 | 67,750,612 / 67,750,600 | 24 | 1.77 / 0.94 / 7.95 |
| full | 0 | 125,307,612 / 126,076,500 | 57,556,832 / 58,325,844 | 67,750,772 / 67,750,648 | 24 | 1.81 / 0.86 / 7.94 |
| full | 1 | 125,309,112 / 125,310,644 | 57,558,444 / 57,560,004 | 67,750,660 / 67,750,632 | 24 | 1.89 / 0.87 / 7.91 |
| full | 2 | 126,074,056 / 125,944,080 | 58,323,372 / 58,193,252 | 67,750,676 / 67,750,820 | 24 | 2.49 / 0.96 / 7.86 |

In GiB: 119.5 to 120.2 in use at the peak, of which 54.9 to 55.6 anonymous and 64.6 pages of files. The peak lies
in the load, before the thinker moves to the GPU. During the paced session the container held 9.6 to 9.8 GiB:
4.8 to 5.0 anonymous and 4.8 pages of files.

Frame time (ms; a frame is 80 ms). `in_out_ms` is the time from the moment the authors' client has sent the last
piece of a frame of input until it has the agent's audio of that frame, `max_queue` the largest number of input
frames that waited in the server:

| Run | Start | Session | `frames` | `reason` | `tick_ms` p50 / p90 / p99 | `rtf_p90` | `in_out_ms` p50 / p90 / p99 | `max_queue` |
|---|---|---|---|---|---|---|---|---|
| smoke | 0 | server, paced | 162 | stopped | 64.11 / 66.22 / 127.79 | 0.828 | 66.18 / 111.75 / 304.41 | 4 |
| smoke | 0 | offline | 163 | eof | 64.4 / 66.38 / 69.95 | 0.83 | n/a | n/a |
| full | 0 | server, paced | 568 | stopped | 62.86 / 66.62 / 72.69 | 0.833 | 64.43 / 69.41 / 239.46 | 3 |
| full | 0 | offline | 570 | eof | 59.25 / 60.58 / 61.79 | 0.757 | n/a | n/a |
| full | 1 | server, paced | 550 | stopped | 62.79 / 65.35 / 80.63 | 0.817 | 64.34 / 67.76 / 201.29 | 3 |
| full | 1 | offline | 551 | eof | 59.15 / 61.05 / 71.31 | 0.763 | n/a | n/a |
| full | 2 | server, paced | 592 | stopped | 68.94 / 72.31 / 77.21 | 0.904 | 71.59 / 79.92 / 455.27 | 6 |
| full | 2 | offline | 594 | eof | 63.41 / 65.85 / 70.13 | 0.823 | n/a | n/a |

p95, computed here from the frame times of `timing.json` without the first five frames (p50, p90 and p99 computed
the same way differ from the authors' by at most 0.01 ms), the largest frame time (`tick_ms.max`) and the number
of frames above 80 ms:

| Run | Start | Session | p95 ms | Largest ms | Frames above 80 ms |
|---|---|---|---|---|---|
| smoke | 0 | server, paced | 66.83 | 218.83 | 3 of 162 |
| smoke | 0 | offline | 67.06 | 94.1 | 1 of 163 |
| full | 0 | server, paced | 68.31 | 235.04 | 5 of 568 |
| full | 0 | offline | 60.99 | 80.1 | 1 of 570 |
| full | 1 | server, paced | 67.52 | 218.64 | 7 of 550 |
| full | 1 | offline | 62.18 | 86.51 | 2 of 551 |
| full | 2 | server, paced | 73.44 | 391.56 | 3 of 592 |
| full | 2 | offline | 66.91 | 94.09 | 1 of 594 |

Frames 25 to 27 of every paced session (two seconds after its start), from the server's `timing.json` and the
client's `client.json`:

| Run | Start | Frame 25 / 26 / 27 ms | Frames answered later than 400 ms | Largest `in_out_ms` | First frame without a backlog again |
|---|---|---|---|---|---|
| smoke | 0 | 153.72 / 218.83 / 107.41 | 0 | 327.32 | 44 |
| full | 0 | 124.43 / 235.04 / 102.3 | 0 | 312.87 | 42 |
| full | 1 | 113.81 / 218.64 / 96.15 | 0 | 275.1 | 39 |
| full | 2 | 391.56 / 156.47 / 71.0 | 14 (frames 26 to 39) | 483.11 | 82 |

p50 of every component of a frame (`component_p50_ms`, ms):

| Run | Start | Session | encode | thinker | talker | decode |
|---|---|---|---|---|---|---|
| smoke | 0 | server, paced | 12.8 | 31.88 | 7.55 | 11.83 |
| smoke | 0 | offline | 12.85 | 31.97 | 7.68 | 11.61 |
| full | 0 | server, paced | 12.12 | 31.72 | 7.44 | 11.42 |
| full | 0 | offline | 11.36 | 30.48 | 7.35 | 9.94 |
| full | 1 | server, paced | 12.46 | 31.35 | 7.39 | 11.44 |
| full | 1 | offline | 11.4 | 30.36 | 7.35 | 9.94 |
| full | 2 | server, paced | 13.8 | 33.16 | 7.63 | 13.83 |
| full | 2 | offline | 12.43 | 32.2 | 7.57 | 11.02 |

Bytes read and cost. `rchar_gib` is what the server got from read calls until it was ready (10.17 GB in every
start); the weights that are mapped are in `cached_kib_peak` above. USD is the seconds since the start of the
container times the list price of the request, $6.39 an hour:

| Run | Start | `rchar_gib` | `ready_usd` | `usd` |
|---|---|---|---|---|
| smoke | 0 | 9.47 | 0.3 | 0.49 |
| full | 0 | 9.47 | 0.28 | 0.56 |
| full | 1 | 9.47 | 0.29 | 0.57 |
| full | 2 | 9.47 | 0.37 | 0.74 |

The four starts are $2.36 at list price. The billed amount of the task is in `docs/reports/costs.md`.

Other facts from the runs:

- `nvidia-smi --loop-ms=500` runs under the sandbox: 363 to 512 rows in a server phase.
- From the call to the first statement of the job (`queued_s` + `body_s`) 3.9 to 6.6 s passed: no visible wait
  for the 6.9 GB of the authors' environment. Four requests for an H200 within 17 minutes waited 2.3 to 4.5 s.
- `torch.compile` worked in every start: 39 entries in the compiler's cache at "ready", no error in a log.
- The loaded server ended with status -15 on SIGTERM; 0.44 to 0.55 s passed between the end of the client and
  the start of the offline process, which holds the end of the server and the copy of its files.
- The limit of 192 GiB was never near: the largest sample is 120.2 GiB.
- The cap of a session is 2,924 frames (233.9 s), not the 3,000 that the profile asks for: `cap_limits` of
  `meta.json` names the context of the talker (2,924) as the smaller bound.
- The frame time does not grow within a session of 44 to 47.5 s: the median of the last 100 frames is between
  4.0 ms below and 1.1 ms above the median of frames 6 to 105.

## Reading

- **Cold start.** 2.7 to 3.5 minutes where spec 07 and the plan assumed about 8. 57 to 87 s pass until the
  thinker is in host memory, 10.5 to 18.0 s more until its weights are on the GPU, 64 to 73 s until the first
  compilation starts and 27 to 31 s from there to "ready". The third start of the full run was slower in every phase, most of all in
  the first (83.8 s from the start of the server to the peak of host memory, against 53.7 and 58.6 s), and it used
  513.6 CPU seconds for the load against 282.3 and 301.9. It is the one start that Modal placed at OCI; whether
  that is the cause was not measured.
- **Second load.** A load that finds the compiled code takes 76.8 to 119.1 s in the same container, about half of
  a cold start. A compiler's cache that outlives the container is therefore worth a try in M6 next to the snapshot
  of reduction 3; nothing here measures it across containers.
- **Host.** Not 64 GiB and not 192 GiB: the load holds 119.5 to 120.2 GiB for a moment, and 54.9 to 55.6 GiB of
  that is anonymous memory that the kernel cannot drop, the rest pages of the mapped weight files. The request of
  128 GiB covers the whole peak. A loaded server needs less than 10 GiB. The load kept about 8 cores busy although
  24 were usable (check 5 saw `OMP_NUM_THREADS=8` in a container with this request): the largest average over
  4.5 s is 7.86 to 7.95 in the server's load and up to 8.27 in the load of the offline process (full run, start 1),
  and single samples of 0.5 s reach 9.1 (from `rows` of `result.json`; `cores_busy` covers the server only). A
  session keeps less than one core busy. The measured host is 8 cores and 128 GiB: $6.39 an hour instead of $5.88.
- **GPU memory.** 127.4 GiB of 140.4 GiB on the device at the peak, so at least 13.0 GiB are free: that is the
  room for a larger talker. The device holds 82.8 GiB when the server is ready and reaches the peak when a session
  starts and the persona is prefilled. The authors' "about 112 GB" is none of the three measures in the unit of
  their code (10^9 bytes: 119.8 allocated, 135.8 reserved, 136.8 on the device); it matches the allocated peak in
  GiB (111.58); the authors do not say how they measured. Planning cannot use the 112: what has to fit lies
  between the allocated peak (119.8 GB, plus about 0.8 GB that the device holds outside the allocator) and the
  136.8 GB of the device, of which about 16 GB is the allocator's cache (`cached_gb` 16.2 before the prefill,
  reserved minus allocated 16.0 at the peak); reduction 1 of the plan (a card with 96 GB) has to bring at least
  the 119.8 GB below 96.
- **Candidate D in that room.** M0-13 measured the peak of candidate D at 16.2 GiB, next to 112 GiB that stand
  for the thinker: 129.2 GiB in use on the device and 10.6 GiB free (plan, section 4.5, item 6). The authors'
  engine alone holds 127.4 GiB on the device at its peak, about 15 GiB more than that stand-in, and the 16.2 GiB
  of D are more than the 13.0 GiB that are free: the 10.6 GiB of the plan do not carry over to the real engine.
  Whether D fits is not decided by these runs. D takes the place of the authors' talker (a file of 6.45 GB; its
  share of GPU memory was not measured), and 14.9 GiB of the 127.4 are the allocator's reserve (126.5 reserved
  against 111.58 allocated). "The kept files, read again for the open points" takes the peak apart.
- **Frame time.** Below a frame at the median and at p90 in every session, but 15% to 25% above the authors'
  p90 of 52.6 ms when unpaced and 24% to 37% above it at real-time pace. The gate of M6 (spec 00: p95 <= 68 ms,
  p99 < 80 ms) is met by all three unpaced sessions of the full run and by none of the three paced ones (p95
  68.31, 67.52, 73.44; p99 72.69, 80.63, 77.21). The reference engine on the reference GPU stands at that limit
  before a Japanese talker or a vocabulary mask is added. A paced frame leaves 11.1 to 17.2 ms of the 80 ms at
  the median and 7.7 to 14.7 ms at p90; the authors' talker takes 7.4 to 7.6 ms of a frame, the thinker 31.4 to
  33.2 ms, encoding 12.1 to 13.8 ms and decoding 11.4 to 13.8 ms. A talker that is slower than theirs takes the
  difference out of that margin (M0-13 measures candidate D). In the three starts of the full run the paced session
  is 3.6 to 5.5 ms slower at the median than the unpaced one of the same container; in the smoke start (10 s of
  input) there is no such difference (64.11 ms paced, 64.4 ms unpaced). The cause was not measured.
- **The stall at frame 25.** Every paced session has two to four slow frames two seconds after its start, one of
  them 219 to 392 ms long, and no unpaced session has them. The server then runs behind until frame 39 to 82; in
  the third start 14 frames were answered more than 400 ms late. The place fits the authors' check of the
  microphone, which the server starts every 25 frames and whose first run imports `scipy.signal`
  (`serving/realtime/inputcheck.py`); the offline entry point has no such check. This is a reading of their code,
  not a measured cause. It matters for M6: the relay of spec 07 never makes up lost time and closes a session at
  400 ms, of which an engine has 340 ms ("Late frames, as a relay counts them"), so a step of 392 ms uses 312 of
  those 340 ms.
- **Cost of a visit** (spec 07, with $6.39 an hour and the slowest cold start, 3.5 minutes): $1.01 for an isolated
  visit where the assumptions gave $1.37, and $0.32 for a back-to-back visit where they gave $0.29; about 99
  isolated or 310 back-to-back visits for $100.

## The kept files, read again for the open points

Added on 2026-12-04 for issue #46. Nothing ran on a GPU for this section: every number is computed from the
`meta.json`, `timing.json` and `client.json` of the eight sessions on `saplex-runs`, or is read in the authors'
code at the pinned commit. The decisions that rest on it are under "Open points".

**What the 127.4 GiB are.** The authors' engine prefills the persona again at the start of every session and
writes its memory around that step into `arm.mem_gb` of `meta.json`, in GB of 10^9 bytes (`_arm` in
`serving/realtime/engine.py`). In every server session: `reserved_gb_before` 88.0, `cached_gb` 16.2,
`reserved_gb_after` 136.0, `free_gb` 61.3, `need_gb` 51.9. With the samples of the device (84,745 MiB at "ready",
130,461 MiB in the session, 143,771 MiB in all, which is 150.75 GB; CUDA gets 150.1 GB of them:
150,123,511,808 bytes in M0-13, and here `free_gb` 61.3 next to the 88.86 GB in use at "ready"):

| Part of the peak on the device | GB | GiB | Where it comes from |
|---|---|---|---|
| Allocated when the server is ready | 71.8 | 66.9 | reserved 88.0 minus cached 16.2 |
| The allocator's cache when the server is ready | 16.2 | 15.1 | `cached_gb` |
| Transient of the prefill of the persona, 634 tokens | 48.0 | 44.7 | reserved 88.0 -> 136.0; the device rises by 45,716 MiB (47.9 GB) |
| Outside the allocator | 0.8 | 0.7 | the device minus the reserved memory |
| Sum | 136.8 | 127.4 | the largest sample of the device, 130,461 MiB |

- The transient is the authors' own constant: `PREFILL_GB_PER_TOKEN = 0.0755` times 634 tokens is 47.9 GB, and
  `need_gb` is that plus a margin of 4.0 GB. It grows with the length of the persona, not with the session.
- The cache did not serve it: the reserved memory grew by the whole transient although 16.2 GB were cached. The
  authors' check before a prefill counts the cache as usable (`free + cached >= need`: 77.5 GB against 51.9).
- On the device the peak is the state of a whole session, because the allocator keeps the blocks. As tensors it
  is a transient at the start of every session: the allocated peak of the offline process, 111.58 GiB (119.8 GB),
  is the 71.8 GB plus the 48.0 GB.
- The 71.8 GB by the sizes of the files, not measured on the GPU: 63.4 GB for the 31,719,205,488 parameters of
  the thinker in bf16, 6.45 GB for the authors' talker if it lies on the GPU as it lies in its file, and 1.9 GB
  for the two instances of the codec, the caches and the buffers of the CUDA graphs.

**Candidate D in that sum.** Our engine is the authors' runtime with our weights (spec 07, `paper_ja`): D takes
the place of their talker, the codec stays and the persona is the Japanese one. D alone reserves 16.45 GiB, which
is 17.7 GB (M0-13). With `T` for what the authors' talker holds (between 0 and about 6.45 GB) and the 0.9 GB that
lie outside the allocator at "ready", the device needs

`0.9 + (71.8 - T + 17.7) + 16.2 + 0.0755 x tokens of the persona` GB of the 150.1 GB that CUDA gets.

| Persona | Transient | `T` = 0: needed, free | `T` = 6.45: needed, free |
|---|---|---|---|
| the authors' English one, 634 tokens | 47.9 GB | 154.5 GB, 4.4 GB short | 148.0 GB, 2.1 GB free |
| `configs/persona_ja.txt`, 287 tokens as M0-12 counted it | 21.7 GB | 128.3 GB, 21.8 GB free | 121.8 GB, 28.3 GB free |

- Both rows count the 16.2 GB of the cache as lost to the prefill, as the first session of a process showed it.
  If the allocator gives the cache back when the device is full, every case has 16.2 GB more.
- The comparison "13.0 GiB free against the 16.2 GiB of D" counted the authors' talker and their long persona in
  the 127.4 GiB and D on top. Read with `T` = 0 and the cache as lost, D fits with a persona of up to about 575
  tokens.
- The third row of M0-13 (D next to 112 GiB of stand-in: 129.2 of 139.8 GiB in use) is this sum for the English
  persona without the allocator's cache: the stand-in holds what the authors' engine allocates at its peak
  (111.58 GiB).
- Derived, not measured: `T`, whether the cache is used again, D inside the authors' runtime, and the token count
  of the Japanese persona in the layout of the engine.

**Late frames, as a relay counts them.** The relay of spec 07 never makes up lost time, so what counts is the
time that steps take above 80 ms, summed over a session. A frame is whole 60 ms after its first sample is due
(four packets of 20 ms; spec 07, "Pacing", and `tests/serve/test_relay.py`), so of the relay's limit of 400 ms an
engine has 340 ms:

| Run | Start | Session | Above 80 ms, summed over frames 20 to 30 | Over the other frames | The other frames, scaled to 180 s |
|---|---|---|---|---|---|
| smoke | 0 | server, paced | 240.0 ms | 0.0 ms | 0 ms |
| full | 0 | server, paced | 226.5 ms | 4.1 ms | 17 ms |
| full | 1 | server, paced | 188.6 ms | 26.2 ms | 109 ms |
| full | 2 | server, paced | 405.5 ms | 0.0 ms | 0 ms |
| smoke | 0 | offline | 14.1 ms | 0.0 ms | 0 ms |
| full | 0 | offline | 0.1 ms | 0.0 ms | 0 ms |
| full | 1 | offline | 0.0 ms | 11.4 ms | 48 ms |
| full | 2 | offline | 14.1 ms | 0.0 ms | 0 ms |

- The stall of the paced sessions is in frames 25 to 27 of all four, whatever the recording. In those frames the
  codec and the talker are slow in turn (encoding 27.1 to 105.4 ms where it takes 12 to 14, decoding up to
  240.8 ms where it takes 11 to 14, the talker 74 to 75 ms in two sessions where it takes 7.5); the thinker's step
  stays at 32 to 37 ms in the full run (69.2 and 73.5 ms in the smoke start). That fits a second thread that holds
  the interpreter while the steps written in Python wait, as the first run of the microphone check would
  (`InputMonitor` with `every_frames=25`, whose `analyze` imports `scipy.signal`). The check is created and called
  in `serving/realtime/server.py` only; `engine.py` and `session.py`, which the offline entry point drives, do not
  call it. Still a reading.
- The four offline sessions drive the same engine without that server: their largest step is 80.1 to 94.1 ms.
- Apart from the stall every session of the full run has one step of the thinker of 51.0 to 62.9 ms where it
  takes 31 to 33: at frame 24, 40 and 28 of the paced sessions, which is the first word piece of the session, two
  frames after its first SE (`client.json`), and at frame 24, 40 and 27 of the offline sessions of the same
  recordings. It makes a frame of 80.1 to 97.5 ms. The cause was not measured.
- Without the frames 20 to 30 the authors' engine at real-time pace is late by 0 to 109 ms in 180 s, about a
  third of that budget at most, although it misses the gate of M6 at p95.

**The frame without the talker's step.** Frame time minus the talker's step, frame by frame, and the same with a
step of 14.5 ms in the talker's place (candidate D at p99, M0-13). Percentiles without the first five frames, full
run. The last columns are derived and assume that nothing else in a frame changes with the talker:

| Start | Session | Without the talker, p50 / p90 / p95 / p99 ms | With 14.5 ms, p50 / p90 / p95 / p99 ms | Frames above 80 ms | Above 80 ms outside frames 20 to 30, scaled to 180 s |
|---|---|---|---|---|---|
| 0 | server, paced | 55.40 / 59.12 / 60.69 / 65.08 | 69.90 / 73.62 / 75.19 / 79.58 | 6 of 563 | 53 ms |
| 0 | offline | 51.89 / 53.16 / 53.51 / 54.20 | 66.39 / 67.66 / 68.01 / 68.70 | 1 of 565 | 0 ms |
| 1 | server, paced | 55.40 / 57.89 / 59.98 / 73.15 | 69.90 / 72.39 / 74.48 / 87.65 | 10 of 545 | 277 ms |
| 1 | offline | 51.79 / 53.61 / 54.66 / 63.72 | 66.29 / 68.11 / 69.17 / 78.22 | 5 of 546 | 121 ms |
| 2 | server, paced | 61.28 / 64.60 / 65.74 / 69.56 | 75.78 / 79.10 / 80.24 / 84.06 | 34 of 587 | 187 ms |
| 2 | offline | 55.85 / 58.24 / 59.32 / 62.40 | 70.35 / 72.74 / 73.82 / 76.90 | 1 of 589 | 0 ms |

- At real-time pace the frame without a talker leaves 7.3, 8.0 and 2.3 ms below 68 ms at p95, where the authors'
  talker takes 7.4 to 7.6 ms, and 19.3, 20.0 and 14.3 ms below 80 ms.
- With a step of 14.5 ms the paced p95 is 74.5 to 80.2 ms and the paced p99 79.6 to 87.7 ms: no session meets
  the p95 of the gate, and one of three meets its p99. The lateness outside the stall would be 53 to 277 ms in
  180 s.
- The codec takes 23.5 to 27.6 ms of a paced frame at the median (encoding and decoding), and the authors'
  default profile runs it without CUDA graphs (`frontend.mimi_cuda_graph` is false in every `meta.json`). What
  the switch gives was not measured.

## Limits of the measurement

- Three cold starts within 20 minutes of one day, on hosts that Modal chose. The spread over days, of the queue
  and of the hosts, is not in them.
- One session per start, of 44 to 47.5 s, fed from a recording through the loopback interface: no network, no
  browser, and nothing about a session of 180 s, in which the caches of the thinker and the talker are four times
  as long.
- The sampler ran in the container during the sessions (`nvidia-smi`, two files of `/proc` and one directory
  listing every 0.5 s). What it costs a frame was not measured; a server without it may be faster.
- Memory is sampled every 0.5 s on the host and on the GPU: a shorter peak is missed. `MemTotal - MemFree` counts
  the pages of files, which the kernel can drop; the anonymous part is the floor.
- One host shape only (8 to 24 cores, 128 to 192 GiB). Whether the load gets through with less memory, and whether
  it is faster with more threads, was not tried.
- USD is seconds times the list price of the request. What Modal billed is a separate number in `costs.md`.
- The cold start begins with the container. The queue before it is reported next to it (`queued_s`), and it is
  measured with two clocks, the caller's and the container's.

## In place of the owner's impression

The owner will not talk to the demo and will not listen to the sessions ("For the owner"). In the place of an
impression stand a second recognizer on the agent's side of the six kept sessions of the full run, and the checks
that the authors' engine wrote into the kept files. **No human listened.**

Method, 2026-12-04 UTC: one Modal function without a GPU (8 cores, 24 GiB, tag `task=M0-10`, both volumes
read-only), run twice (one session, then the other five; 63 s and 298 s in the job, $0.06 billed).
Image: `debian_slim` with Python 3.12, `qwen-asr==0.0.6`, `torch==2.8.0` (which brings transformers 4.57.6). The
job hashes the files of `Qwen/Qwen3-ASR-1.7B` (revision `7278e1e70fe206f11671096ffdd38061171dd6e5`) and the
tokenizer files of the thinker against `locks/models.json`, then for every session
`M0-10/20261203T162915Z/start<k>/{offline,server}`:

- `agent.wav` (mono, 16 bits, 24 kHz) in frames of 1,920 samples; a frame sounds if its RMS is above -60 dBFS;
- the text that the thinker wrote: the tokens of `stream.json` (`sampled` where `kinds` is `content`), decoded turn
  by turn with the thinker's tokenizer, the turns joined by a space;
- the text that the recognizer hears in the whole file: float32 on the CPU, no language given,
  `max_new_tokens=512`;
- both texts in lower case, with everything but letters, digits and apostrophes turned into spaces. S, D and I
  are the substituted, missing and added words of the cheapest alignment, and the word error rate is their sum
  over the words written.

The script was a throw-away one outside the repository, like those of "Checks without a GPU". The audio stayed on
the volume; the function returned the counts and the two texts of every session, which are model output and are
not committed.

| Start | Session | Frames | Sounding | Turns with words | Words written | Words heard | S / D / I | Word error rate | Words written per second of sound |
|---|---|---|---|---|---|---|---|---|---|
| 0 | offline | 573 | 314 (54.8%) | 8 | 96 | 94 | 8 / 6 / 4 | 18.8% | 3.82 |
| 0 | server, paced | 571 | 306 (53.6%) | 9 | 97 | 101 | 3 / 3 / 7 | 13.4% | 3.96 |
| 1 | offline | 554 | 285 (51.4%) | 5 | 98 | 98 | 12 / 4 / 4 | 20.4% | 4.30 |
| 1 | server, paced | 553 | 281 (50.8%) | 5 | 91 | 91 | 8 / 3 / 3 | 15.4% | 4.05 |
| 2 | offline | 597 | 331 (55.4%) | 7 | 92 | 90 | 10 / 4 / 2 | 17.4% | 3.47 |
| 2 | server, paced | 595 | 322 (54.1%) | 5 | 94 | 99 | 3 / 1 / 6 | 10.6% | 3.65 |
| all | | 3,443 | 1,839 (53.4%) | 39 | 568 | 573 | 44 / 21 / 26 | 16.0% | 3.86 |

The recognizer names English as the language of all six files. In the `meta.json` of the eight sessions (the
smoke start included) the authors' own checks are clean: `validate_violations` 0 (the grammar of the stream),
`errors` empty, the gate of the talker's input `GREEN` with `builder_equal` true, no violation of the talker's
random-number tripwire, and no warning of the input check in a server session.

Reading (of counts and of the two texts side by side, not of sound):

- The agent's audio is English speech that says what the thinker wrote. Sentences come back word for word or
  nearly so in every session; 89% of the written words are heard in their place (503 of 568).
- The errors sit at the edges. About 18 times, in all six sessions, the recognizer hears one short word that
  the thinker did not write directly after the last word of a sentence or of a turn: the audio carries a short
  sound there (a breath, a cut syllable or an artefact of the talker; a recognizer cannot say which). Turns of one
  to five words and single interjections are heard as other words, and one place name is heard as other words in
  three of its four occurrences (start 2). The first words of a session are misheard in two of the six.
- A little more than half of the frames sound, and the agent speaks 3.5 to 4.3 written words per second of sound:
  by the count alone neither dragged nor rushed.
- The paced sessions (10.6% to 15.4%) are not worse than the unpaced ones (17.4% to 20.4%): the late frames at
  real-time pace leave no mark that this recognizer finds.

What this cannot say: how the voice sounds, whether the prosody is natural, what the short sounds at the ends
are, and whether the turn-taking feels right to a person who talks to it. Where the model takes and yields the
turn against the user's words is tabulated by M0-11 (`docs/reports/M0-11-format.md`, in preparation).

Judgement, made by the coding agent under the owner's delegation of 2026-12-04 (point 2: judge by the best
automatic evidence and say that no human listened): step 4 is closed. The demo is taken to run as a reference for
memory, speed and start-up, and its streams as material for the format diagnosis: it speaks intelligible English
in turns and its own checks are clean. The files stay on the volume for whoever wants to hear them (below).

## For the owner

Step 4 of the task was the owner's: talk to the demo for a few minutes and note the impression. The owner decided
not to (prompt of 2026-12-04): "I will not listen to the M0-10 sessions, read the M0-12 replies or talk to the live
demo: decide without my impression, and never run scripts/run_upstream.py::talk." The command was never run by
anybody, and no agent starts it: it puts a GPU on the internet. What follows stays as the warning of what it does.

Stated plainly, the command below **opens a public URL without a password for up to 20 minutes**. Whoever has the
URL can talk to the GPU while it is open. **The authors' server records the audio of every session**, the voice
of the user included, into a temporary folder inside the container; the folder is gone when the container ends,
and nothing of it reaches a volume. **It costs at most $2.55** ($2.13 if the container stays within its request
of 8 cores and 128 GiB).

Two commands, the second only if the first ended with status 0 (spec 01 "Locks": about 2.5 minutes, less than a
cent):

```
modal run scripts/fetch_models.py::verify
modal run scripts/run_upstream.py::talk --i-am-the-owner
```

- What it does: one H200 container as above loads the authors' server and opens a Modal tunnel to its port
  (`modal.forward`). The command prints `https://<name>.modal.host is open until <time> UTC`; open it in a browser,
  allow the microphone and talk. Without the flag both the command and the function refuse to start.
- What it exposes: besides the conversation itself, the files of a session (`/download/<session id>/<name>`: the
  recording of the user, of the agent and of both, and three JSON files) to anyone who has the URL and knows the
  session ID. The URL is also printed to the logs of the app in the workspace.
- What it records: see above. Nothing but the marker `M0-10/<run id>/talk` reaches a volume, and nothing is copied
  out. The rule "never record or store user audio" is about visitors; this is the owner's own voice, kept for at
  most 20 minutes, and it is for the owner to accept.
- What it costs: $0.107 a minute at list price ($0.128 if all 24 cores and 192 GiB are used), from the start of
  the container. It ends 20 minutes after the command started, whatever happens. The load took 159 to 210 s in
  the measured starts, so about 16 minutes are left for talking.
- How to stop: Ctrl-C in the terminal, or `modal app stop <app ID>` with the ID that `modal app list` shows.
  Afterwards `modal app list` must show the app stopped with 0 tasks.
- State: tested are the refusal without the flag and, in the measured runs, the server process and the wait for
  "ready". The tunnel, the server on every interface, the page in a browser and the microphone were never run.

Listening to the measured sessions was the other part of step 4 and needs nothing public. Nobody has listened;
the two commands are in the issue "[review] listening backlog", which blocks nothing. The agent's side of the three
paced sessions and of the three unpaced ones is on the volume:

```
modal volume get saplex-runs M0-10/20261203T162915Z/start<k>/server/agent.wav <a folder outside the repository>
modal volume get saplex-runs M0-10/20261203T162915Z/start<k>/offline/agent.wav <a folder outside the repository>
```

Open points, and what became of them. The owner delegated their decision to the coding agent on 2026-12-04 and can
overturn every record:

- The impression of step 4: the owner's decision, not to listen and not to talk to the demo. A recognizer stands
  in ("In place of the owner's impression"); no human listened.
- The operating mode of the demo (plan, section 15, decision 1), with a measured wait: a first visitor waits about
  3 minutes, and such a visit costs about $1. Decided: on demand, for the baseline demo and for the paper engine.
  A warm container costs as much an hour as the 6.3 isolated visits that fit into it, and its time would be in no
  lease of the ledger. The caps of spec 07 stay; the owner sets the real ones at deployment
  (`docs/decisions/0021-operating-mode.md`).
- The frame-time gate of M6 (spec 00: p95 <= 68 ms, p99 < 80 ms): the authors' own engine on the H200 meets it at
  real-time pace in none of the three sessions (p95 68.31, 67.52, 73.44 ms; p99 72.69, 80.63, 77.21 ms), before a
  Japanese talker or a vocabulary mask is added. The step of candidate D, 14.5 ms (M0-13), is about 7 ms longer
  than the 7.4 to 7.6 ms of their talker; derived and not measured, that puts a paced p90 at about 72 to 79 ms.
  Decided: the gate stays as it is, the order of the talker candidates stays, and the frame time of our own
  engine is first measured in M2-07 and judged through the relay in M6-01
  (`docs/decisions/0018-frame-time-gate.md`). The limits above apply (the authors' server, a sampler running next
  to it, sessions of 44 to 47.5 s, one day).
- The late frames two seconds into every paced session (one of 219 to 392 ms; above 80 ms they sum to 188.6 to
  405.5 ms) against the 340 ms that the relay's limit of 400 ms leaves. Decided: nothing changes in the relay. The
  offline sessions drive the same engine without the authors' server and have no such frames, and the microphone
  check that the reading points to lives in that server only. M2-07 reports the largest step of our engine and
  moves what is slow once into `open` or `start`; M6-01 measures the lateness through the relay
  (`docs/decisions/0020-late-frame.md`).
- Whether candidate D fits into GPU memory next to the real engine. M0-13 measured it next to 112 GiB that stand
  for the thinker; the authors' engine holds 127.4 GiB on the device at its peak, about 15 GiB more, with
  13.0 GiB free ("Reading" and "What remains unknown"). Decided: D stays the first
  candidate of M1-14. The peak holds the authors' talker and 48.0 GB of transient for their persona of 634 tokens;
  with D and the Japanese persona the same sum is 128.3 of 150.1 GB in its most cautious reading. The length of
  the persona becomes part of the memory budget of spec 05, and M2-07 measures the pair
  (`docs/decisions/0019-talker-d-memory.md`).

## What this changes

- Spec 07 ("Cost model"): the two rows of the H200 with assumed hosts become one measured row (8 cores, 128 GiB,
  $6.39 an hour, cold start 3.5 minutes, $1.01 per isolated visit), with the measured host and cold start below
  the table.
- Spec 08: the sentence "Host memory is unmeasured" becomes the measured host of the H200 and its price, with what
  it adds to the totals; risk R5 names the measured values. `tests/test_locks.py` checks the new hourly price.
- Spec 00 ("Key numbers"): a row with what was measured next to the authors' own figures.
- `design-plan.md`: the summary of the demo's cost, the session cap in section 4.6, the cost model of section 9.4
  (the baseline row, reduction 3 on the same host, the region prices, the frame-time question) and the host of
  section 10.2; the measured peak of GPU memory in risk R5 of the summary, and one sentence in section 4.5, item 6:
  the 10.6 GiB that M0-13 found free next to its stand-in are not the margin next to the real engine.
- Not changed: the totals and tranches of the development cost (the gate review of M0 recomputes them; the 32 to
  57 H200 hours of the plan cost $16 to $29 more at $6.39), and the gate of M6 for the frame time, which the
  reading above marks as tight and which stays (`docs/decisions/0018-frame-time-gate.md`).
- Spec 01: `saplex-runs` and `/runs` in the table of names, `saplex.cloud.upstream` in the package map, and the
  rule that a job with a GPU whose files are most of the volume may leave the hashing to its caller (decision 0009;
  a job that reads few files hashes them itself), whose cost is now stated with the measured price and cold start:
  about $0.27 and 154 s at every start.
- Added on 2026-12-04 with the decisions of the open points (`docs/decisions/0018-frame-time-gate.md` to
  `0021-operating-mode.md`): spec 05 has "Budgets next to the thinker" (what a talker may take of a frame and of
  the GPU memory, the length of the persona included); spec 07 has the operating mode (on demand) and, under
  "Engine interface", the rule that an engine does in `open` or `start` what it does slowly once; M1-14, M2-07 and
  M6-01 have the measurements that the records wait for (`tasks/tasks.json`); the plan names the records in
  sections 4.5, 9.4 and 15. No gate, cap or limit changed its value.
- `docs/reports/M0-09-models.md` left two points open that the checks close: a timeout set with `with_options`
  above the one of the decorator applies (check 4), and the authors' code loads from a read-only cache without
  writing to it (checks 2 and 3, and every GPU start).

## What remains unknown

- How Modal bills memory: by the request, or by what `MemTotal - MemFree` shows, file pages included. If the bill
  follows the request, the four starts are the $2.36 computed above.
- Whether the load gets through on a host with less than 128 GiB. 64 GiB would leave 8.4 to 9.1 GiB next to the
  anonymous memory of the load.
- Why the third start was slower, and how cold starts spread over days and hosts.
- What the authors' talker holds on the GPU, and with it whether candidate D (16.2 GiB, M0-13) fits next to the
  real thinker at the peak of the prefill. It also depends on whether the allocator's reserve (126.5 against
  111.58 GiB) can be used again; neither was tried. M2-07 measures the pair
  (`docs/decisions/0019-talker-d-memory.md`).
- The frame time of a session of 180 s, and of a server that no sampler runs next to.
- Whether the stall at frame 25 is the check of the microphone. The offline sessions, which drive the engine
  without the authors' server, do not have it ("The kept files, read again for the open points"); whether our own
  engine has it is for M2-07 and M6-01 to see (`docs/decisions/0020-late-frame.md`).
- Why the unpaced session was 3.6 to 5.5 ms faster at the median than the paced one in the three starts of the
  full run and not in the smoke start.
- Whether the link to `libcuda` that the wrapper prepares was needed: the compilation worked, and whether the link
  was made is not recorded.
- The license of the three demo recordings is not stated apart from the repository. They are used as input inside
  the container only.
- Whether the demo sounds right to a person. A recognizer hears English that says what the thinker wrote, with a
  word error rate of 16.0% that sits at the ends of turns ("In place of the owner's impression"); no human
  listened, and the sessions are in the listening backlog.
