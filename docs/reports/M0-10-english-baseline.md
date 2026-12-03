# M0-10 English baseline: the authors' demo on one H200

Status: the code, the method and the checks without a GPU are written. **No GPU has run yet.** The tables under
"Results" are empty; the two commands under "Commands" fill them, and the same pull request then changes specs 07
and 08.

## Purpose

Run the authors' English demo unchanged, through their own entry points, and measure what the cost model needs
before any training starts: the time from the start of a container until the server is ready (three cold starts),
the peak of GPU memory, the peak of host memory, the cores it keeps busy, the time of a frame (p50, p90, p99) and
the bytes it reads. Spec 07 ("Cost model") states the cold start as "~8 min" and spec 08 says "Host memory is
unmeasured"; both figures are guesses until this report has numbers.

## Environment

- Provider: Modal, client 1.7.0, the owner's one workspace, environment `main`. App `saplex-run-upstream`, tag
  `task=M0-10`. `modal run` only: no deployment, no web endpoint. No secret is attached to any function.
- One container per start: one H200, 8 cores requested and at most 24, 128 GiB requested and at most 192 GiB,
  `retries=0`, `max_containers=1`, `single_use_containers=True`, no region, preemptible. List price
  (`locks/prices.json`, 2026-12-02): $6.39 an hour for the request, $7.66 an hour if all 24 cores and 192 GiB are
  used. Spec 08 assumes 8 cores and 64 GiB ($5.88); 128 GiB is asked for because of check 3 below.
- Image `im-uZwM3SrXCRyoskVMWKELNn`: `debian_slim` with Python 3.12 (the client refuses an image on 3.10), `git`,
  `ffmpeg`, the compiler that `debian_slim` brings (gcc 14.2.0), `uv` 0.13.12, the authors' repository at
  `a83ed751d316e8d94302dd6e8b4362f341399e91` (`locks/code.json`) in `/opt/awaken`, and their environment from
  `uv sync --locked` on a Python 3.10.22 that uv fetches: 84 packages, torch 2.8.0+cu128, 6.9 GB.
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

Run from the repository root with the extra `cloud` installed. Each command is run once, by the orchestrator, in
this order; a command is started only if the one before it ended with status 0.

```
modal run scripts/fetch_models.py::verify
modal run scripts/run_upstream.py::main
modal run scripts/run_upstream.py::main --starts 3 --seconds 0 --minutes 75
modal billing report --for today --resolution h --show-resources --tag-names task --json
```

| Command | What it is | Expected | Hard upper bound |
|---|---|---|---|
| `verify` | the volume against `locks/models.json`, one core, no GPU | about 2.5 min, less than $0.01 | 10 min, less than $0.01 |
| `main` | smoke run: one cold start, 10 s of recording 0 through both entry points | 9 to 11 min of container, about $1.0 to $1.2 | 30 min after the command starts: $3.83 |
| `main --starts 3 --seconds 0 --minutes 75` | full run: three cold starts, the whole recordings 0, 1, 2 | 30 to 36 min of container, about $3.2 to $3.8 | 75 min after the command starts: $9.58 |

- The expected times are estimates from parts, not measurements: the load on a CPU (checks 2 and 3), "a few
  minutes" of compilation in the authors' README, and two loads per start. The smoke run replaces them: its line
  holds `whole_s` and `whole_usd`, the time and price of one start with a whole recording.
- The bounds are the deadline times the price of a container that uses all 24 cores and 192 GiB. The deadline is
  absolute and is passed to every start; the provider's timeout of a start is the time left to it. Time in the
  queue for a GPU counts against the deadline and costs nothing.
- Success: exit status 0 and, for every start, a line `start <k>: function call <id>` followed by one line of JSON
  with numbers in `ready_s`, `compiling_s`, `server.tick_ms`, `offline.tick_ms` and `offline.torch_gib`.
  `modal volume ls saplex-runs M0-10/<run id>/start<k>` then shows `claimed`, `offline`, `offline.log`,
  `result.json`, `server`, `server.log`.
- Failure: the command ends with the error of the start; the last 30 lines of both logs are in its output, and
  the logs and a `result.json` with what was measured before the failure are on the volume. A run is never
  repeated with its run ID. A start that the provider preempts is lost in the same way: its second attempt meets
  the marker.
- The command has to stay alive: it starts each start after the one before it returned.

## Checks without a GPU (2026-12-03)

Six steps on Modal, all with tag `task=M0-10`; four of them are function runs, none had a GPU. Billed for the tag
so far: $0.032 (billing report read at 15:37 UTC).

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
192 GiB lets the load finish; the peak of `AnonPages` in the results says how much a later job has to ask for.

`tests/cloud/test_cloud_upstream.py` (22 tests) and `tests/test_run_upstream.py` (4 tests) cover the logic with
small programs in the place of the server, the client, the offline run, `nvidia-smi`, `ldconfig` and `ffmpeg`.

## Results

Empty until the GPU runs. One row per start; the names are the keys of the line that `main` prints.

Cold start (seconds since the start of the container):

| Run | Start | Recording | `queued_s` | `body_s` | `spawned_s` | `listening_s` | `compiling_s` | `ready_s` | `seconds` |
|---|---|---|---|---|---|---|---|---|---|
| smoke | 0 | | | | | | | | |
| full | 0 | | | | | | | | |
| full | 1 | | | | | | | | |
| full | 2 | | | | | | | | |

`offline.load_s`, the second load of a start (the duration of the offline process minus the `wall_sec` of its
session), in a container that already holds the files in its page cache and the server's compiled code in the
folder of the compiler's cache (`TORCHINDUCTOR_CACHE_DIR` is the same for both processes): a warm load in both
respects, which says nothing about the time of a first compilation:

| Run | Start | `offline.load_s` |
|---|---|---|
| smoke | 0 | |
| full | 0 | |
| full | 1 | |
| full | 2 | |

GPU memory (the authors' README states a peak of "about 112 GB" on an H200 with 141 GB):

| Run | Start | `gpu_mib_peak` server / offline | `offline.torch_gib` allocated / reserved | `arm_gb` server / offline |
|---|---|---|---|---|
| smoke | 0 | | | |
| full | 0 | | | |
| full | 1 | | | |
| full | 2 | | | |

Host memory (KiB, largest sample; server phase / offline phase) and cores:

| Run | Start | `used_kib_peak` | `anon_kib_peak` | `cached_kib_peak` | `cores` | `cores_busy` load / session / peak |
|---|---|---|---|---|---|---|
| smoke | 0 | | | | | |
| full | 0 | | | | | |
| full | 1 | | | | | |
| full | 2 | | | | | |

Frame time (ms; a frame is 80 ms):

| Run | Start | Session | `frames` | `reason` | `tick_ms` p50 / p90 / p99 | `rtf_p90` | `in_out_ms` p50 / p90 / p99 | `max_queue` |
|---|---|---|---|---|---|---|---|---|
| smoke | 0 | server, paced | | | | | | |
| smoke | 0 | offline | | | | | n/a | n/a |
| full | 0 | server, paced | | | | | | |
| full | 0 | offline | | | | | n/a | n/a |
| full | 1 | server, paced | | | | | | |
| full | 1 | offline | | | | | n/a | n/a |
| full | 2 | server, paced | | | | | | |
| full | 2 | offline | | | | | n/a | n/a |

p50 of every component of a frame (`component_p50_ms`, full run, start 0):

| Session | Component | p50 ms |
|---|---|---|
| | | |

Bytes read and cost:

| Run | Start | `rchar_gib` | `ready_usd` | `usd` (list price) | Billed USD (GPU / CPU / memory) |
|---|---|---|---|---|---|
| smoke | 0 | | | | |
| full | 0 | | | | |
| full | 1 | | | | |
| full | 2 | | | | |

What specs 07 and 08 take from these tables:

| Assumption today | Replaced by |
|---|---|
| spec 07, "Paper engine on H200 (8 cores, 64 GiB)", P = 5.88 | the cores and GiB a start needs (`cores_busy`, `anon_kib_peak`, `used_kib_peak`) and their price |
| spec 07, t_cold "~8 min", and the two columns computed from it | the median and the largest `ready_s` of the three starts of the full run |
| spec 08, "H200 $5.88" and "Host memory is unmeasured (H200 with 192 GiB: $6.90)" | the measured host and its hourly price, checked by `tests/test_locks.py` |

## For the owner

Step 4 of the task is the owner talking to the demo. No agent starts this and no agent has ever run it; only the
owner may put something on the internet. Two commands do it; the second is started only if the first ended with
status 0 (spec 01 "Locks": about 2.5 minutes, less than a cent):

```
modal run scripts/fetch_models.py::verify
modal run scripts/run_upstream.py::talk --i-am-the-owner
```

- What it does: one H200 container as above loads the authors' server and opens a Modal tunnel to its port
  (`modal.forward`). The command prints `https://<name>.modal.host is open until <time> UTC`; open it in a browser,
  allow the microphone and talk. Without the flag both the command and the function refuse to start.
- What it exposes: the URL is public and has no password. Whoever has it can talk to the GPU for as long as it
  is open, and can fetch the files of a session (`/download/<session id>/<name>`: the recording of the user, of the
  agent and of both, and three JSON files) if they know its session ID. The URL is also printed to the logs of
  the app in the workspace.
- What it records: the authors' server always records every conversation, voice included. Here it writes into a
  temporary folder inside the container, which ends with the container. Nothing but the marker
  `M0-10/<run id>/talk` reaches a volume, and nothing is copied out. The rule "never record or store user audio"
  is about visitors; this is the owner's own voice, kept for at most 20 minutes, and it is for the owner to accept.
- What it costs: $0.107 a minute at list price ($0.128 if all 24 cores and 192 GiB are used), from the start of
  the container. It ends 20 minutes after the command started, whatever happens: at most $2.55. The load takes the
  first minutes of that (`ready_s` above), so about a quarter of an hour is left for talking.
- How to stop: Ctrl-C in the terminal, or `modal app stop <app ID>` with the ID that `modal app list` shows.
  Afterwards `modal app list` must show the app stopped with 0 tasks.
- State: tested are the refusal without the flag, and, in the other entry point, the server process and the wait
  for "ready". The tunnel, the page in a browser and the microphone were never run. Run it only after the smoke
  run succeeded.

Listening to `agent.wav` of the measured sessions is the other part of step 4 and needs nothing public:
`modal volume get saplex-runs M0-10/<run id>/start0/server/agent.wav <a folder outside the repository>`.

## What this changes

- Spec 01: `saplex-runs` and `/runs` in the table of names, `saplex.cloud.upstream` in the package map, and the
  rule that a job with a GPU leaves the hashing to its caller (decision 0009).
- Specs 07 and 08: nothing yet. The table above names the three assumptions that the numbers replace.
- `docs/reports/M0-09-models.md` left two points open that the checks close: a timeout set with `with_options`
  above the one of the decorator applies (check 4), and the authors' code loads from a read-only cache without
  writing to it, as far as a CPU can take it (checks 2 and 3).

## What remains unknown

Until the smoke run:

- Whether `ldconfig -p` in a GPU container names `libcuda.so.1`. If not, the wrapper makes no link and Triton
  looks for the library by itself; whether the compilation then links is seen in `server.log`.
- Whether `nvidia-smi --loop-ms` runs under the sandbox, and how long the fetch of the 6.9 GB environment takes
  on a GPU host (it is inside `body_s`).
- The real time of the load and of the compilation, the peak of host memory with the talker and the codec, and
  whether the limit of 192 GiB is enough. If the container is stopped for memory, the start fails and its log ends
  without an error.
- How long a loaded server takes to end after SIGTERM (60 s are allowed, then it is killed).
- How long an H200 is queued for.

After the runs too:

- How Modal bills memory: by the request, or by what `MemTotal - MemFree` shows, file pages included. The billing
  report next to `used_kib_peak` and `anon_kib_peak` should tell.
- Which measure the "about 112 GB" of the authors' README is (`nvidia-smi` or the allocator), until both stand
  next to it.
- Three cold starts are a small sample, all from one day and one hour; the spread of the queue and of the image
  fetch over days is not in it.
- The license of the three demo recordings is not stated apart from the repository. They are used as input inside
  the container only.
- Whether the demo sounds right. Frame times say nothing about that; the owner listens.
