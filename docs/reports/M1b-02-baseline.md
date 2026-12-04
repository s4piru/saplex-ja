# M1b-02 Baseline: LLM-jp-Moshi-v1 behind the engine interface

## Purpose

Run the Japanese baseline, LLM-jp-Moshi-v1, behind the engine interface of spec 07 and measure what the demo stack
needs to know about it: the time of one frame against the 80 ms that a frame lasts, and the memory of the GPU and of
the host, on an L4 and on an A10. The first run on a GPU is also the check of risk R10 of the plan: the model card
asks for `moshi<=0.2.2`, and this project runs the model on `moshi==0.2.13`.

The sections up to "Checks without a GPU" were written before any GPU run and say what was planned and expected.
"Results" and everything after it were written after the three GPU runs of 2026-12-03, and "After the review" on
2026-12-04, when the owner had listened and had delegated the decisions on the open points.

**In short.** The model loads and answers under `moshi==0.2.13` on both GPUs: a reply at 24 kHz that is not silent,
with Japanese text. It uses 16.8 to 16.9 GiB of the 22.1 GiB of either GPU. A frame takes 48.1 ms on the A10 and
77.5 ms on the L4, where a frame lasts 80 ms: the L4 has no margin, and the baseline demo runs on the A10. The owner
listened to both replies and understood them but for one word, and a recognizer reads the model's text back from
the audio; risk R10 is closed for the demo stack ("After the review").

## Environment

- Provider: Modal, client 1.7.0, the owner's personal workspace, Image Builder Version 2026.10. `modal run` only:
  nothing is deployed and no function has a web endpoint.
- Image of `scripts/measure_baseline.py`: `debian_slim` with Python 3.12 and `moshi==0.2.13`, `torch==2.8.0` (the
  extra `moshi` of `pyproject.toml`, the versions of the authors' lock file). What the image resolved to on
  2026-12-03, read in a container: Python 3.12.16, torch 2.8.0 built for CUDA 12.8, sphn 0.2.1, sentencepiece 0.2.3,
  numpy 2.2.6, safetensors 0.7.0, huggingface_hub 0.36.2. Every run records the versions of torch, moshi, sphn,
  sentencepiece and numpy in its `result.json`.
- Model: `llm-jp/llm-jp-moshi-v1` at `1b5ccfae9cb4f9e981af7538c55671175236af40` on the volume `saplex-models`,
  mounted read-only at `/models`, with `HF_HOME=/models/huggingface` and `HF_HUB_OFFLINE=1`. The engine loads three
  files by path with the direct functions of `moshi` (`loaders.get_mimi`, `loaders.get_moshi_lm`,
  `sentencepiece.SentencePieceProcessor`); no code of the hub runs.
- Host of both GPUs: 4 physical cores and 16 GiB, the host of the baseline in the cost model of spec 07. No region,
  nothing non-preemptible, `retries=0`, timeout 600 s (300 s in the smoke run).
- Input: the volume `saplex-data`, mounted read-only at `/data`, with the clips of Common Voice Japanese 27.0 that
  M0-12 put below `/data/common-voice-27.0-ja/` (MP3, 32 kHz, mono).
- Output: the volume `saplex-runs`, mounted at `/runs`. A run writes below `/runs/M1b-02/<run id>/`.
- Unit prices (`locks/prices.json`, read with `modal billing rates --json` on 2026-12-03):

| Host | USD per hour | USD per second |
|---|---|---|
| L4, 4 cores, 16 GiB | 1.0572 | 0.00029367 |
| A10, 4 cores, 16 GiB | 1.3072 | 0.00036311 |

## Method

**The engine.** `saplex.serve.engines.llm_jp_moshi.LlmJpMoshiEngine`: one codec and one language model, batch size 1,
streaming entered once in `open` and reset in `start`, the sampling settings of the package (temperature 0.8 and
top-k 250 for audio, 0.7 and 25 for text). `open` ends with four warm-up frames, in which the CUDA graphs of the
package are captured. `start` seeds torch and runs the first step of the model, the one whose input the model
never reads (`docs/decisions/0011-baseline-first-frame.md`), so every `step` takes 1,920 samples and returns 1,920.

**The job** (`measure` in `scripts/measure_baseline.py`), in this order:

1. `claim` of `/runs/M1b-02/<run id>/attempt` and `check_deadline`. Modal starts a preempted input again by itself;
   the second start finds the marker and stops.
2. `saplex.locks.verify` with the seven records of `locks/models.json` that belong to the model (15,760,962,950
   bytes). The job writes these records to `models.json` of the run and stops if a file differs.
3. The clip: the first `*.mp3` below `/data/common-voice-27.0-ja/` in the order of the paths. `sphn.read` decodes it
   and resamples it to 24 kHz. The job appends 20 s of silence, in which the model answers, and writes the result as
   mono PCM16 at 24 kHz to `/tmp/in.wav` inside the container. With `--frames N` only the first N frames are written.
4. `engine.open()`.
5. `replay.replay`, the loop of `scripts/replay.py`: `start(0)`, then one `step` per frame of `in.wav`. The clock is
   `time.perf_counter()` read after `torch.cuda.synchronize()`, before and after every step. A step is the encoding
   of the frame, one step of the language model, the decoding of its codes and the copy of the audio to the host.
6. The reply goes to `reply.wav` of the run (mono PCM16 at 24 kHz), the time of every step to `step_ms.json`, the
   numbers below to `result.json`. The volume is committed and the command prints `result.json`.

**What a run records.**

- Frame time: mean, median, 90th and 99th percentile and maximum over all steps of the conversation, in ms, and how
  many steps took more than 80 ms. The warm-up frames of `open` are not among them.
- GPU memory: the peaks of `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` over the whole job, and
  what the device has in use at the end (`torch.cuda.mem_get_info()`: this includes the CUDA context).
- Host memory: `ru_maxrss` of the job's process at the end. The sandbox of Modal has no cgroup files and no `VmHWM`.
  In a container without a GPU its `ru_maxrss` was 4.16 GiB after the imports of torch and moshi and rose by
  2.00 GiB when the process filled an array of 2 GiB, so it follows what the process allocates and starts from a
  base of about 4 GiB (the libraries of torch, as it seems).
- Seconds: `verify` (with `claim`), `load` (decoding the clip and `open`), `replay`, and `job` (the function from
  its first line after the import of torch to its return).
- The reply, without listening: sample rate and number of samples of `reply.wav` read back from the file, peak and
  RMS, and the frames whose peak is above 1/32 of full scale, which is what the relay takes for speech
  (`SPEECH_PEAK`): how many, the first, the last. The last such frame shows whether 20 s of silence were enough for
  the reply to end.
- The text that the model writes with its audio: the pieces of its text tokens other than 0 and 3, joined; how many
  tokens; how many of the characters are kana, kanji or Japanese punctuation (`saplex.text.charset.ALLOWED`) and how
  many are anything else.
- The clip: its file name, its SHA-256 and its length (the smoke run needs the length to tell how many frames the
  full run has). Nothing else of it is read or recorded: no sentence, no speaker. Neither the clip nor any audio is
  committed, and `reply.wav` stays on the volume.

Whether the reply is sensible Japanese is the owner's judgement by ear; no number here answers it. What the owner
heard is under "After the review".

## Commands

```
modal run scripts/measure_baseline.py --frames 100 --minutes 5   # smoke run on an L4: load, then 100 frames (8 s)
modal run --detach scripts/measure_baseline.py                   # the clip and 20 s of silence on an L4
modal run --detach scripts/measure_baseline.py --gpu A10         # the same on an A10
```

The three commands run the same function; the smoke run differs in the number of frames and in its minutes. Each
prints `run <run id>, function call <id>` and then `result.json`. The run ID ends with the name of the GPU.
`--minutes` (10 unless given) sets the deadline of the job, counted from the start of the command, and the timeout
of the function. If the local command dies during a detached run, the job goes on and its numbers are in
`/runs/M1b-02/<run id>/result.json` (`modal volume get saplex-runs M1b-02/<run id>/result.json -`; the client
prints one line of its own after the file).

**A run succeeded** when the command ends with status 0 and its output has `"frames"` equal to the frames asked for
(100 in the smoke run; `12.5 * (clip.seconds + 20)`, rounded down, in a full run), `reply.sample_rate` 24000,
`reply.samples` equal to 1,920 times `frames`, and under `"gpu"` the GPU that was asked for.
`modal volume ls saplex-runs M1b-02/<run id>` then lists `attempt`, `models.json`, `reply.wav`, `result.json` and
`step_ms.json`.

**Risk R10** (the card's `moshi<=0.2.2`) is read from a full run: `reply.loud_frames` above 0 says that the reply is
not silent, and `japanese_chars` above 0 with `other_chars` near 0 says that the model writes Japanese text. A
smoke run ends 8 s after the clip begins, so it may end before the model answers.

**Expected duration and cost.** These were the estimates before the first GPU run (what the runs took is under
"Seconds and cost"): `verify` took 19.5 and 22.3 s in the two runs without a GPU, loading the 15.4 GB of the
language model took 6.9 s after that, and a model that keeps up with real time needs at most 80 ms per frame.

| Run | Expected job | Expected cost | Timeout | Cost at the timeout |
|---|---|---|---|---|
| Smoke, L4, 100 frames | 1 to 2 min | $0.02 to $0.04 | 300 s | $0.09 |
| Full, L4, clip + 20 s (about 320 frames for a clip of 5.5 s) | 1.5 to 3 min | $0.03 to $0.05 | 600 s | $0.18 |
| Full, A10 | 1.5 to 3 min | $0.03 to $0.07 | 600 s | $0.22 |

- From the smoke run to the full run: `seconds.job - seconds.replay` is the part that does not depend on the length;
  `seconds.replay / frames` is the cost of a frame; the full run has `12.5 * (clip.seconds + 20)` frames. Cost is
  seconds times the price per second of the host.
- The cap. The timeout ends a run: $0.09, $0.18 and $0.22 at the price of the request, $0.48 for the three runs.
  Modal bills CPU and memory above the request as used. A container may use 16 cores more than it requests: with
  all 20 cores for the whole time the three runs cost $0.15, $0.30 and $0.34. Memory has no limit; every 16 GiB above
  the request add $0.02 to a run of 600 s. A second start of the same input ends at `claim`. The task has 5 USD
  planned.
- The bill: the sum of `cost` over the rows of
  `modal billing report --for today --resolution h --show-resources --tag-names task --json` with the tag
  `{"task": "M1b-02"}` (the day is the UTC day). In the two runs without a GPU the billed seconds were those of the
  function plus 10 to 20 s.
- The reply for the owner's ear: `modal volume get saplex-runs M1b-02/<run id>/reply.wav <a folder outside the
  repository>` (the commands for the runs that were made are under "After the review").
- "CUDA driver initialization failed" on an L4 is a known fault of some L4 hosts of the provider, not a result:
  start the command again (a new command is a new run).

## Checks without a GPU (2026-12-03)

Two runs of one-off scripts outside the repository, both in the image above plus `lame` and `pytest`, timeout 600 s.

| Run | Host | What ran | Result | Command to result |
|---|---|---|---|---|
| 1 | 4 cores, 16 GiB | the pieces of the job, one by one | see below | 219 s |
| 2 | 8 cores, 64 GiB | `measure` of the script, unchanged, on the CPU: 40 frames | see below | 154 s |

Run 1:

- The image builds, and `saplex` and `replay` are importable in the container. The seven files of the snapshot are
  links on the mounted volume; the mount refuses a write (`OSError(30, 'Read-only file system')`).
- `verify` with the seven records: no line, 22.3 s (0.71 GB/s). With one SHA-256 changed: the line for that file.
- The tokenizer has 32,000 pieces; 0 to 6 are `<unk>`, `<s>`, `</s>`, `[PAD]`, `[CLS]`, `[SEP]`, `[MASK]`.
- `sphn.read` decodes an MP3 at 32 kHz made with `lame` and resamples it: 3 s of a 440 Hz tone come back as 73,728
  float32 samples at 24 kHz (a multiple of 1,024: up to 43 ms more than the file) with the tone at 440 Hz.
- The codec loads from the volume in 0.8 s and encodes and decodes four frames in streaming mode.
- `pytest -m moshi`: 7 passed in 181 s (the adapter on the code of moshi with a small random model, on Linux).
- `claim` and a commit on `saplex-runs` work; the files of the run are listed afterwards.

Run 2 called the function of the script as of commit `a269457` with these replacements only: the engine on the CPU,
the language model cast to float32, the calls of `torch.cuda` (they give 0), and two MP3 files made in the container
in the place of the data volume. Since that run the function has changed in two places that leave its numbers as
they were: the level of 1/32 is now `SPEECH_PEAK` of the relay, and the frame times, the level of the reply and the
counts of its text are computed by `stats` of `scripts/replay.py`, which has a test.

- The checkpoint loads under moshi 0.2.13 with its strict loader: 439 tensors in the model, 17 streams, 8 generated.
- The job took the file whose name sorts first, replayed 40 frames and wrote `reply.wav`: 24,000 Hz, 76,800 samples.
- The text of those 3.2 s is `はい。か`: four tokens, four Japanese characters, none other. The audio stayed below
  1/32 of full scale (peak 0.012). The input was a tone, not speech, and the model ran as float32 on a CPU, so this
  says only that the model writes Japanese text under moshi 0.2.13, not what it answers to speech.
- One step took 2.0 s on the CPU. That number says nothing about a GPU.

Billed for the two runs: $0.062 (`modal billing report`, tag `task: M1b-02`, read at 13:25 and at 15:25 UTC).

## Results

Three runs on 2026-12-03, started by the orchestrator with the three commands above from the working copy of this
branch at commit `5f9c812` (no uncommitted change; a run does not record the commit). Every number below is from
`result.json` or `step_ms.json` of the run on the volume `saplex-runs`, or from the output the command printed.

### Runs

| Run | Run ID | GPU the job saw | Frames | Exit status |
|---|---|---|---|---|
| Smoke, L4 | `20261203T163132Z-L4` | NVIDIA L4 | 100 | 0 |
| Full, L4 | `20261203T163530Z-L4` | NVIDIA L4 | 303 | 0 |
| Full, A10 | `20261203T163737Z-A10` | NVIDIA A10 | 303 | 0 |

- The clip, the same in the three runs: `common_voice_ja_20023549.mp3`, SHA-256
  `063ef7344cabbe49e9ae269de55a3a3660bff7c9075997a2e2e066d2a4b6444e`, 4.309 s after decoding (103,424 samples at
  24 kHz). With 20 s of silence that is 303 whole frames, 24.24 s.
- Versions in the three runs: torch 2.8.0, moshi 0.2.13, sphn 0.2.1, sentencepiece 0.2.3, numpy 2.2.6.
- Every run meets "A run succeeded": the frames asked for, 24,000 Hz, 1,920 samples per frame, the GPU asked for,
  and the five files in its folder. `reply.wav` has 384,044 bytes in the smoke run and 1,163,564 in the full runs:
  a header of 44 bytes and two bytes per sample.
- `with_options(gpu="A10")` gives an A10.

### Frame time (ms; a frame lasts 80 ms)

| Run | Frames | Mean | Median | p90 | p99 | Max | Steps above 80 ms |
|---|---|---|---|---|---|---|---|
| Smoke, L4 | 100 | 75.1 | 75.1 | 75.3 | 76.7 | 78.9 | 0 |
| Full, L4 | 303 | 77.5 | 77.6 | 78.0 | 78.9 | 80.2 | 1 |
| Full, A10 | 303 | 48.1 | 48.1 | 48.3 | 48.9 | 49.0 | 0 |

- From `step_ms.json`: the fastest step of the full L4 run took 76.4 ms, so every one of its 303 steps used more
  than 95 % of a frame. The step above 80 ms is frame 229 with 80.17 ms. The fastest step on the A10 took 47.8 ms.
- No drift over the 24 s: the means of 50 steps in a row lie between 77.2 and 77.8 ms on the L4 and between 48.0
  and 48.2 ms on the A10.

### Memory (GiB)

| Run | Allocated, peak | Reserved, peak | In use on the device | Device total | Host, `ru_maxrss` |
|---|---|---|---|---|---|
| Smoke, L4 | 16.23 | 16.52 | 16.82 | 22.08 | 18.94 |
| Full, L4 | 16.23 | 16.52 | 16.82 | 22.08 | 18.94 |
| Full, A10 | 16.23 | 16.52 | 16.86 | 22.08 | 18.94 |

### The reply

| Run | Sample rate (Hz) | Samples | Peak | RMS | Frames above 1/32 (count, first, last) | Text tokens | Japanese / other characters |
|---|---|---|---|---|---|---|---|
| Smoke, L4 | 24,000 | 192,000 | 0.367 | 0.042 | 27, 69, 99 | 9 | 11 / 0 |
| Full, L4 | 24,000 | 581,760 | 0.523 | 0.074 | 197, 69, 302 | 51 | 97 / 0 |
| Full, A10 | 24,000 | 581,760 | 0.531 | 0.061 | 169, 69, 302 | 55 | 92 / 3 |

The text the model wrote, per run (the model's own words, not the sentence of the clip, which nobody read):

- Smoke, L4: `はい。あの私ですね私と`
- Full, L4:
  `はい。あの私ですね私と母が小学生の時に小学校に図書館があったと思うんですけど。あのその小学校の方の職場の図書館じゃなくて多分母の職場の方の書店の出版社にあってで小学生の頃からの私の想像のとおりの`
- Full, A10:
  `はい。あの私小説を書くのにもう30年がたちましてようやくですね自分の中での勉強が整ったので。今回はお買い求めして小説書こうかと思ってるんですけどお二人は何か書いてらっしゃることはありますか?`

The three other characters of the A10 run are the digits `3` and `0` and the ASCII question mark.

### Seconds and cost

| Run | `verify` | `load` | `replay` | `job` | USD for `job` at the price of the request |
|---|---|---|---|---|---|
| Smoke, L4 | 18.0 | 22.0 | 7.6 | 47.7 | 0.014 |
| Full, L4 | 53.7 | 28.8 | 23.6 | 106.2 | 0.031 |
| Full, A10 | 18.4 | 17.8 | 14.6 | 50.8 | 0.018 |

The last column is `job` times the price per second of the host: $0.064 for the three runs. The provider billed the
seconds of the container, not those of `job`: 56.2, 119.7 and 167.3 s against 47.7, 106.2 and 50.8 s (the GPU rows
of the bill divided by the unit price), each at the 4 cores and 16 GiB of the request, $0.112 for the three runs.
In the detached A10 run the app stopped 114 s after `result.json` was written (`modal app list` and the times of
the files on the volume): its container was still listed after the command had returned, and the app was then
stopped by hand with `modal app stop`. The memory rows are 16.0 GiB for every billed second: the `ru_maxrss` of 18.94 GiB was
not billed above the request. The rows were read with the command under "Commands" at 17:00 UTC, after the hour of
the runs had closed; the billed amount of the task is in `docs/reports/costs.md`.

### The smoke run and its extrapolation

By the rule under "Commands" the smoke run gave a fixed part of 40.1 s (`job` less `replay`) and 0.0759 s per frame.
The clip of 4.309 s makes 303 frames, so the full run on the L4 was expected to take 40.1 + 303 x 0.0759 = 63.1 s
and to cost $0.019. That is far below the planned 5 USD, so the full runs were started.

The full run on the L4 took 106.2 s and $0.031, 1.7 times the estimate:

| Part | Expected from the smoke run (s) | Full run on the L4 (s) |
|---|---|---|
| `verify` | 18.0 | 53.7 |
| `load` | 22.0 | 28.8 |
| `replay` | 23.0 | 23.6 |
| `job` | 63.1 | 106.2 |

- The part that grows with the length was right to 2.4 %: 0.0778 s per frame against 0.0759 s.
- The fixed part was not. Hashing the 15.8 GB took three times as long (0.29 GB/s against 0.87 GB/s in the smoke
  run and 0.86 GB/s on the A10), and loading took 6.8 s longer. Both read the model files from the volume, and how
  fast a container reads them was not the same from one container to the next.
- For later jobs: a smoke run fixes the cost per frame or per step, but the time to read the weights from the
  volume has to be taken with a factor of about 3.
- Against the estimates made before the first GPU run (table under "Commands"): the smoke run took 47.7 s, less
  than the 1 to 2 minutes expected; the full runs took 1.8 and 0.8 minutes, where 1.5 to 3 were expected.

## Reading the numbers

**The L4 has no margin against the frame; the A10 has 40 %.** The plan names "L4 or A10, 24 GB" for the baseline
and computes its cost on the L4.

- On the L4 a step takes 77.5 ms of the 80 ms on average (97 %), and 2.4 ms are left at the median. The smoke run,
  in another container, was at 75.1 ms: two containers of the same GPU class are 2.4 ms (3.2 %) apart, about as much
  as the whole margin of the slower one.
- The measured step is the engine alone. In a session the relay also converts and sends the packets of every frame,
  and `engine.step` runs on its event loop (`docs/decisions/0006-relay-pacing.md`), which the L4 would hold for
  97 % of the time. The relay never makes up lost time: if a frame took 81 ms in all, the session would be 400 ms
  behind after 400 frames, that is after 32 s, and end as `stale` (arithmetic from the rule, not a measurement).
- On the A10 a step takes 48.1 ms (60 % of a frame), the slowest of 303 took 49.0 ms, and 31.9 ms are left at the
  median. The A10 host costs 1.24 times the L4 host per hour and steps 1.61 times as fast.
- So the memory of both GPUs fits and only the A10 keeps up with room to spare. The baseline demo runs on the A10
  (`docs/decisions/0014-baseline-demo-gpu.md`).

**Memory: the plan's "runs in 24 GB" holds.**

- GPU: 16.8 GiB (L4) and 16.9 GiB (A10) are in use on the device at the end, of 22.1 GiB; 5.3 and 5.2 GiB stay
  free. The peak of what torch allocated is 16.23 GiB, 1.55 GiB more than the two weight files (14.32 GiB and
  0.36 GiB). A GPU with 16 GB is too small.
- Host: `ru_maxrss` is 18.94 GiB in the three runs, above the 16 GiB that the function requests (on Modal a request
  is not a limit; no run was stopped). It is the base of 4.16 GiB found in the check without a GPU plus the two
  weight files, 18.84 GiB, to within about 0.1 GiB. This suggests that the weights pass through the memory of the
  process on their way to the GPU and that the peak is reached while loading. What the process holds during the
  conversation was not recorded.
- At the unit price, 4 GiB above the request are $0.03 an hour, about 3 % of the hourly price of the host.

**Risk R10 (the card's `moshi<=0.2.2`): no sign of a mismatch under `moshi==0.2.13`.**

- The checkpoint loads with the strict loader (check without a GPU). On both GPUs the reply has 24,000 Hz and one
  frame per frame of input, it is not silent (peak 0.52 and 0.53 of full scale; 197 and 169 frames above the speech
  level of the relay), and the text is Japanese: 97 of 97 characters on the L4, 92 of 95 on the A10.
- The reply stays below the speech level while the clip speaks and for 1.21 s after it: the clip ends at 4.31 s and
  the first loud frame is frame 69, at 5.52 s, in all three runs.
- What this does not show: that the audio is intelligible Japanese, that it says the text, or that it is a fitting
  answer. A wrong version could still leave a reply that has the right level and sounds wrong. The owner listened
  afterwards and a recognizer read the replies; the risk is closed for the demo stack ("After the review").

**The reply did not end.** The full runs were to give the model "enough silence for the reply to end". In both, the
last loud frame is the last frame of the run (302), and 84 % (L4) and 72 % (A10) of the frames from frame 69 on are
above the speech level. The text of the L4 run ends without a full stop. So 20 s of silence were not enough, and
these runs do not say how long the model goes on when the user says nothing. In a session the relay ends the
conversation after 45 s without user speech.

**The seed.** The text of the smoke run is the beginning of the text of the full run on the L4, and the first loud
frame is the same: the same seed and input gave the same first 9 text tokens in two containers with an L4. On the
A10 the text is the same for six characters (`はい。あの私`) and then differs. So a seed does not carry a
conversation from one GPU class to another. Whether it repeats sample for sample on one class was not measured.

**Start-up, as far as this job saw it.** `load` (decoding the clip, the weights to the GPU, the first step and four
warm-up frames) took 17.8 to 28.8 s. The times of the files on the volume put the first line of the function 10 s
(L4) and 6 s (A10) after the start of the command in the full runs, and 167 s in the smoke run, the first use of
the image. The cost model assumes a cold start of about 2 minutes for the baseline; once the image was in place,
the wait plus `load` came to 24 s (A10) and 39 s (L4), and to 42 s and 93 s with the hashing (`verify`) that spec 01
asks of a job that loads a model: less than the assumed 2 minutes in both full runs. These numbers are not a
measurement of the cold start of the deployed worker, which M1b-05 makes.

## What this changes

The measurement changes these statements of the specs and of the plan; they are corrected in this branch:

- Spec 07, cost model: a row for the baseline on the A10 ($1.31 an hour, $0.17 for an isolated visit, about 570
  isolated or 1,500 back-to-back visits for $100) before the row of the L4, and under the table what was measured:
  the frame times, the memory, and that the cold start of the baseline is still an assumption until M1b-05.
- Spec 08: the risk R10 enters the table of top risks with its first signal (this report) and its state; the line
  of hourly prices points here for the comparison of the two GPUs.
- Spec 01: hashing the files of the model took 18 to 54 s, not "about 20 s".
- `design-plan.md`: the summary, the worker in the diagram of 9.1, a row for the A10 in the cost table of 9.4, the
  row of the demo stack in 10.1 and the row of R10 name what was measured. Nothing else of the plan was changed.
- Earlier in this branch: spec 07 describes the adapter and its first frame; spec 01 names the runs volume and lets
  a job hash only the model it loads; spec 08 and `locks/prices.json` have the price of the A10.

Not changed, for the tasks that own them:

- The spending table of the plan counts 20 hours of demo development on the L4. On the A10 the same hours cost
  $5 more.
- `docs/decisions/0006-relay-pacing.md` says that the bound of 400 ms or the pacing rule has to change if a real
  engine overruns. On the A10 no step came near 80 ms; M1b-07 measures the session.

## Limits of the measurement

- One clip and one conversation of 24.2 s per run; one container per run, two with an L4. A session lasts up to
  180 s (2,250 frames), and nothing here says how the frame time behaves after the first 303 frames.
- The steps run back to back. In a session the GPU is idle between two steps, and the relay shares the process.
- The spread between hosts of one GPU class is known from two containers only (3.2 % on the L4).
- `ru_maxrss` in the sandbox starts from a base of about 4 GiB and counts what the process maps; it is a
  high-water mark of the whole job, not the memory of the conversation.
- The frame time is that of the adapter as it is: the sampling settings of the package, batch size 1, no change to
  how `moshi` compiles its graphs.
- Nobody had listened when the sections above were written: level, length and text were all that was checked of
  the reply. What the owner heard since, and what a recognizer reads, is under "After the review".

## After the review (2026-12-04)

The open points of this report went to the owner as issue #41. This section has what came back.

### Owner's listening note

The owner listened to the replies of the two full runs and wrote:

> the L4 reply is fine; the A10 reply mispronounces 「図書館」; everything else sounded fine.

- The issue asked whether each reply is Japanese speech that can be understood and says the text quoted under
  "The reply". By the note both are, and one word of one reply is said wrongly.
- The word 図書館 is in the text of the L4 run, twice, and nowhere in the text of the A10 run ("The reply"). The
  recognizer below writes another word at both places of the L4 reply, and the reply of the A10 run has no place
  for the word: its text and its transcript agree over its whole length but for the words listed below. So the
  mispronounced word is most likely in the reply of the L4 run, and the note names the other file. Nobody has
  confirmed this by ear.
- The two replies are two samples of one model. Both runs hashed the same seven files and gave the engine the same
  clip and the seed 0. The engine draws every text token and every audio code at random (temperature 0.7 and 0.8),
  so the first draw that falls differently changes everything after it; on the A10 that happens after six
  characters ("The seed"). The runs do not say whether the A10 draws other random numbers or computes
  probabilities that differ in their last bits. One word in one sample says that the model can misread a word. It
  does not compare the two GPUs, which ran the same files with the same code. It is not the sign of a wrong
  version of the package either: the package computes every frame of a reply, and the rest of both replies was
  understood.

### Recognizer check (no GPU; no human listened for it)

A recognizer read the two replies, to check what the note leaves open: whether the audio says the text that the
model wrote. One run on Modal of a one-off script outside the repository (app `saplex-m1b-02-asr-check`, 8 cores,
24 GiB, no GPU; 125.5 s in the job, $0.03 billed):

- `Qwen/Qwen3-ASR-1.7B` at `7278e1e70fe206f11671096ffdd38061171dd6e5` from the model volume, offline and by path,
  after `verify` of its 12 files; `qwen-asr` 0.0.6, transformers 4.57.6, torch 2.8.0, float32 on the CPU.
- Each `reply.wav` whole (24.24 s), read from the runs volume, once with the language left open and once with
  Japanese given. The recognizer never sees the text of the model. Both passes named Japanese and wrote the same
  text, in 23 to 30 s a pass.
- What it wrote is on the runs volume, `M1b-02/asr-20261204T015802Z/asr.json`. No audio left the volume.

| Run | Character error rate | Kana error rate |
|---|---|---|
| Full, L4 | 0.21 (20 of 95) | 0.12 (17 of 144) |
| Full, A10 | 0.15 (14 of 92) | 0.15 (17 of 112) |

The reference is the text of the model ("The reply") and the hypothesis is the transcript, compared by
`saplex.text.cer.cer`; the kana rate compares what `saplex.text.kana.to_kana` makes of the two. The transcripts:

- Full, L4:
  `あの私ですね。私ともは小学生の時に小学校に食パンがあったと思うんですけど、あのその小学校の方の食玩の食パンじゃなくて、多分母の職場の方の商店の食パンじゃにあってで小学生の頃からの私の想像の通りの`
- Full, A10:
  `あの私小説を書くのにもう30年が経ちましてようやくですね自分の中での勉強がつまったので今回はお買い求めして小説書こうと思っているんですけどマスコニーは何か書いていらっしゃることありますか。`

Where a transcript differs from the text (text, then transcript):

- Both: the `はい` at the start is not in the transcript.
- L4: `図書館` and `食パン` (both times), `母が` and `もは`, `職場` and `食玩` (the first of the two), `書店` and `商店`,
  `出版社に` and `食パンじゃに`. `とおり` and `通り` are one reading.
- A10: `整った` and `つまった`, `お二人` and `マスコニー`, `書こうかと` and `書こうと`, `思ってる` and `思っている`,
  `書いてらっしゃることは` and `書いていらっしゃること`. `たちまして` and `経ちまして` are one reading. Of the 17
  kana, 3 are the tagger reading the same written `私小説` in two ways.

Reading:

- From the audio alone the recognizer writes back four of five characters of the text on the L4 and more on the
  A10, in the order of the text and up to its last word. The replies are Japanese speech that can be understood,
  and they say the text that the model wrote with them.
- The differences are single words, most of them close in sound. A recognizer cannot tell whether the voice or the
  recognizer is wrong at such a place; for 図書館 the owner's ear and the recognizer agree.
- Length against duration: the text of the L4 run has 132 morae for 15.8 s above the speech level (8.4 a second),
  that of the A10 run 110 morae, with `30` read as さんじゅう, for 13.5 s (8.1 a second).
- This is not a listening test. A recognizer has a language model of its own, which can repair a word or break
  one, and nobody compared the transcripts with the audio.

### The three open points and what was decided

The owner delegated the three decisions to the coding agent on 2026-12-04. Each record says how to undo it.

1. **Risk R10 is closed for the demo stack, and the baseline stays on `moshi==0.2.13`**
   (`docs/decisions/0013-baseline-moshi-version.md`; decided by the coding agent under the owner's delegation of
   2026-12-04). The model loads, the owner understood both replies, and a recognizer reads the model's text back
   from the audio. The model card names its `moshi<=0.2.2` once, in the installation line for `moshi.server`, and
   gives no reason. A small loss of quality against 0.2.2 is not excluded by this; M3-04 compares the two versions
   before it reports a score of the baseline. To hear the replies, in a folder outside the repository, with the
   Modal client of the project's environment:

   ```
   mkdir -p ~/saplex-listen/L4 ~/saplex-listen/A10 ~/saplex-listen/input
   modal volume get saplex-runs M1b-02/20261203T163530Z-L4/reply.wav ~/saplex-listen/L4
   modal volume get saplex-runs M1b-02/20261203T163737Z-A10/reply.wav ~/saplex-listen/A10
   modal volume get saplex-data common-voice-27.0-ja/clips/common_voice_ja_20023549.mp3 ~/saplex-listen/input
   ```

   Each `reply.wav` is 24.24 s of the model alone (mono, 24 kHz): by its level it is quiet for the first 5.5 s,
   while the clip of 4.3 s plays on the other side, and then loud to the end. The third file is the clip the model
   heard. The files are not to be committed, and the clip is not to be passed on.
2. **The baseline demo runs on the A10** (`docs/decisions/0014-baseline-demo-gpu.md`), at $1.31 an hour against
   $1.06 and about 570 isolated visits for $100 against about 700. The L4 is not tried in a session first: it
   leaves the relay 2.5 ms of a frame, and a session that falls behind ends as `stale`.
3. **No run with 60 s of silence now** (same record). The relay ends a session after 45 s without user speech and
   at its cap of 180 s whatever the model does, so nothing waits for the result, and the sessions of M1b-07 show
   how the model behaves when a person stays silent. Such a run (the constant `SILENCE` of the script) would be
   803 frames on the A10, about $0.03 for `job` at the price of the request; the bill of the A10 run above was about
   3.3 times its figure for `job` ($0.061 against $0.018).

## What remains unknown

- Which of the two replies has the mispronounced 図書館, by ear, and how often the model misreads a word: one
  conversation per GPU was heard.
- Whether the model sounds the same under the `moshi<=0.2.2` of its card (M3-04 compares).
- Whether and when the model stops speaking when the user stays silent (left to the sessions of M1b-07).
- Whether a second conversation on a GPU repeats the first one sample for sample. The test with the stand-ins shows
  it for the adapter on a CPU; on a GPU the random numbers are drawn inside the CUDA graphs, and the runs show only
  that the first 9 text tokens repeat on an L4.
- The frame time in a session, and over 180 s. The replay runs its steps back to back; the relay runs one step per
  80 ms, with the GPU idle in between. M1b-07 measures the session.
- The host memory during the conversation.
- The cold start of the deployed worker, and what the provider bills before the function starts (M1b-05).
