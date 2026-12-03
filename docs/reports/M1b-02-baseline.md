# M1b-02 Baseline: LLM-jp-Moshi-v1 behind the engine interface

## Purpose

Run the Japanese baseline, LLM-jp-Moshi-v1, behind the engine interface of spec 07 and measure what the demo stack
needs to know about it: the time of one frame against the 80 ms that a frame lasts, and the memory of the GPU and of
the host, on an L4 and on an A10. The first run on a GPU is also the check of risk R10 of the plan: the model card
asks for `moshi<=0.2.2`, and this project runs the model on `moshi==0.2.13`.

This file was written before any GPU run. The tables under "Results" are empty until the runs are over.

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

Whether the reply is sensible Japanese is the owner's judgement by ear; no number here answers it.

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
`/runs/M1b-02/<run id>/result.json` (`modal volume get saplex-runs M1b-02/<run id>/result.json -`).

**A run succeeded** when the command ends with status 0 and its output has `"frames"` equal to the frames asked for
(100 in the smoke run; `12.5 * (clip.seconds + 20)`, rounded down, in a full run), `reply.sample_rate` 24000,
`reply.samples` equal to 1,920 times `frames`, and under `"gpu"` the GPU that was asked for.
`modal volume ls saplex-runs M1b-02/<run id>` then lists `attempt`, `models.json`, `reply.wav`, `result.json` and
`step_ms.json`.

**Risk R10** (the card's `moshi<=0.2.2`) is read from a full run: `reply.loud_frames` above 0 says that the reply is
not silent, and `japanese_chars` above 0 with `other_chars` near 0 says that the model writes Japanese text. A
smoke run ends 8 s after the clip begins, so it may end before the model answers.

**Expected duration and cost.** Before the first GPU run these are estimates: `verify` took 19.5 and 22.3 s in the
two runs without a GPU, loading the 15.4 GB of the language model took 6.9 s after that, and a model that keeps up
with real time needs at most 80 ms per frame.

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
  repository>`.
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

Filled after the GPU runs.

### Runs

| Run ID | GPU the job saw | Commit | Frames | Clip (file name) | SHA-256 of the clip | Clip length (s) |
|---|---|---|---|---|---|---|
| | | | | | | |

### Frame time (ms; a frame lasts 80 ms)

| GPU | Frames | Mean | Median | p90 | p99 | Max | Steps above 80 ms |
|---|---|---|---|---|---|---|---|
| L4 | | | | | | | |
| A10 | | | | | | | |

### Memory (GiB)

| GPU | Allocated, peak | Reserved, peak | In use on the device | Device total | Host, `ru_maxrss` |
|---|---|---|---|---|---|
| L4 | | | | | |
| A10 | | | | | |

### The reply

| GPU | Sample rate (Hz) | Samples | Peak | RMS | Frames above 1/32 (count, first, last) | Text tokens | Japanese / other characters |
|---|---|---|---|---|---|---|---|
| L4 | | | | | | | |
| A10 | | | | | | | |

The text the model wrote, per run:

### Seconds and cost

| Run | `verify` | `load` | `replay` | `job` | Billed USD |
|---|---|---|---|---|---|
| Smoke, L4 | | | | | |
| Full, L4 | | | | | |
| Full, A10 | | | | | |

## What this changes

Filled after the GPU runs: the row of the baseline in the cost model of spec 07 (host memory, the GPU), and risk R10.

Already in this branch: spec 07 describes the adapter and its first frame; spec 01 names the runs volume and lets a
job hash only the model it loads; spec 08 and `locks/prices.json` have the price of the A10.

## What remains unknown

- Everything a GPU decides: the frame time, the memory, and whether `with_options(gpu="A10")` gives an A10 (the
  result names the GPU the job saw).
- Whether the reply to Japanese speech is speech, and sensible Japanese: the numbers above show the first, the owner
  hears the second.
- Whether 20 s of silence are enough for the reply to end.
- Whether a second conversation on a GPU repeats the first one sample for sample. The test with the stand-ins shows
  it for the adapter on a CPU; on a GPU the random numbers are drawn inside the CUDA graphs.
- The frame time in a session. The replay runs its steps back to back; the relay runs one step per 80 ms, with the
  GPU idle in between. M1b-07 measures the session.
- What the provider bills before the function starts (the start of the container with an image of several GB).
