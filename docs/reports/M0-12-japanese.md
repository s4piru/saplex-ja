# M0-12 Japanese behavior of the frozen model

## Purpose

Measure how well the frozen thinker of Qwen3-Omni hears and writes Japanese before anything is trained: the
character error rate of its transcripts of real Japanese speech, the characters of its replies under the Japanese
persona, and what the content mask of design-plan 4.4 does to answers that need a proper name or a number. The
second and third measurement decide the default of `content_mask`.

State of this report: the four commands under "Commands" were run on 2026-12-03, and the sections "Smoke run"
and "Results" are what the two probes wrote. The points that the first version left to the owner were decided on
2026-12-04 by the coding agent under the owner's delegation ("Open points and their decisions"). The replies were
read by the coding agent and by no native speaker ("Naturalness of the replies").

| Measurement | Result of the full run |
|---|---|
| Step 1, character error rate through the original audio encoder | 20.52% on 200 clips (855 of 4,166 characters); 87 clips without an error. Without the seven clips that are too short for their sentence: 15.89% on 193 clips (613 of 3,858), the reference of stage 1a |
| Step 2, replies with a disallowed character, mask off | 46 of 200 (23.0%); 23 of them have only line breaks and blanks |
| Step 2, replies with Chinese text | 4 of 200 (2.0%); the persona is revised above 5% |
| Step 3, answers with a disallowed character | 13 of 50 without the mask, 0 of 50 with it; 13 answers differ, and 6 of these lose or change the name or number |
| Step 4, default of `content_mask` | on: 59 of 250 replies without the mask (23.6%), against 2% |

## Environment

- Thinker: `Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`, 25 files with
  70,530,595,574 bytes on the volume `saplex-models`, pinned by their SHA-256 in `locks/models.json`. The job
  mounts the volume read-only with `HF_HOME=/models/huggingface` and `HF_HUB_OFFLINE=1`, loads only the class
  `Qwen3OmniMoeThinkerForConditionalGeneration` in bf16 and moves it to the GPU. The checkpoint also has Qwen's
  own talker and its vocoder; their keys are the only ones that may stay unused.
- Tokenizer of that snapshot: 151,676 ids; `<|im_end|>` 151,645, `<|endoftext|>` 151,643, `<|audio_pad|>`
  151,675. The embedding table and the LM head have 152,064 rows (`config.json`; the job compares the loaded
  head). Feature extractor: `WhisperFeatureExtractor` with the settings of the snapshot (16 kHz, 128 mel bins,
  100 frames a second).
- Speech: Common Voice 27.0 Japanese from the Mozilla Data Collective, dataset `cmu5xbhnf00fmnq07z9p3aa70`,
  release `cv-corpus-27.0-2026-09-11`, one archive of 15,417,014,005 bytes with the SHA-256
  `dba2e11b7b1365360a5f1f31a97cd83410760b9071734c0376d896428c299882`. 200 clips of its test split:
  the rows of `test.tsv` in the order of `sha256("M0-12:" + path)`, the first row of every speaker, the first 200
  of these. So no speaker has two clips.
- Text: `configs/persona_ja.txt` as it was at commit `73445e6` (the draft of design-plan Appendix A, 287 tokens,
  SHA-256 `6c2de0e2...`; it wrote `AI` in Latin letters, and the file was reworded after the probe, see "Open
  points and their decisions"),
  `tests/fixtures/probe_ja_messages.txt` (200 user messages, ten themes of twenty) and
  `tests/fixtures/probe_ja_questions.txt` (50 questions whose answers need a proper name or a number). The
  messages were written for this task and have only characters of the allowed set, as speech has no letters or
  digits.
- Image of `scripts/probe_japanese.py`: Debian slim, Python 3.12, `torch==2.8.0` (CUDA 12.8),
  `transformers==5.12.1`, `huggingface_hub==1.14.0`, `tokenizers==0.22.2`, `safetensors==0.7.0`,
  `soundfile==0.14.0`, `soxr==1.2.0` (the extra `thinker` of `pyproject.toml`). Modal client 1.7.0.
- Hosts and their prices by `locks/prices.json`. No region, no retries, nothing non-preemptible.

  | Job | Host | USD an hour |
  |---|---|---|
  | `probe_job` | one H200, 8 cores, 96 GiB | 6.14 |
  | `download_job` | 2 cores, 4 GiB | 0.13 |
  | `check_job` | 4 cores, 8 GiB | 0.25 |

  96 GiB of host memory were requested, because the 59 GiB of weights pass through the host on their way to the
  GPU and spec 08 had no measured number. Both probes peaked at 119.9 GiB, above the request ("Time, cost and
  memory").
- Volumes: `saplex-models` at `/models` (read-only), `saplex-data` at `/data` (the clips and their sentences,
  below `/data/common-voice-27.0-ja/`; written by the download only), `saplex-runs` at `/runs` (the attempt marker
  and the outputs of a probe, below `/runs/M0-12/<run id>/`).

## Method

All of it is `saplex.cloud.japanese.run`; `scripts/probe_japanese.py` only defines the jobs. The smoke run is the
full run with fewer rows: 32 clips, 32 messages and 32 questions, taken at equal distances from the lists.

**Before the thinker is loaded.** The job takes its attempt marker and reads the deadline. It reads every clip,
compares its SHA-256 with the manifest and decodes it (`soundfile`, mono, `soxr` to 16 kHz), so a clip that cannot
be read ends the job before the expensive part. It hashes the 25 files of the thinker against `locks/models.json`.
It counts the tokens of `vocab.json` again and stops unless the counts are those of `saplex.text.mask.CENSUS`.
It reads the deadline again before the load.

**Writing.** Every text is written greedily (`do_sample=False`), with at most 128 new tokens, ended by
`<|im_end|>`, without a repetition penalty. This is how the model card evaluates the model, and it keeps
sampling out of the comparison of the mask on the same prompts. A reply still depends on the batch it is written
in ("A reply depends on its batch"). The sampling of the design plan (temperature and the rules against
repetition) belongs to the streaming engine of later tasks and is not measured here. Prompts are padded on the
left. The first 8 rows of a step form one batch; the GPU memory this
batch needed sets the size of the later batches (as many rows as fit into 80% of the free memory, at most 32).
The deadline is read before every batch.

**Step 1, hearing.** The prompt is the one of the model card for speech recognition, without a system message:
the audio, then "Transcribe the Japanese audio into text.". The clips are sorted by their length, the longest
first. The number of audio placeholders of a clip follows from its mel frames by the formula of the library. The
model writes its audio vectors over the placeholders in their order and compares no count, so the job does: every
prompt must have the count of its clip, and the audio encoder must return as many vectors as the batch has
placeholders. The clips of the first batch are transcribed a second time, each alone; the table counts how many
transcripts stay the same. Character error rate (`saplex.text.cer`): both texts in NFKC and lower case, without
marks, symbols, punctuation, blanks, control and format characters; the edit distances of all clips summed, over
the summed length of the references. Kanji variants and the spelling of numbers are not folded, so "3" for
「三」 is an error; the table counts the transcripts and the references that have a digit.

**Step 2, writing.** The prompt is what the chat template of the model makes of the persona as the system message
and one user message. The mask is off. Counted per reply (`saplex.text.charset`): a disallowed character (any
character outside JIS X 0208 kanji, kana, ー, 々 and 、。！？・…〜「」), its classes (`space`, `digit`, `latin`, `han` for
an ideograph outside JIS X 0208, `other`), and `kanji_only` for a reply that has kanji and no kana. "Chinese
text" is `han` or `kanji_only`. Also counted: replies whose only disallowed characters are blanks, replies whose
bytes are not valid UTF-8 (a reply cut inside a character), empty replies, and replies cut at 128 tokens. A
character left unfinished, or any other invalid byte sequence, is counted as an invalid byte sequence and not as a
disallowed character.

**Step 3, names and numbers.** The 50 questions are answered twice with the same prompt, without the mask and
with it. The mask is a logits processor over `saplex.text.mask.allowed_ids`: after each token it reads the bytes
the reply has written, and allows only tokens that continue with allowed characters, or that continue or end the
character the reply has left open. It never leaves a row without a token. The job stops with an error, after it
saved everything, if a reply written with the mask has a disallowed character. Invalid byte sequences are counted
for each side, as design-plan 4.4 asks. Whether the name or the number of an answer is still right with the mask
on cannot be counted by a program: `questions.json` has both replies to every question for that reading.

**Decision.** `saplex.text.charset.content_mask_default` over the 250 replies written without the mask (200 of
step 2 and 50 of step 3): `off` if at most 2% of them have a disallowed character, otherwise `on`.

**What a probe leaves on the volume `saplex-runs`**, below `M0-12/<run id>/`, written after each step:
`result.json` (the numbers; what `render` turns into the tables below), `transcripts.json` (clip, edit distance,
transcript), `replies.json` (user message, reply) and `questions.json` (question, reply without and with the
mask). Fetch one with `modal volume get saplex-runs M0-12/<run id>/replies.json <directory>`. The transcripts of
clips stay there and are not quoted in the repository.

Checked once on a development machine, with the tokenizer and the configuration files of the pinned snapshot
(their SHA-256 are those of the lock) and a thinker of 19.8 million random parameters built from that
configuration:

- The two prompts built by hand are the strings that `apply_chat_template` returns with the template of the
  snapshot.
- The decoding by `saplex.text.mask.reply_bytes` equals `tokenizer.decode` on 2,000 random rows of ids.
- The formula for the placeholders gives the number of vectors that `get_audio_features` returns, for clips of
  50, 100, 248, 249, 250, 299, 300 and 500 mel frames (7, 13, 32, 33, 33, 39, 39, 65).
- A batch with left padding writes the same ids as its rows one by one.
- A checkpoint whose keys carry the prefix `thinker.` next to keys of `talker.` and `code2wav.` loads into the
  thinker class with no missing key.

## Commands

In this order, each from the root of the checkout, as the orchestrator ran them on 2026-12-03. `check` and
`download` ran at commit `4c6911f`, the last one that changes what the jobs run. The download wrote the manifest
of the clips, which is commit `73445e6`, and both probes ran at that commit.

```
pip install -e ".[cloud]"
modal run scripts/probe_japanese.py::check
modal run --detach scripts/probe_japanese.py::download
modal run --detach scripts/probe_japanese.py::probe
modal run --detach scripts/probe_japanese.py::probe --full --minutes 20
```

| Command | Deadline and timeout | At most, at the price of the request | Measured | Outcome |
|---|---|---|---|---|
| `check` | 10 min | $0.04 | job 34 s, app 49 s | status 0; the tables were printed with 12 rows per step and 0 replies with a disallowed character in the column "Step 3, mask on" |
| `download` | 60 min (`--minutes`) | $0.13 | run `20261203T162522Z`: 15,417,014,005 bytes read in 142 s over one connection, app 333 s | status 0; `docs/reports/M0-12-clips.json` has 200 clips with 961.1 s of audio; `test.tsv` has 9,020 rows of 2,303 speakers |
| `probe` | 20 min (`--minutes`) | $2.05 | run `20261203T163123Z`: job 162 s, app 180 s | status 0; it wrote the section "Smoke run", 32 rows per step; its last line gives 248 s and $0.42 for the full run |
| `probe --full --minutes 20` | 20 min | $2.05 | run `20261203T163526Z`: job 248 s, app 264 s | status 0; it wrote the section "Results" with 200, 200 and 50 rows and the default of `content_mask` |

"Job" is the time that the job measured itself, from its first line to its last. "App" is the time between the
creation and the stop of the Modal app (`modal app list`); it also holds the upload of the code and the start of
the container. After the runs `modal app list` shows no app of this task running.

- **The bound.** `--minutes` is the absolute deadline, counted from the start of the command, and the timeout of
  the function. The four bounds as run sum to $4.26 before rounding, of the 15 USD planned (the full run was
  planned with 45 minutes, $4.60; the smoke run gave 248 s, so it got 20). A container may use up to 16 cores
  more than it requested and is billed for them: at that price the bounds are $0.17, $0.88, $2.30 and $2.30,
  together $5.65. Memory above the request is billed as used.
- **One attempt.** A download and a probe take a marker before any paid work (`/data/common-voice-27.0-ja/runs/`
  and `/runs/M0-12/<run id>/attempt`). If Modal starts a preempted job again, the second start ends at the marker
  within seconds. Such a run is lost and the command has to be given again; for the download this spends a
  second of the seven downloads a day.
- **The download is made once.** The command refuses to start while `docs/reports/M0-12-clips.json` exists.
  `probe` refuses to start without that file. Commit the manifest before the first probe.
- **If the local command loses its job** (a closed laptop): both commands print `run <run id>, function call
  <id>` first, and the result stays with Modal for 7 days:
  `python -c "import json, modal; print(json.dumps(modal.FunctionCall.from_id('<id>').get(), indent=1))"` prints
  the manifest of a download; for a probe it prints the dictionary that is also in `result.json` on the volume.
- **Read the smoke run before the full run**: the last line of its section, the batch size, the GPU memory at
  the peak and the host memory. A smoke run writes 8 and then at most 24 rows per step, so its largest batch and
  its GPU peak belong to 24 rows, while the full run writes batches of up to 32. The full run is started only if
  that line stays below its deadline with room to spare.
- A smoke run and the full run have their own run IDs, so the outputs of both stay on the volume.

## Checks without a GPU

Six runs on Modal, 2026-12-03, all without a GPU, none longer than 80 s. The first five were made while the
code was written, the sixth by the orchestrator before the download:

| Run | Command | Result | Time of the command |
|---|---|---|---|
| 1 | `modal run scripts/probe_japanese.py::check` | both images were built and the job ran; the command then failed on this machine, in the code that reads `locks/prices.json` (fixed; a probe now reads the prices and the report before it starts its job) | 80 s |
| 2 | the same | status 0; the job took 13 s | 25 s |
| 3 | a function with `timeout=20`, called with `with_options(timeout=75)`, that sleeps 45 s | it returned after 48 s: the timeout of the call replaces the shorter one of the decorator, as `--minutes 45` needs | 51 s |
| 4 | a function with `timeout=120`, called with `with_options(timeout=25)`, that sleeps 60 s | `FunctionTimeoutError` after 28 s: the timeout of the call ends the job | 32 s |
| 5 | `modal run scripts/probe_japanese.py::check` again, before the review of the code | status 0; the job took 32 s; every count of the tables is that of run 2 | 49 s |
| 6 | the same at `4c6911f`, the last commit that changes what the jobs run | status 0; the job took 34 s; 12 rows per step | 49 s |

What runs 2, 5 and 6 show, with a thinker of random weights and 12 clips of noise (MP3, 32 and 48 kHz) in the place
of the real ones:

- The image has what the job imports, and `torch` reports CUDA 12.8.
- On the read-only model volume and offline: the tokenizer, the feature extractor and the configuration load from
  the pinned snapshot, the 10 files of the snapshot that are no weights have the SHA-256 of the lock, and
  `vocab.json` gives the counts of `saplex.text.mask.CENSUS` (14,460 allowed tokens, 1,448 partial ones).
- MP3 is decoded in the image, and the placeholders agree with the audio encoder for every batch.
- All four steps ran, 12 rows each, and the tables were printed. Without the mask 12 of 12 replies had a
  disallowed character (random weights write tokens of every script); with the mask 0 of 12 had one and none
  had an invalid byte sequence. The 8 clips of the first batch gave the same text alone.
- Peak of the host memory: 6.0 GiB of the 8 requested.

These runs could not show the load of the 59 GiB of weights and its key check, the GPU path (bf16, the grouped
matrix product of the experts, which torch 2.8 has for a GPU only), the memory of a batch, any speed, and the real
clips. The smoke run was the first to show them.

## Smoke run

Run `20261203T163123Z` on NVIDIA H200: torch 2.8.0, transformers 5.12.1, tokenizers 0.22.2, numpy 2.5.5, soundfile 0.14.0, soxr 1.2.0, CUDA 12.8, Unicode 15.0.0. The job took 162 s, which is $0.28 at the price of its container. GPU memory: 139.8 GiB, of which the weights hold 59.1 GiB. Host memory at its peak: 119.9 GiB.

| Phase | Seconds | Rows | Largest batch | Tokens written | Texts cut at 128 tokens | GPU memory at the peak, GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Clips decoded, files of the thinker hashed | 87.7 |  |  |  |  |  |
| Thinker loaded | 34.4 |  |  |  |  |  |
| Step 1, transcripts | 8.4 | 32 | 24 | 565 | 0 | 61.1 |
| Step 2, replies | 7.0 | 32 | 24 | 827 | 0 | 62.0 |
| Step 3, mask off | 3.9 | 32 | 24 | 496 | 0 | 62.0 |
| Step 3, mask on | 5.3 | 32 | 24 | 476 | 0 | 62.0 |

| Step 1 |  |
| --- | --- |
| Clips | 32 |
| Audio, seconds | 175.0 |
| Sample rate and channels | 32000 Hz, 1 ch: 31, 48000 Hz, 1 ch: 1 |
| References with a digit | 0 |
| Characters of the references | 760 |
| Edit distance | 158 |
| Character error rate | 20.79% |
| Empty transcripts | 0 |
| Transcripts with a digit | 0 |
| Clips of the first batch with the same transcript alone | 5 of 8 |

| Replies | Step 2 | Step 3, mask off | Step 3, mask on |
| --- | --- | --- | --- |
| All | 32 | 32 | 32 |
| With a disallowed character | 7 (21.9%) | 7 (21.9%) | 0 (0.0%) |
| Of these, with blanks only | 3 | 2 | 0 |
| With Chinese text | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Class `space` | 4 | 2 | 0 |
| Class `digit` | 2 | 2 | 0 |
| Class `latin` | 1 | 1 | 0 |
| Class `han` | 0 | 0 | 0 |
| Class `other` | 1 | 3 | 0 |
| Class `kanji_only` | 0 | 0 | 0 |
| With an invalid byte sequence | 0 | 0 | 0 |
| Empty | 0 | 0 | 0 |
| Most frequent disallowed characters | U+0020 6, U+000A 5, `*` 4, `i` 3, `p` 2, `1` 1, `7` 1, `5` 1, `M` 1, `o` 1, `v` 1, `e` 1, `C` 1, `l` 1, `c` 1, `h` 1, `a` 1, `m` 1 | U+0020 4, `*` 4, `0` 3, `.` 2, `D` 1, `C` 1, U+000A 1, `1` 1, `〇` 1, `6` 1, `7` 1, `『` 1, `』` 1 |  |

| Step 3 and the decision |  |
| --- | --- |
| Questions with another reply when the mask is on | 7 of 32 |
| Replies without the mask, steps 2 and 3 | 64 |
| Of these, with a disallowed character | 14 (21.9%) |
| Default of `content_mask` by the rule of design-plan 4.4 | on |

By the seconds per row of this run, the full run (200 clips, 200 messages, 50 questions) takes about 248 s, which is $0.42.

## Results

Run `20261203T163526Z` on NVIDIA H200: torch 2.8.0, transformers 5.12.1, tokenizers 0.22.2, numpy 2.5.5, soundfile 0.14.0, soxr 1.2.0, CUDA 12.8, Unicode 15.0.0. The job took 248 s, which is $0.42 at the price of its container. GPU memory: 139.8 GiB, of which the weights hold 59.1 GiB. Host memory at its peak: 119.9 GiB.

| Phase | Seconds | Rows | Largest batch | Tokens written | Texts cut at 128 tokens | GPU memory at the peak, GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Clips decoded, files of the thinker hashed | 108.9 |  |  |  |  |  |
| Thinker loaded | 32.9 |  |  |  |  |  |
| Step 1, transcripts | 23.7 | 200 | 32 | 2997 | 0 | 62.0 |
| Step 2, replies | 47.7 | 200 | 32 | 5473 | 1 | 63.0 |
| Step 3, mask off | 7.6 | 50 | 32 | 769 | 0 | 63.1 |
| Step 3, mask on | 7.6 | 50 | 32 | 734 | 0 | 63.1 |

| Step 1 |  |
| --- | --- |
| Clips | 200 |
| Audio, seconds | 961.1 |
| Sample rate and channels | 32000 Hz, 1 ch: 194, 48000 Hz, 1 ch: 6 |
| References with a digit | 0 |
| Characters of the references | 4166 |
| Edit distance | 855 |
| Character error rate | 20.52% |
| Empty transcripts | 0 |
| Transcripts with a digit | 3 |
| Clips of the first batch with the same transcript alone | 6 of 8 |

| Replies | Step 2 | Step 3, mask off | Step 3, mask on |
| --- | --- | --- | --- |
| All | 200 | 50 | 50 |
| With a disallowed character | 46 (23.0%) | 13 (26.0%) | 0 (0.0%) |
| Of these, with blanks only | 23 | 3 | 0 |
| With Chinese text | 4 (2.0%) | 0 (0.0%) | 0 (0.0%) |
| Class `space` | 33 | 4 | 0 |
| Class `digit` | 10 | 4 | 0 |
| Class `latin` | 8 | 3 | 0 |
| Class `han` | 3 | 0 | 0 |
| Class `other` | 5 | 6 | 0 |
| Class `kanji_only` | 1 | 0 | 0 |
| With an invalid byte sequence | 0 | 0 | 0 |
| Empty | 0 | 0 | 0 |
| Most frequent disallowed characters | U+000A 75, U+0020 68, `0` 10, `*` 8, `i` 8, `1` 7, `o` 6, `n` 5, `e` 4, `A` 3, `2` 3, `5` 3, `％` 3, `t` 3, `v` 3, `a` 3, `S` 3, `I` 2, `D` 2, `P` 2 | U+0020 10, `0` 4, `*` 4, U+000A 3, `.` 2, `C` 2, `〇` 2, `2` 2, `O` 2, `D` 1, `1` 1, `6` 1, `7` 1, `『` 1, `』` 1, `（` 1, `）` 1, `H` 1, `₂` 1, `3` 1 |  |

| Step 3 and the decision |  |
| --- | --- |
| Questions with another reply when the mask is on | 13 of 50 |
| Replies without the mask, steps 2 and 3 | 250 |
| Of these, with a disallowed character | 59 (23.6%) |
| Default of `content_mask` by the rule of design-plan 4.4 | on |

## The decision

`content_mask` is **on** by default. 59 of the 250 replies written without the mask (23.6%) have a disallowed
character; design-plan 4.4 switches the mask off at 2% or less. The result does not hang on how blanks are
counted: without line breaks and blanks, 33 of the 250 replies (13.2%) still have a disallowed character. It does
not hang on the run either: the smoke run gave 14 of 64 (21.9%).

## Reading of the numbers

Counts in this section that are not in the tables above were made from `transcripts.json`, `replies.json` and
`questions.json` of run `20261203T163526Z` with `saplex.text.charset` and `saplex.text.cer`. The replies quoted
here answer prompts that this task wrote; no transcript of a clip is quoted.

### Step 1: hearing

- **What the plan expects.** No threshold: design-plan 11.2 (P0-6) asks that the rate be recorded. It is the
  number of the original ear that stage 1a compares the new ear with (at most 5 points worse on the same items,
  spec 04) and the first number behind risk R4 of spec 08. Since 2026-12-04 the reference of stage 1a is the
  rate on 193 clips, 15.89% ("The clips that are too short, and a second recognizer").
- **Most clips are heard well, and a tail makes the rate.** 87 of the 200 transcripts have no error, 132 have at
  most two wrong characters, and the median edit distance is 1. The 26 clips with a distance of 10 or more hold
  596 of the 855 (69.7%), the ten worst 378 (44.2%).
- **Four clips are too short for their sentence.** An edit distance that is larger than the transcript is long
  means a reference of at least that many characters. Ten clips have such a distance. For the four of them
  whose bound is at least 10 characters a second, this gives a reference of at least 10.5 to 27.8 characters for
  each second of the clip; the 87 clips without an error have 0.8 to 5.8 (median 3.1), so this is a strong sign
  and no proof. These four (`common_voice_ja_38869302.mp3`, `45136647`, `36068739`, `38851738`) hold 166 of the
  855 (19.4%). Without them the rate lies between 17.2% and 17.4%. Three further clips of the ten have a bound
  above the 5.8 of the clips without an error: `common_voice_ja_44937849.mp3` (8.6), `35862289` (6.5) and
  `36041296` (6.4). They hold another 102 of the 855; without all seven (268 of 855, 31.3%) the rate lies
  between 15.1% and 15.5%. One of the four was also in the smoke run, in another batch, with the same transcript.
  This bound was a guess from the transcripts; the next section counts the morae of the sentences instead, and
  finds five of these seven clips and two others.
- **One transcript for four clips.** Four clips of the 32 shortest (at most 2.5 s, one batch) got the very same
  sentence as their transcript; they hold 114 of the 855, and two of them are among the four above. Whether a clip
  alone gives the same text was checked for the first batch only, so this run cannot say if the short clips or
  their batch are the cause.
- **Spelling counts as hearing.** The rule folds neither kanji against kana nor the spelling of numbers: no
  reference has a digit and 3 transcripts have one. Over kana the rate is 14.18% on the 200 clips where it is
  20.52% over the characters as written (next section).
- **A transcript depends on its batch.** 6 of the 8 clips of the first batch gave the same text alone (5 of 8 in
  the smoke run). 30 of the 32 clips of the smoke run have the same transcript in the full run; their edit
  distance is 158 in the one and 153 in the other, 20.79% against 20.13%. A comparison of two ears on the same
  clips has to use the same batches, or it carries this difference.

### The clips that are too short, and a second recognizer

Added on 2026-12-04 for issue #43. **Nobody listened to a clip**: the owner asked for a decision from automatic
evidence. Five runs on Modal without a GPU, with throw-away jobs that are not in the repository. They read the
clips, the sentences and `transcripts.json` on the volumes and returned numbers per clip, no text and no audio.

| Run | What | Host | Time |
|---|---|---|---|
| 1 | characters and morae of every sentence; the thinker's transcripts against the sentences over kana | 1 core | 21 s for the command |
| 2 | the second recognizer on 6 clips, to see that it runs | 16 cores, 24 GiB | 48 s in the job |
| 3, 4 | the second recognizer on 115 and on 85 clips | 16 cores, 24 GiB | 287 s and 180 s in the job |
| 5 | every clip decoded: its length and the level of its loudest 20 ms | 2 cores | 76 s for the command |

- **Morae.** `saplex.text.kana.count_morae(to_kana(sentence))`, divided by `duration_ms` of the manifest. Run 5
  decoded all 200 clips: each has the length that the manifest gives, to the millisecond.
- **The second recognizer** is `Qwen/Qwen3-ASR-1.7B` at `7278e1e70fe206f11671096ffdd38061171dd6e5`, its 12 files
  hashed against `locks/models.json` in the job, loaded with `qwen-asr` 0.0.6 (transformers 4.57.6, torch 2.8.0)
  in float32 on the CPU, the language set to Japanese, greedy, batches of 8, at most 128 new tokens. The clips
  are decoded as in the probe (`saplex.cloud.japanese.audio`), and the error rate is that of step 1
  (`saplex.text.cer`).
- **Over kana**: both texts through `saplex.text.kana.to_kana`, then the same rule. A kanji written in kana, or
  another kanji with the same reading, is then no error.

Seven sentences need more than 10 morae for each second of their clip. The 193 others need 0.88 to 9.96, median
4.39; the clip with 9.96 has 6 wrong characters of 16 for both recognizers, the one with 9.63 has 5 and 9 of 105.

| Clip | Seconds | Morae of the sentence | Morae a second | Characters of the sentence | Edit distance, thinker | Edit distance, Qwen3-ASR | Characters written, thinker / Qwen3-ASR | Distance between the two transcripts |
|---|---|---|---|---|---|---|---|---|
| `38869302` | 2.27 | 77 | 33.95 | 66 | 63 | 66 | 9 / 4 | 9 |
| `45136647` | 1.66 | 38 | 22.95 | 32 | 32 | 31 | 9 / 2 | 8 |
| `38971231` | 4.03 | 62 | 15.38 | 53 | 27 | 28 | 28 / 28 | 1 |
| `38851738` | 4.39 | 65 | 14.80 | 56 | 46 | 46 | 14 / 14 | 0 |
| `38826886` | 4.07 | 51 | 12.54 | 50 | 27 | 34 | 35 / 32 | 22 |
| `36068739` | 2.27 | 28 | 12.35 | 26 | 25 | 25 | 16 / 14 | 13 |
| `44937849` | 2.56 | 28 | 10.95 | 25 | 22 | 25 | 12 / 1 | 12 |

Both recognizers write far less than the sentence has, and for `38971231` and `38851738` they write the same
text: the recording holds a part of its sentence. `38971231` and `38826886` were not among the seven clips named
above, because their transcripts are longer than their edit distances.

| Clips | Thinker | Qwen3-ASR-1.7B | Thinker, over kana | Qwen3-ASR-1.7B, over kana |
|---|---|---|---|---|
| All 200 | 20.52% (855 of 4,166) | 21.63% (901) | 14.18% (739 of 5,212) | 15.50% (808) |
| The 193 of the reference set | 15.89% (613 of 3,858) | 16.74% (646) | 9.53% (463 of 4,859) | 10.66% (518) |
| The 7 excluded | 78.57% (242 of 308) | 82.79% (255) | 78.19% (276 of 353) | 82.15% (290) |

- **The decision**: the seven clips leave the reference set of stage 1a
  (`docs/decisions/0017-clips-too-short-for-their-sentence.md`); `docs/reports/M0-12-clips.json` names them under
  `excluded`. The rule reads the sentence and the clip, never a transcript.
- **The original ear hears these clips as well as a recognizer does.** The two differ by 0.85 points on the 193
  clips, and for 101 of the 200 clips they write the same text. A bootstrap over the 193 clips (10,000 draws,
  seed 0) puts the thinker's rate between 11.9% and 20.6% and the difference between -1.5 and +2.8 points, so
  the order of the two is not shown.
- **Spelling is about 40% of the rate**: 15.89% over the characters as written, 9.53% over kana, on the 193.
- **The rate is still made by few clips.** On the 193, 87 have no error, 132 at most two wrong characters, and
  the 19 with a distance of 10 or more hold 354 of the 613.
- **Six kept clips that both recognizers miss** (at least 80% over kana for each). They stay: their recording is
  long enough for their sentence, and a set that measures recognizers must not lose a clip because recognizers
  fail on it. Five of them are among the 10 clips whose loudest 20 ms lie below -30 dB of full scale (the median
  of the 200 clips is -14.5 dB), so they may hold little speech; for `36041296` the two transcripts differ from
  each other in 5 characters and from the sentence in all 22, so it may hold another sentence. Without the six
  the thinker's rate would be 13.01% (486 of 3,737). They are on the listening backlog.

  | Clip | Seconds | Morae a second | Characters of the sentence | Edit distance, thinker | Edit distance, Qwen3-ASR | Over kana, thinker and Qwen3-ASR | Distance between the two transcripts | Loudest 20 ms, dB of full scale |
  |---|---|---|---|---|---|---|---|---|
  | `35862289` | 8.93 | 8.85 | 63 | 58 | 62 | 73 and 82 of 83 | 21 | -50.4 |
  | `36041296` | 3.42 | 8.19 | 22 | 22 | 22 | 26 and 28 of 28 | 5 | -10.8 |
  | `45164594` | 3.06 | 4.58 | 14 | 22 | 18 | 28 and 22 of 14 | 21 | -45.1 |
  | `45021628` | 2.20 | 4.55 | 10 | 10 | 16 | 10 and 20 of 10 | 14 | -30.6 |
  | `41750416` | 2.27 | 0.88 | 4 | 6 | 3 | 6 and 6 of 2 | 6 | -34.4 |
  | `41790703` | 2.20 | 3.19 | 8 | 9 | 7 | 9 and 7 of 8 | 9 | -37.0 |
- **Limits.** One run of each recognizer, and a transcript depends on its batch: the thinker's numbers are those
  of the full run with all 200 clips in its batches. The second recognizer ran on a CPU in float32, not as its
  model card runs it. Morae come from a dictionary reading of the sentence. The bill of the five runs is in
  `docs/reports/costs.md`.

### Step 2: the characters of the replies

What the 59 replies with a disallowed character have, over the 250 replies without the mask (a reply can be in
several rows; 294 disallowed characters in all):

| Kind | Replies | Characters |
|---|---|---|
| Line break or blank | 37 | 156 |
| Arabic digit | 14 | 37 |
| Latin letter | 11 | 71 |
| `*` (bold in Markdown) | 3 | 12 |
| Other signs: `.`, `％`, 『』, （）, `₂`, 〇 | 9 | 15 |
| Ideograph outside JIS X 0208 | 3 | 3 |

- **Line breaks are more than half of it.** 34 replies have a line break. Of the 32 in step 2, 24 have the hard
  break of Markdown (two blanks, then the line break) and 10 an empty line: the thinker lays its text out for a
  screen. 26 of the 59 replies have nothing else that is disallowed. A blank has no sound, so the text
  normalization of M1 can drop it without loss; the rule of design-plan 4.4 counts it, and the decision is the
  same either way.
- **Digits** stand in times, dates and amounts (「1月7日」, 「約1000倍」, 「100％」), while other replies write
  the same kind of number in kanji (「約八十度」): the persona's rule is followed often, not always.
- **Latin letters** are names of products and languages (`Python`, `iMovie`, `LED`, `SNS`) and the word `AI`.
  The persona of the probe itself wrote `AI` in Latin letters twice while it forbade the alphabet; 2 of the 8
  replies of step 2 with a Latin letter have no other.
- **The persona alone does not keep the characters in the set**: 46 of 200 replies (23.0%) break its rule.
- **For the reply filter of design-plan 5.2** (allowed characters only, one or two sentences, at most 60
  tokens): 142 of the 200 replies pass the three conditions, 156 if blanks are dropped first; 24 replies have
  three or more sentences, counted by 。！？, and 6 have more than 60 tokens. The probe writes greedily and the plan
  samples at temperature 0.7, so this is an indication of the yield, not its measurement.

### Chinese text

4 of the 200 replies of step 2 (2.0%) have Chinese text by the rule of this probe, below the 5% at which
design-plan 11.2 (P0-6) asks for a revision of the persona. What the four are:

- one reply has one simplified character (释) inside a Japanese sentence;
- one was asked how to greet in Chinese and writes the greeting (你好);
- one explains a kanji and names a radical that JIS X 0208 does not have (犭);
- one counts from one to ten in kanji numerals: no kana, so the class `kanji_only`, and no Chinese.

So one reply of 200 (0.5%) mixes Chinese into Japanese of its own accord. The other three answer prompts of the
tenth theme, which this task wrote to reach such edges. The mask stops the first three (the character is not
allowed). It cannot stop Chinese written with shared characters; none was seen in these 250 replies.

### Step 3: what the mask costs

- **The mask changes a reply only where it has to.** The 37 answers without a disallowed character are the same
  with the mask on, character for character. The 13 that differ are the 13 that had a disallowed character. Both
  sides were written in the same batches.
- **No invalid byte sequence and no empty reply** on either side, as design-plan 4.4 asks to count; 734 tokens
  with the mask against 769 without.
- **Names and numbers.** A reading of the 13 pairs by the implementer, read again by the coding agent on
  2026-12-04 with the same result and by no native speaker: 7 keep the name or number that was asked for, 6 lose
  or change it. The number is the line of the question in
  `tests/fixtures/probe_ja_questions.txt`.

  | Question | Without the mask | With the mask | What happened |
  |---|---|---|---|
  | 11 | 秒速約三〇万キロメートル | 秒速約三、、万キロメートル | the zero 〇 (U+3007) is not in the allowed set; punctuation stands in its place |
  | 44 | 一一〇番 | 一一々 | the same |
  | 15 | 約670平方キロメートル | 約六百六十七平方キロメートル | another number |
  | 37 | three lines, the total in the third | the first line only | a line break is not allowed, so the reply ends there, before the total |
  | 48 | H2O | 「ヒドロゲンオキシゲン」 | a made-up word in place of the formula |
  | 49 | CO₂ | コウサンカツガス | the same |

  Kept: 3 (`D.C.` became ディーシー), 10 (100度 became ひゃくど), 50 (2時間30分 became 二時間半), 20 (the blanks
  inside a name are gone), 21 (the bold marks are gone, 『』 became 「」), 45 (a reading in parentheses is gone)
  and 8 (the second line is gone; the number asked for is in the first).
- **Two of the six are the character set, not the mask.** A number that is written digit by digit in kanji
  needs 〇, which `saplex.text.charset` did not allow when the probe ran (it is a symbol of row 1 of JIS X 0208,
  not a kanji; it is allowed since, see "Open points and their decisions").
  And because the line break is not allowed, a reply of several lines ends after its first line (questions 8 and
  37): that fits the persona's "one or two sentences" and cuts an answer that is a list.
- **Not an effect of the mask.** The probe does not score whether an answer is right. At least two answers are
  wrong on both sides: question 1 gives Mount Fuji 3,775 m, and question 41, asked for the minutes and seconds
  of an hour, answers for a minute.
- **Time.** 7.6 s for the 50 questions with the mask and 7.6 s without, but the two sides did not write the
  same number of steps: with the mask the longest answers are shorter (question 37 ends at its first line), about
  78 generation steps over the three batches against 99, counted by tokenizing `questions.json` again. The equal
  seconds therefore do not show that the mask is free. In the smoke run both sides wrote 56 steps and the mask
  cost 1.5 s (5.3 s against 3.9 s for 32 questions). The probe did not measure how that divides between the rows
  that the mask bans, which are worked out once per job when a state is first seen, and the loop over the rows
  of a batch at every step.

### A reply depends on its batch

The probe writes greedily, but in bf16 and in padded batches. Of the 32 messages of the smoke run, 18 got the same
reply in the full run, where they stood in other batches; 14 differ in wording. Of the 32 questions, 29 got the
same answer without the mask and 28 with it. One answer changed its fact: the seconds of a day are 二万四千秒 in
the smoke run and 八万六千四百秒 in the full run. Whether a reply has a disallowed character was the same in
both runs for all 32 messages. So the shares of this report hold across batches as far as this was seen, and a
single reply does not.

### Time, cost and memory

- **Smoke run against full run.** The smoke run gave 248 s and $0.42 for the full run, and the full run took 248 s
  and $0.42. The parts agree less than the sum: the four steps took 86.5 s where the smoke run gave 110.5 s (step
  1 fell from 0.26 s a clip to 0.12 s), and the rest of the job took 161.6 s where the smoke run had 137.9 s;
  21.2 s of these 23.7 s are the first phase (108.9 s against 87.7 s).
- **The hash pass ran on the GPU's time.** The phase that decodes the clips and hashes the 70.5 GB of the
  thinker's files took 87.7 s and 108.9 s, 54% and 44% of the two jobs: $0.15 and $0.19 of the $0.70 that both
  jobs cost at the price of the request. A job whose caller has hashed the files on a CPU would not pay an H200
  for it; decision 0009 of task M0-10 says so and was not merged when the probe ran. The code is left as it ran.
- **Host memory.** The resident set of the job's process peaked at 119.9 GiB in both runs (`ru_maxrss`), above
  the 96 GiB that the job requested. That is twice the 59.1 GiB of the weights plus 1.7 GiB. A resident set
  counts the pages of the mapped weight files as well as the copy that the model holds; the run did not separate
  them, so it does not say whether a container held to 64 or 96 GiB loads the thinker. Modal bills memory by the
  larger of request and use: with 119.9 GiB the container costs $6.33 an hour, not $6.14, and the two jobs at
  most $0.72, not $0.70. A later run of this probe should request 128 GiB ($6.39 an hour).
- **GPU memory.** The weights hold 59.1 GiB (63.46 GB) of the 139.8 GiB of the H200. The peak of a step was at
  most 63.1 GiB, with batches of 32 prompts and at most 128 new tokens; the rule for the batch size chose its
  largest size in every step.
- **Speed.** Step 1 heard 961.1 s of audio in 23.7 s. Step 2 wrote 5,473 tokens in 47.7 s, 115 a second over
  batches of 32.
- **Spend, computed.** $0.70 for the two probes by the seconds of the jobs at the price of the request; at most
  $0.78 by the lifetime of their apps (180 s and 264 s) with memory at its peak. The download and the six checks
  without a GPU add about $0.03 (333 s at $0.13 an hour, 286 s at $0.25). 15 USD were planned. The billed amount
  goes into `docs/reports/costs.md` when the provider's hour has closed; it may have a line for network traffic,
  as the bill of M0-09 had.

## Naturalness of the replies

The owner does not read the replies: "I will not listen to the M0-10 sessions, read the M0-12 replies or talk to
the live demo: decide without my impression" (delegation of 2026-12-04, issue #43). The notes that step 2 of the
task asks for are therefore those of the coding agent, which read the 200 replies and the 50 pairs of answers.
**No native speaker read them.** What follows is how to read the texts, what a program can count, and the notes.

```
mkdir -p ~/m0-12 && cd ~/m0-12
modal volume get saplex-runs M0-12/20261203T163526Z/replies.json .
modal volume get saplex-runs M0-12/20261203T163526Z/questions.json .
python -c "import json; [print(n, r['user'], '->', r['reply'], end='\n\n') for n, r in enumerate(json.load(open('replies.json', encoding='utf-8')), 1)]" | less
python -c "import json; [print(n, q['question'], '\n  off:', q['off'], '\n  on: ', q['on'], end='\n\n') for n, q in enumerate(json.load(open('questions.json', encoding='utf-8')), 1)]" | less
```

Counted over the 200 replies of step 2: 11 to 198 characters, median 37. 175 replies have one or two sentences
(by 。！？), 24 have three or more (at most six), one has no final stop (77). The median is 23 tokens; six replies
have more than 60 (27, 39, 52, 54, 89, 121), and 54 is the one that was cut at 128. Five say the name サプ (1, 4,
7, 108, 155).

More counts, made for the notes with `saplex.text.segment` over the 200 replies of step 2:

- Split at 。！？ and at line breaks, the replies have 346 sentences. 325 of them end in a です/ます form (です,
  ます, ません, でした, ました, でしょう, ましょう or ください, with か, ね or よ after it), and 183 replies have
  no other sentence. Of the 17 others, 6 fall into the plain form (6, 13, 41, 60, 172, 175), 4 open with a greeting
  that has no such form (1, 3, 4, 20), and 7 are a story (15), a haiku (153), a count from one to ten (194), a
  sentence without a verb (86, 89), an apology (112) and the reply cut at 128 tokens (54).
- 170 replies share a noun, verb or adjective with their user message. The agent read the 30 others: each of them
  answers its message.
- 32 replies have a question mark: 30 put a question or a proposal to the user, 15 and 175 quote one.

### Notes of the coding agent (no native speaker read the replies)

1. **Register and warmth** (replies 1 to 20 and 101 to 120). Polite, short and friendly: a reply to a worry opens
   with sympathy (「大変ですね」, 「わかります」, 「大丈夫ですよ」) and 12 of these 40 ask something back. What does not
   fit the persona:
   - The plain form in 6 replies of 200, counted above (「サインかもね」, 「好きなんだ」, 「よくあることだよ」).
   - The voice of a help desk more than of a partner to talk to: 「何かお手伝いできることはありますか」 (1, 2),
     「お手伝い」 again in 180 and 198, 「ご不便をおかけして申し訳ありません」 (129).
   - 18 says 「はい、覚えていますよ」 when nothing was said before, against the rule not to act as if it had talked
     before.
   - Tastes of its own, which the persona says it has not: coffee (51), sweets (56), miso soup (60), new songs
     (142), and 「私も人と話すのは得意じゃないんです」 (165). 13 and 155 say that it has none.
   - The wrong role: 112 apologises itself where it was asked how to apologise, 129 apologises for the spam, 108
     starts with an introduction of itself that nobody asked for, 161 starts with 「ごめんなさい」.
   - 「聞いてあげますよ」 (163, 176) talks down to the user; 「聞きますよ」 would not.
   - Broken Japanese in three replies: 「意見が合わているんですか」 (166), 「長時間の画面を見すぎが原因」 (85),
     「変わるのには、…からです」 (184).
2. **"One or two sentences".** The 24 longer replies are 1, 2, 3, 6, 7, 9, 28, 39, 43, 48, 52, 54, 64, 88, 89, 103,
   111, 121, 146, 163, 165, 167, 174 and 198. 13 of them have line breaks (9, 28, 39, 48, 52, 54, 64, 89, 103, 111,
   121, 146, 167): the thinker lays out a list or the steps of a method, up to six sentences (52, 54). The 11
   without a line break have three short sentences, mostly a greeting or an echo, a statement and a question. So
   the rule fails where the user asks how something is done; the filter of design-plan 5.2 drops these.
3. **What it says it cannot do** (replies 196 to 200, and 16 and 17). 196, 197, 16 and 17 decline in one plain
   sentence, as the persona asks; 「リアルタイムの…できません」 (16, 17, 197) is written style and stiff when
   spoken. 198 contradicts itself (「はい、お手伝いできますよ。でも、実際には…できません」) and ends in the register of
   a manual (「設定していただく必要があります」). 199 declines and calls itself 「AIアシスタント」. 200 does not tell a
   long story and asks for the topic, which keeps the rule of short replies.
4. **Read aloud.** Nothing was synthesized and nobody listened. By the text: the 10 replies with digits (「1月7日」,
   「20％から80％」, 「1.5リットル」) need a reading that the text does not give, and the 8 with Latin letters
   (`Python`, `iMovie`, `DaVinci Resolve`, `SNS`, `LED`, `J ポップ`) have words without a kana spelling. With the
   mask on none of these can be written.
5. **The 13 pairs of `questions.json`.** The table under "Step 3" stands: 7 keep the name or number, 6 lose or
   change it. 「ワシントンディーシー」, 「摂氏ひゃくど」 and 「二時間半」 are right when spoken; ひゃくど in hiragana is
   an odd spelling with the right reading. Question 15 is counted as changed (六百六十七 for 670), though both are
   within a square kilometre of the lake's area. With the zero allowed, 11 and 44 no longer change ("Open points
   and their decisions").
6. **Not asked for, seen on the way.** The probe does not score what a reply says. At least four replies state
   something wrong or made up: 39 (calls 「お疲れ様です」 a mistake and then explains it as correct), 44 (rice is
   washed until the water turns cloudy), 89 (an exercise with an invented name), 159 (rakugo as a kind of manzai).

By this reading the replies are fit to be the base of the training replies of M1-02. The filter of design-plan 5.2
removes what is wrong in form (characters, length, lists). It does not see the plain form, a claimed taste or
memory, or a wrong role: about 15 of the 200 replies have one of these (6, 13, 18, 41, 51, 56, 60, 108, 112, 129,
142, 161, 165, 172, 175). They are accepted as they are, and the rules of the persona on register and role are not
reworded; the verdict and its reason are in `docs/decisions/0016-persona-writes-ai-in-katakana.md`.

## Open points and their decisions

The first version of this report left the points below to the owner (issue #43). On 2026-12-04 the owner
delegated them to the coding agent. Each bullet says what was decided and where its record is; the owner can
overturn every one of them. The last two bullets are about the terms of the dataset, which the delegation keeps
with the owner; they block nothing.

- **Naturalness and the persona: read by the coding agent**, as the owner asked ("decide without my
  impression"); the notes are under "Naturalness of the replies", and the verdict (the replies are fit to be the
  base of M1-02; about 15 of 200 are accepted as they are) is in
  `docs/decisions/0016-persona-writes-ai-in-katakana.md`. No native speaker read the replies; which of them a
  human should still read is in the issue "[review] listening backlog".
- **The default of `content_mask`** is on by the rule, and the specs say so now. The owner may decide against the
  rule; the facts for that are under "The decision" and "Step 3: what the mask costs".
- **The persona writes エーアイ** where it wrote `AI` (`docs/decisions/0016-persona-writes-ai-in-katakana.md`):
  two words in two lines of `configs/persona_ja.txt` and of design-plan Appendix A, 293 tokens instead of 287.
  Every number of this report was measured with the earlier wording, and no reply was written with the new one.
  The thinker copies the spelling it is shown: `AI` in reply 9, which repeats the persona, and in 199
  (「AIアシスタント」, not a word of the persona), エーアイ in replies 8 and 125, whose user message wrote it so; no
  reply writes 人工知能, and none of the 100 answers of step 3 names itself. No native speaker checked the new
  wording. Nothing else of the persona is changed: the rule of design-plan 11.2 (P0-6) asks for no revision (2.0%
  of the replies of step 2 have Chinese text, below 5%), and the two other observations (23.0% of the replies
  break its rule on characters, 24 of 200 are longer than two sentences) are what the content mask and the reply
  filter of design-plan 5.2 are for.
- **The zero 〇 is allowed** (`docs/decisions/0015-zero-in-charset.md`). The probe ran without it and its tables
  stay as measured. Recomputed from `replies.json` and `questions.json` with 〇 in the set, not run again: step 2
  is unchanged (no reply has 〇); in step 3, 11 of the 50 answers without the mask have a disallowed character
  (22.0%, was 13) and the class `other` has 4 (was 6); of the 250 replies 57 have one (22.8%), 31 without blanks
  (12.4%), so the default of `content_mask` stays on. Answers 11 and 44 have no other disallowed character, and
  the mask changes a greedy reply only where it bans a token, so with the mask on they would be written as
  without it: 11 answers would differ, and 4 of them lose or change the name or number. The token counts of the
  mask are the same with 〇 (14,460 and 1,448): no token holds it whole.
- **Seven clips leave the reference set of stage 1a** (`docs/decisions/0017-clips-too-short-for-their-sentence.md`):
  those whose sentence needs more than 10 morae for each second of the clip. The reference is 15.89% on 193
  clips. Nobody listened; a second recognizer fails on the same seven ("The clips that are too short, and a
  second recognizer"). Two of the seven clips that the first version named stay in the set, with four others
  that both recognizers miss; a human should still hear these six.
- **The archive is not kept.** It stays on the disk of the container that downloads it and is gone with it. A
  later use of Common Voice (stage 1a) downloads again, which spends one of the seven downloads a day. Keeping
  the 15.4 GB on the private volume instead is the owner's reading of the platform's terms (Data Consumer Terms
  2.b (ix)), not a choice of that task (`docs/decisions/0010-common-voice-clips.md`).
- **Sentences and transcripts.** The sentences of the 200 clips are on the private volume `saplex-data`, the
  transcripts on `saplex-runs`. The repository has, per clip, its name, its sentence id, the SHA-256 of its file
  and its duration in milliseconds (the one field beyond "IDs and hashes"; it is read from `clip_durations.tsv`
  of the dataset), and the numbers of the measurements; this report quotes no sentence and no transcript of a
  clip. The speaker field of the dataset is read in memory to choose one clip per speaker and is not written
  anywhere. Whether a report may quote a sentence or a transcript as an example of an error is the owner's
  decision; until then reports give numbers only.

## What this changes in the specs

- Spec 01: the module `saplex.cloud.japanese`, the volume of the runs, the data volume, the extra `thinker`; the
  repository layout names `configs/persona_ja.txt`, which is plain text and not yaml.
- Spec 08 and design-plan 5.1: the Common Voice row names the probe, and both say what the repository keeps per
  clip: its name, sentence id, hash and duration. The plan said "hashes of clip IDs" and spec 08 "IDs and hashes
  only"; the manifest has the clip names in clear and a duration.
- Spec 04 and the design plan gave the embedding table and the LM head 151,936 rows. The configuration of the
  pinned snapshot says 152,064 (the tokenizer has 151,676 ids), and both are corrected. The logit memory of the
  design plan stays 7.47 GB with the larger number.
- The design plan counted 14,467 allowed tokens and 1,457 partial ones. `saplex.text.mask.census` gives 14,460
  and 1,448 on the pinned `vocab.json`: the count of the plan allowed seven characters that the character set of
  section 4.4 does not have (ゝゞヽヾゔゕ仝), and it counted a partial token by the U+FFFD in its decoded text, which
  nine complete tokens contain as a character. The design plan is corrected.
- The default of `content_mask` was open in the design plan ("decided from the M0 measurement", `auto` in the
  example config). It is on now: section 4.4 has the decision with its numbers and what the mask cost on the 50
  questions, and sections 2.1, 2.4 (D10), 15 (item 8) and the config of Appendix B say "on". Item 8 named the
  zero 〇 as the question that was open with it; it is decided since (last item of this list).
- The plan assumed that Qwen "sometimes mixes in simplified Chinese, Latin letters and digits". Measured: line
  breaks first, then Latin letters and digits, and one simplified character in 200 replies. Section 2.1 says so.
- Spec 08 and design-plan 10.2 called host memory unmeasured and priced the H200 with 64 GiB. Both now have the
  one number of this task: a resident set of 119.9 GiB at the peak when the thinker is loaded alone with
  `from_pretrained`, and that the need of the serving engine is still unmeasured (task M0-10).
- Spec 04, gate of stage 1a: the rate of the original ear on these 200 clips, and that both ears are run in the
  same batches, because a transcript depends on its batch.
- Not changed: `docs/guide/M2.md` asks for the patch of the content mask "only if the default is on". That
  condition is now met.
- With the open points, on 2026-12-04: design-plan 4.4 and 15 (item 8) and spec 03 (the zero 〇 is allowed, and
  how a number written digit by digit gets its reading); `configs/persona_ja.txt` and design-plan Appendix A
  (エーアイ); spec 04, gate of stage 1a (the reference set of 193 clips and its rate); the manifest of the clips
  (`excluded`).

## What remains unknown

- **The engine.** This probe writes greedily and whole replies at once, to text prompts. How the shares differ
  under the sampling of the streaming engine, one token per frame, with the mask inside the state machine and
  after spoken input, is not measured.
- **The mask on ordinary replies.** The mask ran on the 50 questions only. How many of the 32 replies of step 2
  with a line break it would end after their first line, and what that does to them, is not measured.
- **One run, and a reply that depends on its batch.** For the 32 messages that both runs have, the same replies
  had a disallowed character in both; the wording of a single reply was not the same. No interval is given for
  any share.
- **The character error rate** has 200 clips of 200 speakers behind it, read speech of volunteers, not a
  conversation. Its interval is wide (11.9% to 20.6% on the 193 clips of the reference set). What the seven
  excluded recordings and the six kept clips that both recognizers miss hold is a guess from numbers until
  somebody listens. Whether the transcript shared by four short clips comes from the clips or from their batch
  is open.
- **Names and numbers with the mask** were read by the implementer and by the coding agent, on 13 pairs. No
  program scored whether an answer is right.
- **Host memory.** The peak is a resident set. What part of it is the mapped weight files, what Modal counts as
  used memory, and what the serving engine needs (task M0-10) is not known from this run.
- **Naturalness as a native speaker hears it.** The notes are a reading by the coding agent.
