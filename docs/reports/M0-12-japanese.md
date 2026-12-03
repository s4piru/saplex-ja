# M0-12 Japanese behavior of the frozen model

## Purpose

Measure how well the frozen thinker of Qwen3-Omni hears and writes Japanese before anything is trained: the
character error rate of its transcripts of real Japanese speech, the characters of its replies under the Japanese
persona, and what the content mask of design-plan 4.4 does to answers that need a proper name or a number. The
second and third measurement decide the default of `content_mask`.

State of this report: the four commands under "Commands" were run on 2026-12-03, and the sections "Smoke run"
and "Results" are what the two probes wrote. The owner's reading of the replies is still open ("Naturalness of
the replies").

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
- Text: `configs/persona_ja.txt` (the draft of design-plan Appendix A, 287 tokens),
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
`<|im_end|>`, without a repetition penalty. This is how the model card evaluates the model, and one prompt has
one reply, so a run can be repeated and the mask can be compared on the same prompts. The sampling of the design
plan (temperature and the rules against repetition) belongs to the streaming engine of later tasks and is not
measured here. Prompts are padded on the left. The first 8 rows of a step form one batch; the GPU memory this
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
`download` ran at commit `4c6911f`, the last one that changes code. The download wrote the manifest of the clips,
which is commit `73445e6`, and both probes ran at that commit.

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
  the function. The four bounds as run sum to $4.27 of the 15 USD planned (the full run was planned with 45
  minutes, $4.60; the smoke run gave 248 s, so it got 20). A container may use up to 16 cores more than
  it requested and is billed for them: at that price the bounds are $0.17, $0.88, $2.30 and $2.30, together
  $5.65. Memory above the request is billed as used.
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
| 6 | the same at `4c6911f`, the last commit that changes code | status 0; the job took 34 s; 12 rows per step | 49 s |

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

## Naturalness of the replies

To be written after the full run, from `replies.json` and `questions.json` of that run: how natural the Japanese
of the replies is, whether they keep to the persona, and for each question whether the reply with the mask still
gives the right name or number. The owner judges the naturalness.

## Left to the owner

- **The GPU runs and the download.** Nothing here was run on a GPU, and the archive was not requested. 15 USD
  are planned (`docs/reports/costs.md`); the bounds of the four commands sum to $6.82, or $8.52 with every core a
  container can take.
- **Naturalness.** No program judges the Japanese of the persona or of the replies; see the section above.
- **The default of `content_mask`.** The rule is applied by the program and written into the table. If the share
  is close to 2%, or if most replies with a disallowed character have a blank only, the owner may decide against
  the rule; the table has that count for this reason.
- **The persona.** Design-plan 11.2 (P0-6) asks to revise the persona if more than 5% of the replies of step 2
  have Chinese text (row "With Chinese text", column "Step 2"). The persona is Japanese text and becomes part of
  the trained prompt (design-plan Appendix A), so a revision is the owner's decision.
- **The archive is not kept.** It stays on the disk of the container that downloads it and is gone with it. A
  later use of Common Voice (stage 1a) downloads again, which spends one of the seven downloads a day. Keeping
  the 15.4 GB on the private volume instead is a choice for that task
  (`docs/decisions/0010-common-voice-clips.md`).
- **Sentences and transcripts.** The sentences of the 200 clips are on the private volume `saplex-data`, the
  transcripts on `saplex-runs`. The repository has, per clip, its name, its sentence id, the SHA-256 of its file
  and its duration in milliseconds (the one field beyond "IDs and hashes"; it is read from `clip_durations.tsv`
  of the dataset), and the numbers of the measurements; this report quotes no sentence and no transcript of a
  clip. The speaker field of the dataset is read in memory to choose one clip per speaker and is not written
  anywhere.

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
- After the full run: the default of `content_mask` in design-plan 4.4, and the host memory of the thinker in
  spec 08.

## What remains unknown

- Every number of the three measurements, until the runs are made.
- Time and memory on the H200: the estimates under "Commands" are not measured. The smoke run measures the hash
  pass, the load, the seconds per row and the memory of a batch.
- How the replies differ under the sampling of the streaming engine, one token per frame and with the mask
  inside the state machine. This probe writes greedily and whole replies at once.
- The character error rate has 200 clips of 200 speakers behind it. It says how the original ear hears read
  speech of volunteers, not how it hears a conversation.
