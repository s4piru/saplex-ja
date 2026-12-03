# M0-12 Japanese behavior of the frozen model

## Purpose

Measure how well the frozen thinker of Qwen3-Omni hears and writes Japanese before anything is trained: the
character error rate of its transcripts of real Japanese speech, the characters of its replies under the Japanese
persona, and what the content mask of design-plan 4.4 does to answers that need a proper name or a number. The
second and third measurement decide the default of `content_mask`.

State of this report: the code is written and was run without a GPU, with stand-ins for the thinker and the
clips. The clips are not downloaded and no GPU run was made, so the sections "Smoke run" and "Results" hold empty
tables. The commands under "Commands" fill them.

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

  96 GiB of host memory, because the 59 GiB of weights pass through the host on their way to the GPU and spec 08
  has no measured number yet; the run reports the peak.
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

In this order, each from the root of the checkout. The commit of the checkout is written here when the runs are
made.

```
pip install -e ".[cloud]"
modal run scripts/probe_japanese.py::check
modal run --detach scripts/probe_japanese.py::download
modal run --detach scripts/probe_japanese.py::probe
modal run --detach scripts/probe_japanese.py::probe --full --minutes 45
```

| Command | Deadline and timeout | At most, at the price of the request | Expected | Success is |
|---|---|---|---|---|
| `check` | 10 min | $0.04 | 25 to 50 s, measured | status 0; the tables are printed with 12 rows per step and 0 replies with a disallowed character in the column "Step 3, mask on" |
| `download` | 60 min (`--minutes`) | $0.13 | 5 to 15 min, not measured | status 0; `docs/reports/M0-12-clips.json` is written and has 200 entries under `clips` |
| `probe` | 20 min (`--minutes`) | $2.05 | 6 to 10 min, not measured: $0.60 to $1.00 | status 0; the section "Smoke run" of this report is written, 32 rows per step, and its last line gives the time and the cost of the full run |
| `probe --full --minutes 45` | 45 min | $4.60 | 10 to 15 min, not measured: $1.00 to $1.50 | status 0; the section "Results" is written with 200, 200 and 50 rows and the default of `content_mask` |

- **The bound.** `--minutes` is the absolute deadline, counted from the start of the command, and the timeout of
  the function. The four bounds sum to $6.82 of the 15 USD planned. A container may use up to 16 cores more than
  it requested and is billed for them: at that price the bounds are $0.17, $0.88, $2.30 and $5.17, together
  $8.52. Memory above the request is billed as used.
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
  its GPU peak belong to 24 rows, while the full run writes batches of up to 32. Start the full run only if that
  line stays below the 45 minutes of the deadline with room to spare; otherwise give more `--minutes` and say so
  here.
- A smoke run and the full run have their own run IDs, so the outputs of both stay on the volume.

## Checks without a GPU

Five runs on Modal, 2026-12-03, all without a GPU, none longer than 80 s:

| Run | Command | Result | Time of the command |
|---|---|---|---|
| 1 | `modal run scripts/probe_japanese.py::check` | both images were built and the job ran; the command then failed on this machine, in the code that reads `locks/prices.json` (fixed; a probe now reads the prices and the report before it starts its job) | 80 s |
| 2 | the same | status 0; the job took 13 s | 25 s |
| 3 | a function with `timeout=20`, called with `with_options(timeout=75)`, that sleeps 45 s | it returned after 48 s: the timeout of the call replaces the shorter one of the decorator, as `--minutes 45` needs | 51 s |
| 4 | a function with `timeout=120`, called with `with_options(timeout=25)`, that sleeps 60 s | `FunctionTimeoutError` after 28 s: the timeout of the call ends the job | 32 s |
| 5 | `modal run scripts/probe_japanese.py::check` again, at the last commit of the code | status 0; the job took 32 s; every count of the tables is that of run 2 | 49 s |

What runs 2 and 5 show, with a thinker of random weights and 12 clips of noise (MP3, 32 and 48 kHz) in the place of the
real ones:

- The image has what the job imports, and `torch` reports CUDA 12.8.
- On the read-only model volume and offline: the tokenizer, the feature extractor and the configuration load from
  the pinned snapshot, the 10 files of the snapshot that are no weights have the SHA-256 of the lock, and
  `vocab.json` gives the counts of `saplex.text.mask.CENSUS` (14,460 allowed tokens, 1,448 partial ones).
- MP3 is decoded in the image, and the placeholders agree with the audio encoder for every batch.
- All four steps ran, 12 rows each, and the tables were printed. Without the mask 12 of 12 replies had a
  disallowed character (random weights write tokens of every script); with the mask 0 of 12 had one and none
  had an invalid byte sequence. The 8 clips of the first batch gave the same text alone.
- Peak of the host memory: 6.0 GiB of the 8 requested.

Not shown by these runs: the load of the 59 GiB of weights and its key check, the GPU path (bf16, the grouped
matrix product of the experts, which torch 2.8 has for a GPU only), the memory of a batch, any speed, and the real
clips.

## Smoke run

Not run yet. `modal run --detach scripts/probe_japanese.py::probe` writes this section.

| Phase | Seconds | Rows | Largest batch | Tokens written | Texts cut at 128 tokens | GPU memory at the peak, GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Clips decoded, files of the thinker hashed |  |  |  |  |  |  |
| Thinker loaded |  |  |  |  |  |  |
| Step 1, transcripts |  |  |  |  |  |  |
| Step 2, replies |  |  |  |  |  |  |
| Step 3, mask off |  |  |  |  |  |  |
| Step 3, mask on |  |  |  |  |  |  |

| Step 1 |  |
| --- | --- |
| Clips |  |
| Audio, seconds |  |
| Sample rate and channels |  |
| References with a digit |  |
| Characters of the references |  |
| Edit distance |  |
| Character error rate |  |
| Empty transcripts |  |
| Transcripts with a digit |  |
| Clips of the first batch with the same transcript alone |  |

| Replies | Step 2 | Step 3, mask off | Step 3, mask on |
| --- | --- | --- | --- |
| All |  |  |  |
| With a disallowed character |  |  |  |
| Of these, with blanks only |  |  |  |
| With Chinese text |  |  |  |
| Class `space` |  |  |  |
| Class `digit` |  |  |  |
| Class `latin` |  |  |  |
| Class `han` |  |  |  |
| Class `other` |  |  |  |
| Class `kanji_only` |  |  |  |
| With an invalid byte sequence |  |  |  |
| Empty |  |  |  |
| Most frequent disallowed characters |  |  |  |

| Step 3 and the decision |  |
| --- | --- |
| Questions with another reply when the mask is on |  |
| Replies without the mask, steps 2 and 3 |  |
| Of these, with a disallowed character |  |
| Default of `content_mask` by the rule of design-plan 4.4 |  |

## Results

Not run yet. `modal run --detach scripts/probe_japanese.py::probe --full --minutes 45` writes this section.

| Phase | Seconds | Rows | Largest batch | Tokens written | Texts cut at 128 tokens | GPU memory at the peak, GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Clips decoded, files of the thinker hashed |  |  |  |  |  |  |
| Thinker loaded |  |  |  |  |  |  |
| Step 1, transcripts |  |  |  |  |  |  |
| Step 2, replies |  |  |  |  |  |  |
| Step 3, mask off |  |  |  |  |  |  |
| Step 3, mask on |  |  |  |  |  |  |

| Step 1 |  |
| --- | --- |
| Clips |  |
| Audio, seconds |  |
| Sample rate and channels |  |
| References with a digit |  |
| Characters of the references |  |
| Edit distance |  |
| Character error rate |  |
| Empty transcripts |  |
| Transcripts with a digit |  |
| Clips of the first batch with the same transcript alone |  |

| Replies | Step 2 | Step 3, mask off | Step 3, mask on |
| --- | --- | --- | --- |
| All |  |  |  |
| With a disallowed character |  |  |  |
| Of these, with blanks only |  |  |  |
| With Chinese text |  |  |  |
| Class `space` |  |  |  |
| Class `digit` |  |  |  |
| Class `latin` |  |  |  |
| Class `han` |  |  |  |
| Class `other` |  |  |  |
| Class `kanji_only` |  |  |  |
| With an invalid byte sequence |  |  |  |
| Empty |  |  |  |
| Most frequent disallowed characters |  |  |  |

| Step 3 and the decision |  |
| --- | --- |
| Questions with another reply when the mask is on |  |
| Replies without the mask, steps 2 and 3 |  |
| Of these, with a disallowed character |  |
| Default of `content_mask` by the rule of design-plan 4.4 |  |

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
