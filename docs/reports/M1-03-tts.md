# M1-03 TTS bake-off

Status: the code, the sentences and the checks without a GPU are done (2026-12-03). **No clip has been made on a
GPU yet: "Smoke run" and "Results" are empty, and neither the engine nor a voice is chosen.** The decision record
`docs/decisions/0001-tts-engine.md` is written when the numbers exist. Nobody has listened to anything, and no
native speaker has read the sentences or their readings.

## Purpose

Choose the engine that speaks the training data, the voice or voices of the agent, and the recipe by which the
voices of the users are made, on measured quality (design-plan D7). The measurements are those of the task: how
well a recognizer hears the text back, in kana, on plain and on hard sentences; how fast the engine is; how
steady the speaking rate is; the license.

## Candidates

One: **Qwen3-TTS** (`qwen-tts` 0.1.1), with the two checkpoints that are on the model volume.

| Checkpoint | Revision | Use |
|---|---|---|
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | one reference clip for each voice, from a description |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | every other clip: it clones the reference clip |

No other engine is compared. The task allows others "only if their terms are clear on the model card", and
accepting the terms of a model that is not on the owner's list is the owner's (CLAUDE.md). No other engine and no
other recognizer was downloaded. "For the owner" names what one more confirmed model would add.

The recognizer is `Qwen/Qwen3-ASR-1.7B` (`7278e1e70fe206f11671096ffdd38061171dd6e5`) and the word times come from
`Qwen/Qwen3-ForcedAligner-0.6B` (`c7cbfc2048c462b0d63a45797104fc9db3ad62b7`), both with `qwen-asr` 0.0.6. A
bake-off with one candidate cannot rank engines. What it can decide: whether Qwen3-TTS passes the gates of spec
03 often enough to be used, in which recipe, and with which voices.

## Environment

- Provider: Modal, client 1.7.0, environment `main`. App `saplex-tts-bakeoff`, tag `task=M1-03`. `modal run`
  only: no deployment, no web endpoint. No secret is attached to any function.
- `synthesize_job`: `debian_slim` with Python 3.12, `qwen-tts==0.1.1`, `torch==2.8.0`, `torchaudio==2.8.0` (the
  extra `tts` of `pyproject.toml`; the package brings transformers 4.57.3), `fugashi` and `unidic-lite`.
- `recognize_job`: the same base with `qwen-asr==0.0.6` and `torch==2.8.0` (the extra `align`; transformers
  4.57.6). The two packages pin different versions of transformers, so the two jobs cannot share an image.
- Both: `HF_HOME=/models/huggingface`, `HF_HUB_OFFLINE=1`, the volume `saplex-models` read-only, the volume
  `saplex-runs` at `/runs`, `retries=0`, `single_use_containers=True`, no region, preemptible. The entry points
  add the GPU and the timeout. One L4 with 4 cores and 16 GiB: $1.0572 an hour at list price
  (`locks/prices.json`). Without a GPU (`--gpu ""`): 8 cores and 32 GiB, $0.6344 an hour, the checkpoints in
  float32. The request of cores and memory is also the limit.
- A job takes its one attempt (`attempt-synthesize`, `attempt-recognize-<time>` below `/runs/M1-03/<run id>/`),
  checks its deadline, and compares the files of its two checkpoints with `locks/models.json` before it loads
  them.

## Sentences

`tests/fixtures/tts_sentences.tsv`: 200 sentences, 80 from an earlier fixture of the project and 120 written for
this task by the coding agent. **No native speaker has checked a sentence or a reading.** A wrong reading in the
fixture counts as an error of the engine.

| Kind | Sentences | What it is |
|---|---|---|
| `plain` | 80 | the first 80 lines of `tests/fixtures/sentences_ja.txt`: replies in the style of the agent |
| `kana` | 20 | everyday sentences written in kana only, with their reading in katakana |
| `counter` | 25 | 三本, 一匹, 八歳, 二十歳: the reading changes with the number |
| `date` | 15 | 一日, 八日, 二十日, 四時, 九時: days of the month and hours |
| `number` | 15 | 一一〇番, 三百人, 六百円, 八千円, 三点一四, 二〇二六年: digit by digit, hundreds and thousands, a decimal, a year |
| `name` | 15 | 放出, 神戸, 日本橋, 小鳥遊, 五十嵐: names of places and people |
| `homograph` | 20 | 市場, 最中, 辛い, 人気, 生物, 今日, 明日: one spelling, two readings, fixed by the sentence |
| `accent` | 10 | 橋 and 箸, 雨 and 飴, 柿 and 牡蠣, 雲 and 蜘蛛, 紙 and 髪: the kana are the same, the pitch differs |

- The last six kinds are the 100 hard sentences. Each has a `target` (the hard span), its `yomi` (the target in
  hiragana, which the recipe `kana` gives the engine in the place of the kanji) and a `reading`: the whole
  sentence in katakana as it is pronounced (は as ワ, a long vowel as ー, the convention of
  `saplex.text.kana.to_kana`), with the reading of the target in square brackets.
- Every text that the engine is given is inside the allowed character set (decision 0015) and ends with 。, ？ or
  ！. The sentences have 11 to 51 morae; the longest gets a limit of 184 codec frames (14.7 s).
- The readings were written by hand in katakana and not derived with `to_kana`, because the dictionary is wrong
  too often on exactly these sentences: "Metrics" has the numbers. Outside the target a `reading` is the
  dictionary's reading of the sentence, and five sentences were reworded until that reading was right.
- The ten `accent` sentences cannot be told apart by any number of this report: their kana are the same. They are
  in the set for the ear of a human ("Listening backlog").

## Voices and matrix

A voice is one reference clip: VoiceDesign speaks a fixed sentence from a description, once, and Base clones that
clip from then on. Every call of VoiceDesign draws another voice from the same description (issue #298 of
`QwenLM/Qwen3-TTS`), so it is never used for an utterance. The descriptions are in Japanese ("Checks without a
GPU" says why no Latin word is used).

| Voice | Role | Description |
|---|---|---|
| `af1` | agent | 三十代の女性。落ち着いた明るい声で、丁寧にはっきりと、ややゆっくり話す。 |
| `am1` | agent | 三十代の男性。穏やかで少し低めの声で、丁寧にはっきりと、ややゆっくり話す。 |
| `af2` | agent | 二十代後半の女性。やわらかく親しみやすい声で、聞き取りやすく、落ち着いた速さで話す。 |
| `am2` | agent | 二十代後半の男性。明るく親しみやすい声で、聞き取りやすく、落ち着いた速さで話す。 |
| `uf1` | user | 二十代の女性。高めの明るい声で、早口で元気に話す。 |
| `um1` | user | 四十代の男性。低い声で、少しぼそぼそと、普通の速さで話す。 |
| `uf2` | user | 六十代の女性。低めの落ち着いた声で、ゆっくり話す。 |
| `um2` | user | 二十代の男性。明るい声で、早口で話す。 |
| `uf3` | user | 十代後半の女性。かわいらしい高い声で、普通の速さで話す。 |
| `um3` | user | 七十代の男性。しわがれた声で、ゆっくりと話す。 |

The reference of an agent voice says 「こんにちは。今日もゆっくりお話ししましょう。」 (20 morae), that of a user
voice 「すみません、ちょっと聞きたいことがあるんですけど、いいですか。」 (27 morae): 3 to 5 s, because a long
reference is decoded again with every clip and is reported to make the rate climb (issue #239). The agent's
reference does not say the name of the persona: the recognizer wrote サプ as `SUP` in the check on the CPU, which
would count as an error of every agent voice.

Recipes. `--sentences N` takes N sentences of each half (plain and kana-only; hard), spread evenly over the half.

| Recipe | Voices | Sentences | Text given to the engine | Clone | Seed | Clips in the whole matrix |
|---|---|---|---|---|---|---|
| `reference` | all | the reference sentence | as written | VoiceDesign | the place of the voice in the table above (0 to 9), the same in every run | 10 |
| `icl` | agent | both halves | as written | the model continues the reference clip and its text | 1 | 4 x 200 |
| `kana` | agent | hard | the target in hiragana | as `icl` | 1 | 4 x 100 |
| `xvec` | agent | both halves | as written | speaker embedding of the reference only | 1 | 4 x 200 |
| `seed2`, `seed3` | agent | hard | as written | as `icl` | 2, 3 | 4 x 200 |
| `user` | user | half of the plain half | as written | as `icl` | 1 | 6 x 50 |

- The whole matrix (`--sentences 100 --agents 4 --users 6`): 3,110 clips, 66,866 morae, about 2.6 hours of audio
  at 7.25 morae a second. The smoke run (the defaults: 8 sentences of each half, `af1` and `uf1`): 62 clips,
  1,295 morae, about 3 minutes of audio. `--agents 2` halves the matrix (1,708 clips).
- What each comparison answers. `icl` against `xvec`: which way of cloning reads better and holds the rate.
  `icl` against `kana` on the same hard sentences: whether writing a fixed reading in kana is what the pipeline
  should give the engine (the "reading" that spec 03 fixes at script time). `icl`, `seed2`, `seed3`: how many
  hard sentences pass at the first try, within two and within three, which is the "re-synthesize, drop after 3
  tries" of spec 03. The agent voices against each other: which of them stays in the band of the rate. The six
  user voices: whether descriptions of age, pitch and pace give voices that differ in rate and stay intelligible.
- Not in the matrix, to keep it inside the planned 10 USD: `non_streaming_mode=False` (reported to drift), a
  lower temperature, the whole sentence in kana, English descriptions, the 0.6B Base checkpoint (not on the
  volume).
- The user-voice recipe that the decision record has to name (how many voices, from which descriptions, and
  their split between `train`, `dev` and `sealed`, so that decision 0026 holds: a user voice is a speaker and
  lives in one split) is written from the six user voices of this run. The six are no part of the later voice
  bank.

## Method

Two jobs, one after the other, from one command (`scripts/tts_bakeoff.py::bakeoff`). The logic is in
`saplex.cloud.tts_bakeoff`; the calls into the package are in `saplex.datagen.tts`, where M1-04 will use them.

**Synthesis.** For every voice the reference clip, then every recipe of the voice in batches of 16 sentences,
the shortest first. Every call is guarded as follows; the reasons are from the source of `qwen-tts` 0.1.1
(`qwen_tts/inference/qwen3_tts_model.py`) and from issues of `QwenLM/Qwen3-TTS`.

| Argument or step | Why |
|---|---|
| `language="Japanese"` | compared with the language names of the checkpoint; `"ja"` raises, and no language means automatic detection |
| `max_new_tokens = int(12.5 * (morae / 4 + 2))` of the longest text of the batch | the checkpoints set 8,192 frames, 655 s. A call that never writes the end of speech (about 1 in 200, issue #118) runs to the limit and holds its batch. A clip that reaches its limit is counted (`At the limit`) and never passes |
| `non_streaming_mode=True` in the clone | the default of this one method is `False`, with which the rate is reported to climb inside a clip (issue #239) |
| `attn_implementation="sdpa"` | flash attention is not installed, and users report NaN logits with it on Base |
| `torch.manual_seed` before every call | the package has no seed argument and ignores `seed=` without an error. The seed of a batch is 1000 x the seed of its recipe + the index of its first sentence |
| one batch made twice | a clip is the same again only with the same seed, the same texts in its batch and the same environment; the run says whether its first batch came out the same (`the same samples`) |
| the sample rate is checked | the code expects 24 kHz, 1,920 samples a frame |

The job stops between two batches after four fifths of `--minutes` and keeps what it has, and it writes
`synthesis.json` again after every batch. So neither a run that is too slow nor a job that the provider takes
away (the GPU is preemptible, and a run id is attempted once) loses the clips that were paid for:
`measure --run <id>` hears such a run later. A clip is a mono PCM16 file at 24 kHz below
`/runs/M1-03/<run id>/<recipe>/<voice>/<sentence id>.wav`. **The audio stays on the volume.**

**Recognition.** Every clip of at least 0.5 s (the package takes no shorter one) goes through Qwen3-ASR
(`language="Japanese"`, at most 128 tokens) and, with the text that the engine was given, through the forced
aligner, in batches of 16. The job returns the transcript and the start and end of every word.

**Numbers.** Computed where the command runs, from the transcripts, the word times and the fixture
(`saplex.cloud.tts_bakeoff.numbers`, `summary`).

## Metrics

| Metric of the task | Column | Definition | Limit |
|---|---|---|---|
| Kana CER | `Kana CER` (+ median, 95th percentile, share above 0.10 and 0.20) | edit distance between `to_kana(transcript)` and the script's reading (`reading` without brackets, else `to_kana(display)`), over the kana of the reading; micro-average | the transcript has kanji, so its kana are the dictionary's guess, not what was said: see below |
| | `Kana CER against the dictionary reading` | the same against `to_kana(display)` | 0 means "the recognizer wrote the sentence back", not "the reading was right" |
| | `CER as written` | `saplex.text.cer` between the transcript and the text, punctuation removed | counts 下さい for ください and a digit for a kanji numeral as errors |
| Kana-direct error rate | - | **not measured** | needs a recognizer that writes kana. Qwen3-ASR writes kanji; `sbintuitions/kana-whisper` is not on the owner's list and was not downloaded |
| Misreading rate on 100 hard sentences | - | **not measured** | the same reason. In its place, a weak signal: `Written back` (the transcript has the target as written), `Reading in the kana` (the kana of the transcript have the target's reading: only where the recognizer wrote kana or the dictionary agrees), `Neither` |
| Speed | first lines of a run | seconds of synthesis over seconds of audio (real-time factor), clips an hour, USD for an hour of audio at list price; memory at the peak on the GPU and on the host | one GPU type, one batch size |
| Rate stability | `Morae a second of speech, all clips together`, `Median / deviation of the clips`, `Clips in the band` | morae of the reading over the sum of the times of the words (forced aligner): the pauses between words do not count, as in the plan, whose rates are "counted over speech only". Band: 7.0 to 7.5 for an agent voice, 6.5 to 9.5 for a user voice (design-plan 5.3) | the aligner's grid is 80 ms: on a clip of 2 s one step is 4% of the rate, more than the ±3.4% of the agent's band. The pooled figure and the deviation are the ones to read; the share in the band is noisy on short clips. Nobody checked by ear where the aligner ends a word before a pause |
| | `With the pauses` | morae over the time from the start of the first word to the end of the last, all clips together | depends on the commas of the sentences |
| | `Second half over first half` | the rate of speech in the second half of the morae over that in the first, for clips of 30 morae or more | 62 of the 200 sentences are that long. The last mora before a comma is long, so a sentence with its commas in the first half is above 1 without any drift (1.23 to 1.37 for one sentence in every recipe of the check on the CPU): compare recipes on the same sentences, do not read the figure against 1. The aligner times the words it is given whether or not they are said |
| | `Similarity to the reference` | cosine between the speaker embedding of a clip and that of its voice's reference, by the encoder inside Base | the model's own encoder: it shows a voice that drifts between clips, not quality |
| License | "License" | the license field of the cards and what the cards and the code say about generated audio | read, not judged: accepting terms is the owner's |

Further columns: `At the limit` (the clip ran into its frame limit), `Too short` (under `morae / 10` seconds),
`No transcript`, `Digits in the transcript` (the recognizer wrote a digit: counted as an error and shown),
`Start heard` and `End heard` (the first and the last three kana of the reading are those of the transcript: cut
endings are the failure that users report most for Japanese, issue #55), `Lead` and `Tail` (silence before the
first and after the last word), and `Pass`: not at the limit, not too short, the end heard, and a kana CER of at
most 0.10 (agent) or 0.20 (user), the gate of spec 03.

**What the kana CER cannot see.** Qwen3-ASR writes 三本 whether the clip says さんぼん or さんほん, and `to_kana`
then reads 三本 with the dictionary. So:

- A misreading that the recognizer writes with the right kanji is invisible. This is the common case, and it is
  why the misreading rate is "not measured" and not approximated.
- A right reading counts as an error wherever the dictionary reads the kanji otherwise. That holds for 46 of the
  100 hard sentences of the fixture: `to_kana("鉛筆を三本ください。")` is エンピツオサンポンクダサイ, one kana of
  13 away from the reading, 0.077, with a clip that is right. The column against the dictionary reading shows
  how much of the kana CER this is.
- `to_kana` is no reading of a kana-only text either: the dictionary takes some kana for symbols and drops them
  (`to_kana("きをつけてくださいね。")` is オツケテクダサイネ), so a `reading` in hiragana cannot be passed through
  it. The fixture therefore holds readings in katakana as pronounced, and the tests pin both cases.
- For M1-09: a gate that compares the script's reading with `to_kana(transcript)` rejects correct clips on
  counters, dates and names, at a rate that this run measures on the hard half (`Pass` of `icl` by kind).

Pitch accent is not measured by anything here.

## Commands

```
pip install -e ".[cloud]"                                      # once: the provider's client
modal run scripts/tts_bakeoff.py::bakeoff --gpu "" --sentences 1 --minutes 10        # check on the CPU: 10 clips
modal run --detach scripts/tts_bakeoff.py::bakeoff                                   # smoke run on the L4: 62 clips
modal run --detach scripts/tts_bakeoff.py::bakeoff --sentences 100 --agents 4 --users 6 --minutes 150    # full run
modal run scripts/tts_bakeoff.py::measure --run <run id>       # the recognition again, for the clips of a run
modal run scripts/tts_bakeoff.py::tables --run <run id>        # no job: the tables of a run again
```

| Command | Expected time in the two jobs | Expected list price | At most | Success |
|---|---|---|---|---|
| check on the CPU | 7 to 8 minutes (measured) | $0.07 to $0.08 | $0.12 (`--minutes 10`) | the section of a run with `synthesis on cpu` and `6 of 6 batches, 10 clips` |
| smoke run | 3 to 6 minutes | $0.05 to $0.11 | $0.28 (`--minutes 15`, the default) | prints `run <id>: 62 clips, 1.06 USD an hour at list price, at most 0.28 USD for the two jobs`, then a section that begins ``Run `<id>`: synthesis on `NVIDIA L4` `` with `6 of 6 batches, 62 clips`, four tables, and a last line `The whole matrix has 66866 morae against the 1295 of this run: about ... s of synthesis and ... s of recognition, $...` |
| full run | 20 to 60 minutes; not known before the smoke run | $0.35 to $1.06 | $2.66 (`--minutes 150`) | the same with `3110 clips` in the first line, `212 of 212 batches`, four agent voices and six user voices in the tables, and no last line |

- "At most" is the list price of the request over `60 x minutes + 60` seconds: the timeout of the synthesis job is
  `--minutes`, and the recognition job gets what is left until `--minutes` after the start of the command, at
  least 60 s. The request is the limit, so a job cannot use more per second. Not counted: the start of the two
  containers before their timeouts begin (the pull of the image and the boot), which is billed too.
- The expected times were written before any run on a GPU. Known from the check on the CPU: the hashes and
  the loads of a job take well under a minute, and the recognition is short. Not known: the real-time factor of
  the synthesis on an L4 with 4 cores. Users report 0.5 to 2 for single calls on other GPUs, and the loop is bound
  by the CPU, so a batch of 16 should cost little more than one clip. If it does, the 212 batches of the whole
  matrix take 15 to 30 minutes. If a batch gains nothing, 2.6 hours of audio do not fit the 120 minutes that the
  synthesis gets, and the run stops there with what it has.
- The smoke run is the same code path as the full run with smaller numbers. Its last line extrapolates by the
  seconds a mora. **Set `--minutes` of the full run from it**: twice the estimate of the two jobs together, and
  not above 150. If the estimate is above 75 minutes, cut the matrix with `--agents 2` (1,708 clips).
- If the full run prints `N of 212 batches (stopped at the deadline)`, the clips that were made are measured and
  kept; nothing is made again, because a run id is synthesized once.
- If the command loses its terminal after the synthesis, `measure --run <run id>` does the rest (the run id is in
  the first line; `modal volume ls saplex-runs M1-03` lists the runs). A recognition that fails costs its own
  time only: the clips stay.
- The printed section is Markdown for "Smoke run" and "Results" below.

## Checks without a GPU

Six function runs on the provider, none with a GPU, each with a timeout of 10 minutes (2026-12-03; the run ids
carry the UTC date). They cost $0.16 at list price for their seconds in the job.

| # | What ran | Host | In the job | Result |
|---|---|---|---|---|
| 1 | a throwaway function in the image of the synthesis (not in the repository) | 4 cores, 8 GiB | 39.8 s | below |
| 2 | `bakeoff --gpu "" --sentences 1 --minutes 10`, synthesis of run `20261204T052330Z` | 8 cores, 32 GiB | 328.5 s | 10 clips, 6 of 6 batches |
| 3 | the recognition of that run | 8 cores, 32 GiB | 64.5 s | 10 transcripts with word times |
| 4 | `measure --run 20261204T052330Z --gpu ""` (after `tables --run`, which starts no job) | 8 cores, 32 GiB | 50.0 s | the same tables as run 3 |
| 5 | `bakeoff --gpu "" --sentences 1 --minutes 10` with the code as committed, synthesis of run `20261204T053618Z` | 8 cores, 32 GiB | 385.4 s | 10 clips, 6 of 6 batches |
| 6 | the recognition of that run | 8 cores, 32 GiB | 53.1 s | 10 transcripts with word times |

**The image and the files (run 1).** `qwen-tts` 0.1.1, `torch` 2.8.0, `torchaudio` 2.8.0, `transformers` 4.57.3,
`tokenizers` 0.22.2. `import qwen_tts`, `import sox` and `import torchaudio.compliance.kaldi` succeed; the program
`sox` is not in the image, which the package answers with a warning and nothing else. Both checkpoints have their
`speech_tokenizer/model.safetensors`, and their files match `locks/models.json` (16.2 s for the hashes).

**The pre-tokenizer (run 1).** The package loads its tokenizer with `fix_mistral_regex=True`, and transformers
4.57.3 then gives a tokenizer that is loaded from a folder another pattern for splitting words than the same
tokenizer loaded by its hub id. The check tokenized 314 texts, wrapped as the package wraps them (the 200
sentences, the 100 hard ones with the target in kana, the two reference texts in both wrappings, the ten
descriptions; 6,638 tokens), with both patterns and through the package's own processor, for both checkpoints:
**no text differs**, and the processor gives the ids of the tokenizer with the flag. An English control sentence
with "iPhone" and "MacBook" does differ, so the check can see a difference. This is why the descriptions are
Japanese. The agent's reference text was shortened after this run (the name was removed, see below); the new
text has only words of the old one and was not tokenized again.

**The whole path on the CPU (runs 2 to 6).** Both jobs run with the real checkpoints in float32: 10.7 to 11.6 s
for the hashes and 12.1 to 15.8 s for the two loads of the synthesis, 8.5 to 10.7 s and 16.5 to 20.6 s for the
recognition; 23.6 GiB on the host at the peak of the synthesis. The synthesis has a real-time factor of 6.5 and
8.4 on 8 cores, which says nothing about the L4. The first batch, made twice with one seed, has the same samples
in both runs. `measure` and `tables` read what the jobs left on the volume, and the second recognition of the
same clips gives the same tables.

What the ten clips of each run showed about the method (two sentences, `h001` and `p001`; nothing about quality):

- Every clip of a sentence came back as written (`CER as written` 0.000), and the kana CER of `h001` (鉛筆を三本
  ください。) is 0.077 in all five recipes: the dictionary reads the transcript's 三本 as サンポン. The clip of the
  recipe `kana`, which was given さんぼん, is transcribed 三本 too. Both are what "Metrics" says the kana CER
  cannot see.
- The recognizer wrote the first reference text of the agent, 「こんにちは、サプです。…」, as `こんにちは、SUPです。`
  (kana CER 0.115, no pass). The name was taken out of the reference text for that reason.
- The aligner leaves the pauses out of its words (ね ends at 0.80 s, 今日 starts at 1.36 s), so the rate is
  computed over the times of the words. The first version of the code divided by the whole span, which counts
  a pause at a comma as slow speech.
- `Second half over first half` is 1.23 to 1.37 for `p001` in every recipe and run: its two commas are in the
  first half. The column compares recipes; it is no absolute measure.
- The reference clip that VoiceDesign made of `af1` in run 5 is 6.0 s long and its last word ends at 3.52 s: 2.5 s
  without a word at the end (`Tail` of the line `reference`). In the recipe `icl` the model continues the
  reference, so a reference like this one is something to look for in the smoke run before the voices are chosen.
  The code uses the reference as it comes.
- With two sentences the rates of the five recipes of `af1` in run 5 go from 7.2 to 9.0 morae a second of
  speech. Two sentences decide nothing; it is the reason why the matrix has 200.

## Smoke run

Not run yet. The section that the smoke run prints goes here, with what it took and what was billed.

## Results

Not run yet. The section that the full run prints goes here: the first lines (speed, memory, the batch made
twice) and the four tables, whose heads are:

| Recipe | Voice | Clips | At the limit | Too short | No transcript | Digits in the transcript | Kana CER | Median of the clips | 95th percentile | Above 0.10 / above 0.20 | Kana CER against the dictionary reading | CER as written | Start heard | End heard | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

| Recipe | Voice | Clips with word times | Morae a second of speech, all clips together | With the pauses | Median / deviation of the clips | Clips in the band | Second half over first half, median (clips) | Lead s, median / longest | Tail s, median / longest | Similarity to the reference, mean | Lowest |
|---|---|---|---|---|---|---|---|---|---|---|---|

| Recipe | Kind | Clips | Digits in the transcript | Kana CER | Kana CER against the dictionary reading | Targets | Written back | Reading in the kana | Neither |
|---|---|---|---|---|---|---|---|---|---|

| Voice | Sentences with three tries | First try | Within two | Within three |
|---|---|---|---|---|

| Metric of the task | Result |
|---|---|
| Kana CER | |
| Kana-direct error rate | not measured: no recognizer that writes kana is on the owner's list |
| Misreading rate on the 100 hard sentences | not measured: the same reason |
| Speed | |
| Rate stability | |
| License | Apache-2.0 on both cards; no term on generated audio ("License") |
| Accent and naturalness, 30 samples by ear | not done: nobody listened ("Listening backlog") |

## License

- Both cards say `license: apache-2.0` at the pinned revisions (read on 2026-12-03, `docs/reports/M0-09-models.md`),
  neither is gated, and the package `qwen-tts` 0.1.1 and its repository are Apache-2.0. Qwen3-TTS is on the
  owner's list of confirmed models.
- The cards and the code say nothing about audio that the models generate, about voices made with VoiceDesign, or
  about a dataset made of such audio. Users asked exactly that in the issues #388, #375 and #385 of
  `QwenLM/Qwen3-TTS`, which were open without an answer of the project when this was written, and in #353, which
  was closed for inactivity.
- Spec 08 lists Qwen3-TTS as "Apache-2.0 | data generation and checks" and leaves the confirmation of every
  license before a public release to the human. Whether the silence of the cards is enough for training the
  talker on this audio and for releasing weights trained on it is the owner's to say ("For the owner").
- No preset speaker of the CustomVoice checkpoints is used and that checkpoint is not on the volume: every voice
  is designed from a description, and no real speaker is cloned.

## What nobody checked

- **No human listened** to a clip. Accent, naturalness, a voice that sounds wrong, and whether a description
  gave the voice it describes are unknown, whatever the tables say.
- **Pitch accent** cannot be checked by a recognizer or by the aligner. The ten `accent` sentences are for a
  listener only.
- **No native speaker checked the 200 sentences or the 100 readings.**
- The agreement of two recognizers is not measured. The second one among the confirmed models would be the
  frozen thinker (`saplex.cloud.japanese.transcribe`): it needs the thinker's image and an H200 ($5.88 an hour
  with 8 cores and 64 GiB), and it writes kanji like Qwen3-ASR, so it sees no reading either. The clips stay on
  the volume, so it can hear them later without a new synthesis; the budget of this task goes to seeds and
  voices.

## For the owner

1. **A recognizer that writes kana.** `sbintuitions/kana-whisper` (card: `license: mit`, 3.2 GB, not gated; not
   on the list) would give the two metrics that are "not measured": the kana-direct error rate, and with it the
   misreading rate on the 100 hard sentences, for these clips (they need not be made again: a second recognition
   job reads the same files). It is also what the gate "log the error from kana-direct recognition" of spec 03
   needs in M1-09. Accept its terms and allow the download?
2. **A second engine.** With one candidate this is a qualification of Qwen3-TTS, not a comparison. The first to
   compare would be `Zyphra/ZONOS3-Mini` (card: `license: apache-2.0`, "Model weights are released under Apache
   2.0", Japanese among its languages, and a speaking-rate control, which Qwen3-TTS lacks); then
   `Aratako/Irodori-TTS-v4.1-Small` (`license: mit`, with ethical restrictions on the card and watermarked
   output) and `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` (`license: apache-2.0`, with a disclaimer "for academic
   purposes only" on the card). None is on the list. Worth confirming one only if Qwen3-TTS misses the gates.
3. **Generated audio.** Is the absence of any term on generated audio ("License") acceptable for training the
   talker and for a later release of weights trained on it?
4. **Listening.** If only one thing is heard: the agent voice on the ten `accent` sentences.

## Listening backlog

Per agent voice 30 clips of the recipe `icl`: the ten `accent` sentences (`h091` to `h100`), the ten other
sentences with the highest kana CER, and ten spread over the rest. The run prints the ids under "To hear"; the
paths are on the volume `saplex-runs`:

```
modal volume get saplex-runs M1-03/<run id>/icl/<voice>/ <local folder>          # the 200 clips of an agent voice
modal volume get saplex-runs M1-03/<run id>/reference/<voice>/reference.wav <local folder>
modal volume get saplex-runs M1-03/<run id>/user/<voice>/ <local folder>         # the 50 clips of a user voice
```

Why: accent and naturalness are the two things of the task that only an ear can judge, and the choice between
the agent voices rests on them once the numbers are close.

## What this changes in the specs

Nothing yet. Spec 01 names the new modules and the extra `tts`. With numbers, the second pass states in spec 03
which text form the engine is given, how the kana CER gate treats the dictionary's readings, and the engine and
voices in the decision record.

## What remains unknown

Everything that the two runs measure, and after them: whatever only an ear can judge; the misreading rate; how
a second engine compares; whether Qwen3-ASR on the GPU in bf16 writes what it writes on the CPU in float32; how
the engine behaves on backchannels of one to three morae and on utterances with a thinking pause (M1-04).

## Spend

Planned: 10 USD (`docs/reports/costs.md`). So far: the six runs without a GPU, $0.16 at list price for their
seconds in the job; the billed amount is entered in `docs/reports/costs.md` when the task ends. The two runs on
the L4 are bounded at $0.28 and $2.66.
