# M1-03 TTS bake-off

Qwen3-TTS 12Hz 1.7B (`VoiceDesign` makes one reference clip of a voice from a description, `Base` clones it),
the only candidate whose terms are confirmed. Run `20261204T100647Z` on one L4: 1,708 clips of the 200 sentences
of `tests/fixtures/tts_sentences.tsv` (100 plain or kana-only, 100 hard readings), two agent voices and six user
voices; heard by Qwen3-ASR and the forced aligner. Decision: `docs/decisions/0029-tts-engine-and-voices.md`.
No human listened. The clips: `modal volume get saplex-runs M1-03/20261204T100647Z/ <folder>`.

## Results

| Recipe (clone, text) | Voice | Clips | Kana CER | Above 0.10 / 0.20 | Pass | Morae a second (deviation) | In the band | Longest tail s | Similarity, lowest |
|---|---|---|---|---|---|---|---|---|---|
| `icl` (continues the reference) | af1 | 200 | 0.074 | 33.5% / 15.0% | 66.5% | 6.87 (0.64) | 24.0% | 0.56 | 0.982 |
| `xvec` (speaker embedding only) | af1 | 200 | 0.068 | 29.5% / 14.0% | 70.5% | 6.84 (0.56) | 27.0% | 0.48 | 0.984 |
| `kana` (hard half, target in hiragana) | af1 | 100 | 0.098 | 35.0% / 14.0% | 65.0% | 6.74 (0.62) | 12.0% | 0.48 | 0.981 |
| `icl` | am1 | 200 | 0.069 | 30.5% / 13.5% | 69.5% | 8.34 (0.61) | 8.0% | 1.12 | 0.965 |
| `xvec` | am1 | 200 | 0.076 | 32.5% / 16.5% | 67.5% | 8.52 (0.71) | 5.0% | 2.72 | 0.978 |
| `kana` | am1 | 100 | 0.081 | 33.0% / 9.0% | 67.0% | 8.25 (0.67) | 10.0% | 2.00 | 0.978 |
| `user` (`icl`, 50 plain) | six voices | 300 | 0.034 to 0.039 | 12% / 4 to 8% | 92 to 96% | 7.80 to 9.73 | 40% (um1), 90 to 100% (others) | 0.32 to 2.24 | 0.981 |

The bands are 7.0 to 7.5 morae a second for the agent and 6.5 to 9.5 for a user; a clip passes with its start and
end heard, below its frame limit and a kana CER of at most 0.10 (agent) or 0.20 (user). No clip reached its limit
and none was without a transcript.

Kana CER of the two agent voices by kind of sentence (clips), as written and with the target in hiragana:

| Kind | `icl` | `kana` | Note |
|---|---|---|---|
| plain (160) / kana-only (40) | 0.047 / 0.001 | - | the recognizer writes digits in 45 of 160: part of the 0.047 is the metric |
| name (30) | 0.163 | 0.030 | the reading is heard in 7, then 21 of 30 |
| number (30) | 0.237 | 0.192 | digits in the transcript in 18 and 16 |
| date (30) | 0.108 | 0.080 | |
| counter (50) | 0.110 | 0.094 | |
| homograph (40) / accent (20) | 0.096 / 0.010 | 0.083 / 0.003 | pitch accent is not measured by anything here |

| Other numbers | Value |
|---|---|
| A hard sentence passes at the first try, within two, within three (seeds 1 to 3) | af1 44%, 51%, 52%; am1 52%, 57%, 60% |
| Speed on the L4, batches of 16 | real-time factor 0.276, 3,488 clips an hour, $0.29 for an hour of audio; 12.6 GiB on the GPU |
| Recognition and word times | 0.29 s a clip ($0.16 for 1,708 clips) |
| Reproducibility | the first batch made twice with one seed has the same samples |
| Not measured | kana-direct error rate and misreading rate (no confirmed recognizer writes kana); the voices `af2`, `am2` (the matrix was cut to fit 150 minutes) |
| License | both checkpoints and `qwen-tts` are Apache-2.0 and confirmed by the owner; the cards say nothing about generated audio, which matters at a public release (the owner's) |

## Why the calls have their arguments (`saplex.datagen.tts`)

| Argument or step | Why |
|---|---|
| `language="Japanese"` | compared with the language names of the checkpoint; `"ja"` raises, and no language means automatic detection |
| `max_new_tokens = int(12.5 * (morae / 4 + 2))` of the longest text of the batch | the checkpoints set 8,192 frames, 655 s. A call that never writes the end of speech (about 1 in 200, issue #118) runs to the limit and holds its batch. A clip that reaches its limit is counted (`At the limit`) and never passes |
| `non_streaming_mode=True` in the clone | the default of this one method is `False`, with which the rate is reported to climb inside a clip (issue #239) |
| `attn_implementation="sdpa"` | flash attention is not installed, and users report NaN logits with it on Base |
| `torch.manual_seed` before every call | the package has no seed argument and ignores `seed=` without an error. The seed of a batch is 1000 x the seed of its recipe + the index of its first sentence |
| one batch made twice | a clip is the same again only with the same seed, the same texts in its batch and the same environment; the run says whether its first batch came out the same (`the same samples`) |
| the sample rate is checked | the code expects 24 kHz, 1,920 samples a frame |
| descriptions and reference texts in Japanese only | the package tokenizes a Latin word otherwise from a folder than from the hub id; 314 Japanese texts tokenize the same both ways |
| the agent's reference text has no サプ | the recognizer wrote it `SUP`, and the reference failed its own check |
