# M7-B4 phase 1: the data of the new 1b (builder and pilot)

Code: `scripts/fresh_questions.py` (`build`, `texts`), `saplex.datagen.details`, `saplex.datagen.fresh` (spec 03,
"Fresh questions for stage 1b"; decisions 0088, 0089). Pilot runs on `saplex-runs`: `M7-B4/20261209T054946Z` (400
utterances asked, 24 voices) and `M7-B4/20261209T064106Z` (60, no recorded turns, 8 voices, jobs of 25 clips in
waves). No human listened; no training run has read these folders.

## Texts at 40,000 (CPU, 15 s; checked against fact test v2 and the six stored sets of Common Voice)

| Measure | Value |
|---|---|
| Unique texts / unique frames | 40,000 / 24,647 |
| Commonest frame / commonest sentence (an ask) | 23 texts (0.06%) / 3.7% |
| Details per text 1, 2, 3 | 56%, 32%, 12% (number 57%, name 30%, time 13%) |
| Texts in minimal pairs | 13.3% (the pair differs in one detail, kept as `pair.changed`) |
| Draws refused by the overlap check | 30,568 (43% of draws; short numbers and hours of the evaluation are most of them) |
| Overlap of the 40,000 with the evaluation | 0 (`fresh.guard` passes; it raises on any name, number set or template) |

## Pilot yields (run `...054946Z`)

| Step | Synthetic | Common Voice | ReazonSpeech |
|---|---|---|---|
| Texts, or candidates asked | 388 draws, 220 texts | 212 | 24 |
| Heard as written, 1.5-12 s | - | 175 (19 length, 18 not heard) | 14 (1, 9) |
| After the overlap check | 220 (57% of draws) | 125 of 175 recorded (both sources 135 of 189) | 10 |
| After the answer check (every detail repeated) | 203 (92%) | 109 (87%) | 9 (90%) |
| After the recognizer's gate of the audio | 194 (96%; 190 at the first try) | 109 | 9 |

312 utterances in `train-000` (304) and `dev-000` (8), 0.71 h. By kind: real 118 (37.8%), processed 104 (33.3%), plain 90
(28.8%) against 0.45 / 0.30 / 0.25: the real share is short because of the overlap check and the answer check.
Pairs: 12 pairs (24 utterances: 12.4% of the synthetic, 7.7% of all; a recording cannot be paired), one of 13 lost its
partner to the gate. Teacher answers: mean 29 tokens, 12% cut at 48. `train_thinker.uttered` reads both folders
(CPU check: every example has its audio frames and ends with the END of its answer); `meta.json` has the details.

## Supply of recorded turns (sentences of 8-60 characters with 1-3 details)

| Corpus | Sentences | With a detail | Note |
|---|---|---|---|
| Common Voice, training speakers (3,487) | 210,740 usable clips | 20,819 (9.9%) | 1,913 speakers have 4 or more (18,082 clips) |
| ReazonSpeech `medium`, whole table | 620,052 | 75,426 (12.2%) | only archive 0 is read (A3) |

A recorded candidate gives a turn with probability 0.51 (heard 0.83, overlap 0.71, answer 0.87). At most `each`
clips per speaker are taken: with `each` 4 the supply is 7,652 clips, so the real share of a full build is about
0.15 (`--real 0.15 --each 8`), not 0.45, unless a speaker may give many clips.

## Cost at list price and seconds per unit (L4 $1.06 an hour, H200 $6.39)

| Job | Pilot | Per 1,000 | Full build (34,000 synthetic + 6,000 recorded) |
|---|---|---|---|
| Fetch + gate recorded (L4) | 532 s, $0.16 | fixed 380 s + 0.5 s a candidate | 12,000 candidates: 1.7 h, $1.9 |
| Answers (H200) | 195 s ($0.35): load 143 s, 0.15 s a text | $0.27 | 40,000 texts: 1.7 h, $11 |
| Speech (L4): clone 4.59 s a clip, reference 13 s a voice | 931 s + 314 s | $1.35 | with 7% retries 47 h, $50 |
| Recognizer (L4) | 0.50 s a clip | $0.15 | 5 h, $5.4 |
| Chain, Mimi, folders (L4) | 138 s for 312 | 0.29 s an utterance, $0.09 | 40,000: 3.2 h, $3.6 |
| **Pilot A / full build** | **$1.54** | | **about $72** |

Pilot B: $0.71. All pilots: about $2.3 (with a pack job that failed at its start and was run again). With 3 GPU
containers at a time the full build takes about 22 h (speech 16 h); with 8 about 9 h. Not tried: a larger TTS batch.

## Not done

- No 1b training, loss weights, early stopping or swap test (phase 2). No second hearing of processed audio (A3: 1.2%
  kana CER). The daily limit of 7 Common Voice downloads stopped a third pilot with recorded turns (run B has none).
