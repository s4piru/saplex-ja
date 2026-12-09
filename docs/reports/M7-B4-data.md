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
| After the overlap check | 220 (57% of draws) | 125 (71%) | 10 (71%) |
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
clips per speaker are taken: with `each` 4 the supply is 7,652 clips (a larger `each` has fewer speakers: not
measured), so a full build asks `--real 0.15`, not 0.45, unless a speaker may give many clips.

## Cost at list price and seconds per unit (L4 $1.06 an hour, H200 $6.39)

| Job | Pilot | Per 1,000 | Full build (34,000 synthetic + 6,000 recorded) |
|---|---|---|---|
| Fetch + gate recorded (L4) | 532 s, $0.16 | fixed 380 s + 0.5 s a candidate | 12,000 candidates: 1.7 h, $1.9 |
| Answers (H200) | 195 s ($0.35): load 143 s, 0.15 s a text | $0.27 | 40,000 texts: 1.7 h, $11 |
| Speech (L4): clone 4.59 s a clip, reference 13 s a voice | 931 s + 314 s | $1.35 | with 7% retries 47 h, $50 |
| Recognizer (L4) | 0.50 s a clip | $0.15 | 5 h, $5.4 |
| Chain, Mimi, folders (L4) | 138 s for 312 | 0.29 s an utterance, $0.09 | 40,000: 3.2 h, $3.6 |
| **Pilot A / full build** | **$1.54** | | **about $72** |

Pilot B: $0.71; both: about $2.3. With 3 GPU containers at a time the full build takes about 22 h (speech 16 h);
with 8, about 9 h. Not tried: a larger TTS batch.

## Not done

- No 1b training, loss weights, early stopping or swap test (phase 2); no second hearing of processed audio (A3:
  1.2% CER). The limit of 7 Common Voice downloads a day stopped a pilot with recorded turns (run B has none).

## Follow-up: real share 0.30, supply, speech cost (round 2, about $3.5)

| Item | Value |
|---|---|
| Recorded survival (ReazonSpeech pilot, 2 archives, 112 asked) | heard as written 0.66, overlap 0.90, answer repeats details 0.87 (earlier run), about 0.52; `EXTRA` now 2.0 |
| Why 0.51 before | the recognizer gate (not heard) is the main loss; the overlap check dropped 29%, mostly common words (日本, 横浜, 小林) that are keys of the real sets; now only whole sentences of real sets are held and a number inside a longer number is another number: 10% dropped |
| Overlap on synthetic questions | 12% of draws refused (was 43%) |
| Supply | Common Voice: 20,819 detail clips from 3,487 speakers (1,913 with 4 or more); `--each 0` picks the smallest of 4,8,16,32,64,128 that gives the clips wanted. ReazonSpeech: 75,426 of 620,052 table sentences have a detail; archives are read in turn (`--archives`, 0 = as many as needed); an archive that does not download is left out (archive 2 failed with IncompleteRead) |
| TTS batch on the L4 | A3 pilot 4.59 s a clip at 16; now 16: 1.96 s, 24: 1.48 s, 32: out of memory. Gate pass 125/138 (16) vs 126/138 (24): same. Adopted 24 (`SPEAK`) |
| Speech cost | 1.48 s speech + 0.5 s recognizer a clip on an L4: about $0.58 per 1,000 clips (was about $1.4) |
| Downloads | fetched clips stay on the private volume (`user-side/<run>`); `--clips <run>` builds from them with no download |
| Number gate (recheck) | 1 of 607 gate-passing clips of the four pilots stated another number (17箱 heard as 77箱); with `fresh.heard` `regate` keeps 193 of 194 clips of pilot 20261209T054946Z |

## Synthesis out of memory (build `20261209T083652Z`, died 11:55Z)

| Item | Value |
|---|---|
| Cause | `tts.clone` batch 24 of the longest questions: the codec decoder asked 2.0-2.4 GiB with 15-16 GiB allocated and 3-6 GiB held unused |
| Measured (L4, both checkpoints, clips of 310 frames; 5 min, about $0.10) | 6: 10.75 GiB, 12: 13.66, 24: 19.47, 32: out of memory; 7.84 GiB + 1.6 MiB a clip and frame |
| Synthetic questions (morae) | median 64, p90 91, max 139 (frame limit 225, 309, 459) |
| Fix | largest batch first; split at clips x limit > 6,000 (worst about 17.2 GiB) or on out of memory; `expandable_segments`; a job started again goes on from `synthesis.json` / `recognition.json` |
| Mimi (pack) | streams 10 s calls of 16 waves: memory does not grow with length; no change |
