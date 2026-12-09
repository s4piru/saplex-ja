# M7-A3 A voice-diverse user side: tools and pilot

Tools: `saplex.datagen.augment`, `saplex.datagen.user_side`, `saplex.cloud.user_side`, `scripts/user_side.py`
(spec 03, "User side"). This is a pilot, not the data: no training run has read these sets, and no human listened.

## The three pools

| Pool | Pilot set (volume `saplex-runs`) | Records | Audio |
|---|---|---|---|
| processed synthetic | `M7-A3/20261209T034208Z`: shards 0 to 3 = 50 training records each of `M2-04/20261206T112234Z` (single turns), `M2-04/20261206T073125Z` (3b), `M4-01/20261207T033302Z` (4a), `M4-02/20261207T073633Z` (4b); 26 voices | 200 | 3.51 h |
| real, single turns (1b, 2, 3a) | `M7-A3/20261209T035429Z`: 61 Common Voice, 29 ReazonSpeech; 47 labels | 90 | 0.35 h |
| real, dialogues (3b) | `M7-A3/20261209T035429Z-3b`: 13 Common Voice speakers, 2 dialogues each, 3 to 5 exchanges | 26 | 0.37 h |

Plain synthetic is the sets of M1-10 to M4-02 as they are. Every record of the three sets is `train`, read back
from its shard as written, and passes `check_record`.

## Processed synthetic voices

Steps in the 200 chains: level 200, voice 145, band 106, Opus 105, gate 68, tone 53, silence 46. Qwen3-ASR heard
the first user utterance of 60 records before and after the chain; kana CER of "after" against "before":

| Chains with | Utterances | CER | Above 0.20 |
|---|---|---|---|
| all | 60 | 1.21% (39 of 3,226) | 0 |
| voice / band / Opus / gate / tone / silence | 47 / 36 / 31 / 23 / 16 / 15 | 1.34% / 1.38% / 0.82% / 1.15% / 1.49% / 0.88% | 0 |

## Real speech as user turns

| Step | Common Voice | ReazonSpeech (archive 0) |
|---|---|---|
| Supply | 3,487 speakers outside `test.tsv` and `dev.tsv`; 3,408 have 5 usable clips; 210,740 usable clips | not counted |
| Candidates fetched | 90 (18 speakers x 5) | 50 |
| Kept: heard as their sentence, speech of 1.5 to 12 s | 65 (21 too short or long, 4 not heard) | 31 (7, 12) |
| Reply of the thinker kept | 96 of 96 (27 replies written again: 25 over two sentences, 2 over 60 tokens) | |
| Agent clip passes its gates (one try) | 90 of 96 | |
| Single-turn records | 61 | 29 |

In the records the user's speech lies at -36.9 to -10.5 dBFS (median -24.5), SE 0 to 6 frames behind its end.

## Cost (list price: L4 host $1.06 an hour, H200 host $6.39)

| Job | Run | Seconds | Cost |
|---|---|---|---|
| `process` (L4; mostly numpy on its 4 cores) | `M7-A3/20261209T034208Z` | 324 | $0.10 |
| `heard_job` of it (L4) | same | 91 | $0.03 |
| `fetch` (L4; download 152 s, tables and clips 370 s in all) | `user-side/20261209T034208Z` on `saplex-data` (the same second as `process`) | 444 | $0.13 |
| `reply` (H200; both models load in 133 s, 96 replies in 39 s) | `M7-A3/20261209T035016Z` | 172 | $0.31 |
| `real` (L4: synthesis 229 s, recognition 90 s, second hearing 38 s, records 226 s) | `M7-A3/20261209T035429Z` | 583 | $0.17 |
| Checks on CPU (`M7-A3/20261209T033157Z`, three reads of the shards) | - | about 120 | $0.01 |
| **All** | | | **$0.75** |

| Per unit | Pilot | At scale (fixed parts spread) |
|---|---|---|
| Processed synthetic | $0.027 an hour of audio, $0.00048 a record (63 s); 90 MB an hour with `audio.flac` | the same |
| Real single turn | $0.0068 ($0.61 for the 90, the dialogues free; $0.38 of it are the download and the model loads) | about $0.002: reply 0.41 s of H200, agent audio 2.7 s and composing 1.2 s of L4 |
| Real dialogue (51 s) | composed in about 4.4 s of L4, $0.0013, on top of its exchanges | the same |

## A full build for stages 2 to 4b (estimate from the pilot, not measured)

| Part | Size | Cost |
|---|---|---|
| Processed: every training record of today's sets once | 16,837 records, about 218 h (8,952 single turns, 5,077 dialogues, 675 of 4a, 2,133 of 4b) | about $6; 5.6 h of one L4, less in parallel |
| Real at 0.45 of today's set sizes | 4,028 single turns and 2,285 dialogues out of about 10,300 exchanges (15,900 candidates) | about $24: fetch $1, replies $8.4 (two runs), agent audio $8.5, composing $5.8 |
| **Both** | | **about $30** |

Stages 4a and 4b get their real share from the real dialogues of 3b (as 4a reads the 3b dialogues today): a
recorded clip does not speak over an answer or give backchannels yet.

## Not done, and limits

- Decision 0077: speed change reaches recorded clips only; ReazonSpeech gives single turns only, from archive 0
  (track RS has not named the held-out archives: `HELD_ARCHIVES` is empty); a reply whose clip fails its gates is
  not made again; a dialogue of a recorded speaker is a row of independent exchanges. Decision 0076: the thinker,
  not Gemma 4, writes the replies.
- The recognizer checked the processed synthetic sample only; the recorded clips were gated before their chain.
- `mix` gives whole folders: for the pilot, one plain folder, the processed run and 12 times the real dialogues
  read 0.25 / 0.29 / 0.46. The pilot's processed run holds four sets in one folder: a build names one set a run.
- Evaluation sets must take Common Voice speakers from `test.tsv` or `dev.tsv`: any other speaker can be chosen here.
