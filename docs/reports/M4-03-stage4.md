# M4-03 Stages 4a and 4b

Issue #122. **Done when (E4 and E5 on `dev` reported): met.** The gate values are not all met: E4 stops 0.73 of
the items (>= 0.90) after 1.44 s at the median (<= 1.0 s); E5 continues in 0.62 (>= 0.50, met). The fact probe
through the engine stays where M3 left it (4 of 28). **No human listened** (issue #51). The profile of the engine
(`configs/serve/profile_ja.yaml`) is the 4b model with talker v1: pack `M4-03/20261208T112843Z`.

## The ear (decision 0063; facts of the probe in `dev` voices, CER on 3,858 characters of Common Voice)

| Stage 1a (adapter and LoRA) | Windows, updates of 16 | Ear: facts, CER | After 1b: facts, CER | After stage 2: facts |
| --- | --- | --- | --- | --- |
| adapter alone (M3) | 110,000 clips | 23 of 28, 82.6% | | |
| L `114843Z`: Common Voice and the user's turns | 132,469; 6,000 | 24, 62.5% | 9, 63.5% | 6 |
| C `161906Z`: all of Common Voice | 289,063; 8,000 | 23, 54.6% | 9, 60.0% | 6 |
| **D `005124Z`**: ReazonSpeech `medium` added | 858,463; 15,109 of 16,000 (left at its deadline, `keep`) | 23, 68.6% | **10, 50.9%** | **8** |

The thinker's own ear in the same probe: 19 to 23 of 28 after stage 2; its CER with the LoRA of D 24.1%. The gate
"CER at most 5 points above the own ear" is 22 points away. Five recipes of 1b were tried on L before (V1 to V5).

## The chain (H200, one run each, below `M4-03/`)

| Stage | Run | Data | Updates | Seconds | Cost |
| --- | --- | --- | --- | --- | --- |
| 1b | `20261208T060151Z` | 16,000 utterances of `teach` (`20261207T141918Z`) | 1,000 | 2,511 | $4.28 |
| 2 | `20261208T064409Z` | 8,952 single turns | 3,000 | 1,609 | $2.74 |
| 3a | `20261208T071528Z` | the same | 3,375 | 2,598 | $4.43 |
| 3b | `20261208T075910Z` | 5,077 dialogues | 1,500 | 5,424 | $9.25 |
| 4a | `20261208T093012Z` | the dialogues of 3b once, the 675 records of M4-01 (757 barge-ins) eight times | 1,000 | 3,582 | $6.11 |
| 4b | `20261208T103018Z` | the data of 4a and the 2,133 `train` records of M4-02 | 1,000 | 3,476 | $5.92 |

## `dev`, the engine offline with talker v1 (`run_paper.py::evaluate`; M3 and the baseline from `M3-gate.md`, `M4-04-overlap.md`)

| | Target | M3: 3b, talker v0 | 4a | **4b** | LLM-jp-Moshi-v1 |
| --- | --- | --- | --- | --- | --- |
| E3 turns taken behind the speech, of 138; inside it | >= 0.95 | 131 (0.949); 11 | 133 (0.964); 12 | **135 (0.978); 6** | 0.928; 36 |
| E3 audible delay p50 / p90 | <= 1.0 s | 0.56 / 0.80 s | 0.56 / 0.80 s | 0.56 / 0.80 s | 1.04 / 3.52 s |
| E1 turns taken in the thinking pause, of 100 | <= 0.30 | 13 | | **15** | 0.47 |
| Facts of the probe in the answers, of 28; items without a word | | 4; 14 | (3b: 3; 12) | **4; 12** | |
| E4 stopped, of 60; items with an answer to interrupt; never stopped | >= 0.90 | 31 (0.52); 49; 18 | 42 (0.70); 47; 5 | **44 (0.73); 47; 3** | 34 (0.57); 40; 6 |
| E4 stop latency p50 / p90; stopped within 1.0 s | median <= 1.0 s | 2.32 / 3.92 s; 0 | 1.28 / 2.24 s; 9 | **1.44 / 2.56 s; 12** | 0.88 / 2.96 s; 18 |
| E5 continued behind a backchannel, of 60; false stops | >= 0.50 | | 31 (0.52); 15 | **37 (0.62); 8** | not measured |
| E2 backchannels a second of a monologue; within 0.2 to 1.0 s of a clause end; turns taken in it | | | | **0.089; 0.94; 36 in 60** | not measured |

- Missed interruptions (never stopped) fall from 18 to 3, false ones (a stop on a backchannel) from 15 to 8 with 4b.
- The stop comes 1.3 to 1.4 s after the user starts: the records of M4-01 cut the answer after 0.88 to 1.36 s of
  overlap, so a median of 1.0 s needs records with a shorter overlap. 13 of 60 items have no answer to interrupt
  and count as failures; of the 47 others, 44 stop.
- E2: the agent backchannels as often as the records (0.087 a second) and takes the turn inside 36 of 60 monologues.
- The ear hears the subject of a sentence, seldom its words: the engine answers 4 of 28 facts, as in M3.

## Cost

Billed to M4-03: $209.34 on 2026-12-08 13:05Z (planned 250, and up to 200 for the ear trials). Of it this chain
with its evaluations and those of the 4a model $63; the runs of the ear before it the rest, among them $7 for a 3a and a part of a 3b on C
that were started while D was measured and stopped when D won.
