# M4 gate review

Written on 2026-12-08 (UTC) by the coding agent. **Verdict: approved by the coding agent under the owner's
delegation (`docs/decisions/0069-m4-gate-approved.md`), with one of three conditions not met; the owner can
overturn it.** No human listened to any answer (issue #51).

## The gate conditions (`docs/guide/M4.md`), stage 4b + talker v1 on `dev` (`M4-03-stage4.md`, `M4-05-talker-v1.md`)

| # | Condition | Value | Result | Decision |
|---|---|---|---|---|
| 1 | E4 stopped >= 0.90 | 44 of 60 (0.73); 44 of the 47 items with an answer to interrupt (0.94) | not met | released as it is; 13 items have no answer to interrupt and count as failures |
| 1 | E4 median stop latency <= 1.0 s | 1.44 s (p90 2.56 s) | not met | released as it is; the browser session of M6-01 measures it again |
| 2 | E5 continues behind a user backchannel >= 0.50 | 37 of 60 (0.62); 8 false stops | met | |
| 3 | Talker v1 kana CER <= 8% | 7.98% | met | |

## Next to M3 and the baseline

| | M3: 3b, talker v0 | **M4: 4b, talker v1** | LLM-jp-Moshi-v1 |
|---|---|---|---|
| E3 TOR; turns inside the speech | 0.949; 11 | **0.978; 6** | 0.928; 36 |
| E3 audible delay p50 / p90 | 0.56 / 0.80 s | 0.56 / 0.80 s | 1.04 / 3.52 s |
| E1 TOR in a thinking pause | 0.13 | 0.15 | 0.47 |
| E4 stopped; never stopped | 0.52; 18 | **0.73; 3** | 0.57; 6 |
| E4 stop latency p50 / p90 | 2.32 / 3.92 s | **1.44 / 2.56 s** | 0.88 / 2.96 s |
| Facts of the probe in the answers, of 28 | 4 | 4 | |

## The coupled system: 30 answers of `dev` through the engine (`M4-06/20261208T130837Z`, `run_paper.py::main`, `hear`)

| | |
|---|---|
| Answers with speech | 30 of 30 |
| Kana of what Qwen3-ASR hears against the kana of the thinker's text | 52 of 1,256 (4.1%); 14 answers without an error, 1 above 20% |
| Step of the engine offline on the H200 | p50 72.1 ms, p95 76.1 ms, p99 79.5 ms, 5 steps above 80 ms |

## What M4 made, and its bill

| | |
|---|---|
| Data | 675 records with 757 barge-ins (M4-01), 2,679 with monologues and backchannels (M4-02) |
| Thinker | the ear on Common Voice, our turns and ReazonSpeech (decision 0063), the chain to 4b `M4-03/20261208T103018Z` |
| Talker | v1 `M4-05/20261207T134237Z`; pack of both `M4-03/20261208T112843Z` |
| Evaluation | E2, E4, E5 (M4-04) |
| Billed under the tags of M4 | $299.08 of the planned $390: M4-01 25.05, M4-02 18.07, M4-03 209.43, M4-04 3.18, M4-05 40.38, M4-06 2.97 |

## Carried into M6 and behind it

| Point | Where it is settled |
|---|---|
| The engine steps in 76 ms at p95 offline, above the 68 ms of the gate of M6-01 | M6-01, through the relay |
| The stop comes 1.44 s after the user starts; the records of M4-01 cut after 0.88 to 1.36 s | an option behind the release: records with a shorter overlap, 4a again |
| The model hears the subject of a sentence, seldom its words (4 of 28 facts; CER 50.9%) | options behind the release (M5-03, the ear) |
