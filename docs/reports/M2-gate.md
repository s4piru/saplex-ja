# M2 gate review

Written on 2026-12-06 (UTC) by the coding agent. **Verdict: approved by the coding agent under the owner's
delegation (`docs/decisions/0047-m2-gate-approved.md`), with two of three conditions not met; the owner can
overturn it.** No human listened to any answer (issue #51).

## The three gate conditions (`docs/guide/M2.md`)

| # | Condition | Value | Result | Next step |
|---|---|---|---|---|
| 1 | New ear keeps >= 90% of the original ear's QA agreement; negative control drops sharply | same content in 75 of 138 answers (54.3%) on the single turns of `dev`; with the audio of another question 2 of 138 (`M2-05-ear.md`) | agreement not met, control met; decision 0044 | 1a and 1b again with the single turns of M2-04 |
| 2 | Pause within +-1 frame >= 85% on held-out single turns | 903 of 1,253 (72.1%); 75.3% with three times the updates and worse text (`M2-06-pauses.md`) | not met; decision 0045 | stage 2 again with the single turns of M2-04 |
| 3 | Half-duplex demo (offline): a spoken question gets a spoken Japanese answer | 30 of 30 questions get one; 23 of the 24 that the engine hears whole are answered on their subject (below) | met | full duplex (M3) |

## The 30 answers (in the place of listening)

Run `M2-07/20261206T024750Z`: 30 questions spread over the 138 single turns of `dev`, through the engine `paper_ja`
at real-time pace, conversations of 32 s (`scripts/run_paper.py::main`, then `hear`). The coding agent read each
text against the answer of its record.

| | |
|---|---|
| Spoken answer; the authors' stream check clean; only Japanese characters | 30 of 30 |
| Qwen3-ASR hears the thinker's text | 56 kana errors of 1,016 (5.5%); 16 answers without one |
| The engine ends the question too early (a pause of 12 frames inside it; 16 to 87 frames before the SE of the record) | 6: five answers greet without the question, one is on the subject |
| Questions heard whole | 24: 23 on the subject, 1 off (a child's swimsuit is answered as a child's lessons in maths) |
| Faults read in the 23 | an invented plant name (シンペニウム), こんにちは for こんばんは; no other |
| First sound | 6 to 7 frames after the engine ends the question; 13 to 19 (median 16) after the SE of the record |
| Frame time of the 30 conversations (a second container) | p95 62.5 to 79.5 ms, median 66.3; p99 63.6 to 84.4, median 67.9; 22 meet both numbers of the gate of M6 |

The chain is not deaf: where the engine hears the whole question, the answer is about it. The 54.3% of condition 1
count the same content as the frozen thinker's answer, which is stricter than being on the subject.

## More stage 2 data

Decided: yes, and it is the single-turn data of M2-04, not a separate run. Three times the updates on the 3,364
turns moved the pauses by 3 points and the text backwards, so the data is the limit. M2-04 ($180 planned) does not
fit under the cap in December ($139.86 billed, cap $240): it starts in a month in which it fits or when the owner
raises the cap (issue #96). Then 1a, 1b and stage 2 run again (they cost $9.76, $1.95 and $1.12 at today's sizes).

## What M2 made

| | |
|---|---|
| Thinker | wrapper, datasets, losses, trainer (M2-01 to M2-03); ear `M2-05/20261206T001701Z`; stage 2 `M2-06/20261206T005738Z` |
| Engine | `paper_ja`, half-duplex (decision 0046): 112.3 GB on the H200, D's step 14.4 ms (`M2-07-paper-engine.md`) |
| Billed under the tags of M2 | $41.62 of the planned $280 (M2-04 not started): M2-05 32.73, M2-06 5.49, M2-07 3.40 with the 30 answers (2.14) |

## Carried into M3

| Point | Where it is settled |
|---|---|
| Stage 3a starts from a stage 2 below its gate, on the 545 pilot dialogues of `train` | M3-02; its "Done when" compares with this stage 2 |
| M3-03 (stage 3b) and M4-05 (talker v1) need M2-04 | they wait with it (issue #96) |
| The half-duplex engine cuts a question at a pause of 12 frames | gone with a full-duplex thinker; until then an evaluation through the engine counts those questions apart |
| Frame p95 differs by container (71.8 to 76.0 ms in M2-07, median 66.3 here) | M6-01 measures the full-duplex engine against the gate (decision 0018) |
| The 30 answers ran under the tag and the planned amount of M2-07; this task plans no GPU | `docs/reports/costs.md` |
