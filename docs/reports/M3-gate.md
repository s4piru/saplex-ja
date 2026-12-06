# M3 gate review

Written on 2026-12-06 (UTC) by the coding agent. **Verdict: approved by the coding agent under the owner's
delegation (`docs/decisions/0057-m3-gate-approved.md`), with two of three conditions not met; the owner can
overturn it.** No human listened to any answer (issue #51).

## The three gate conditions (`docs/guide/M3.md`), stage 3b + talker v0 on the single turns of `dev`

| # | Condition | Value | Result | Next step |
|---|---|---|---|---|
| 1 | E3 turn-taking TOR >= 0.95 | 131 of 138 (0.949); 11 more turns start inside the speech | not met, by one item | M4-03 measures it again |
| 2 | E1 thinking-pause TOR <= 0.35 | 13 of 100 (0.13) | met | |
| 3 | The model answers facts stated only in the user's audio | 4 of 28 facts; the thinker's own ear 27, 23 pass | not met; decision 0055 | the ear first in M4-03 |

## E1 and E3 read together (`M3-03-3b.md`, `M3-04-evaluator.md`)

| | Stage 3a | Stage 3b | LLM-jp-Moshi-v1 |
|---|---|---|---|
| E3 TOR; turns inside the speech | 0.949; 7 | 0.949; 11 | 0.928; 36 |
| E1 TOR at that response rate | 0.07 | 0.13 | 0.47 |
| E3 audible delay p50 / p90 | 0.64 / 0.80 s | 0.56 / 0.80 s | 1.04 / 3.52 s |
| E7 B / A (the gist of the answer) | 0.94 | 1.10 | |
| Dialogues of `dev`: SE F1, SS F1 | 0.203, 0.712 | 0.542, 0.870 | |

The model takes the turn in time and holds back in a thinking pause, about as well after 3b as after 3a, and
3b gives it the turns of a dialogue. It hears the subject of a sentence and not its words.

## What M3 made

| | |
|---|---|
| Thinker | two channels and Eq. 9 (M3-01), 3a `M3-02/20261206T040502Z`, 3b `M3-03/20261206T194559Z` on the 4,532 dialogues of M2-04 |
| Evaluation | E1, E3, E7 (M3-04), the fact probe (M3-03) |
| Billed under the tags of M3 | $66.41 of the planned $95: M3-02 9.36, M3-03 45.76, M3-04 11.29 |

## Carried into M4

| Point | Where it is settled |
|---|---|
| The ear does not hear new sentences, in voices of `train` too; 1b loses what 1a heard | M4-03 starts with the ear and the chain; stage 4a does not train before a model passes the probe |
| The data of M4 (M4-01, M4-02) does not depend on the ear | it starts now |
| E3 TOR one item under 0.95, the same after 3a and 3b | M4-03, with its own E3 |
| Talker v0 speaks for the 3b model; talker v1 is M4-05 | M4-05 |
