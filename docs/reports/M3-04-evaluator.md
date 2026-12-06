# M3-04 Evaluator part 1: E1, E3 and E7 on the development set

Harness: `saplex.eval` (spec 06, "The harness"). Runs lie below `M3-04/<run id>/` on the volume of the runs, each
with `traces.json`, `result.json` and, where judged, `e7.json`. Items: the 138 single turns of `dev` of M1-10 as
they are (E3, E7) and 100 of them with a thinking pause of 0.8 to 2.0 s put in (E1). Every engine runs offline with
seed 0. Ours: `paper_ja` with the thinker of stage 3a (`M3-02/20261206T040502Z`) and talker v0, packed as
`M3-04/20261206T053830Z`, on an H200. Baseline: LLM-jp-Moshi-v1 on an L4. No human listened.

## Scores

| | Target (spec 06) | Stage 3a + talker v0 | LLM-jp-Moshi-v1 (moshi 0.2.13) |
| --- | --- | --- | --- |
| E3 turns taken behind the user's speech (TOR) | >= 0.95 | 131 of 138 (0.949) | 128 of 138 (0.928) |
| E3 turns taken inside the user's speech (`early`) | | 7 | 36 |
| E3 audible delay of the turns taken, p50 / p90 | median <= 1.0 s | 0.64 s / 0.80 s | 1.04 s / 3.52 s |
| E3 items of all with a delay of at most 1.0 s | | 120 of 138 | 61 of 138 |
| E1 turns taken from the pause to the end of the speech (TOR) | <= 0.30 | 7 of 100 (0.07) | 47 of 100 (0.47) |
| E1 items without any turn from the pause on (`never`) | | 2 | 0 |
| Turns taken behind the speech of the items of E1 | | 93 of 100 | 91 of 100 |
| E7 path B: the text says what the record's answer says | | 46 of 138 (33.3%) | 2 of 138 (1.4%) |
| E7 path A: the frozen thinker, its own ear, turn-based | | 49 of 138 (35.5%) | the same |
| E7 B / A | >= 0.85 | 0.94 | |
| Items without any text | | 3 | 0 |

- The primary metric (false take-overs on E1 at a matched response rate on E3): 0.07 against 0.47, at 0.949 and
  0.928.
- E7 is strict: the judge (Gemma 4 31B, blind to the path) asks for the same content as the answer that the frozen
  thinker wrote from the text of the question, and path A itself reaches 35.5%. The baseline chats; it was not
  built to answer questions.
- The numbers of the 3b model do not exist yet (decision 0051): the same commands give them with M3-03.

## The baseline under both packages, on the same 30 items (decision 0052)

| | moshi 0.2.2, torch 2.6.0 (the model card) | moshi 0.2.13, torch 2.8.0 (the pin) |
| --- | --- | --- |
| E3 turns taken | 29 of 30 | 28 of 30 |
| E3 turns taken inside the speech | 6 | 7 |
| E3 delay p50 / p90, items in time | 0.72 s / 3.28 s, 18 | 0.96 s / 2.64 s, 15 |
| E7 path B | 1 of 30 | 0 of 30 |
| Characters of text | 2,187 | 2,447 |

## Runs and cost

| Run | What | Cost |
| --- | --- | --- |
| `20261206T053830Z` | `scripts/run_paper.py::pack`, the files of `configs/serve/profile_ja.yaml` | |
| `20261206T054644Z` | ours, smoke: 4 items | $0.40 |
| `20261206T055112Z` | ours, 138 items (46 minutes with `open`) | $4.89 |
| `20261206T061235Z` | ours, 100 items with a pause | $3.97 |
| `20261206T055543Z-moshi0.2.13`, `20261206T061154Z-moshi0.2.13` | baseline, 138 items, and 100 with a pause | |
| `20261206T055650Z-moshi0.2.2` | baseline under the packages of the model card, 30 items | |
| `scripts/generate_text.py::judge` | Gemma 4 31B over three runs, 609 questions | |

Billed to M3-04: $11.29 of $20 (the three runs of ours at list price are $9.26 of it).
