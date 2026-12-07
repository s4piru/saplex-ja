# M2-04 Production data generation

Issue #96. What was made is decision 0053: what $180 buy, not the 12,000 dialogues of the plan. All of it is on the
volume of the runs below `M2-04/`; every id below starts with `20261206T`. No human listened.

## What was accepted

| Set | Scripts | Records | Exchanges kept | Frames | Hours | Split |
| --- | --- | --- | --- | --- | --- | --- |
| Dialogues (`--each 3 --stage 3b`) | 4,702 | 4,532 (96.4%) | 24,266 of 28,167 (86.2%) | 5,003,118 | 111.2 | `train` |
| Questions (`--each 23 --stage 1b,2,3a`) | 5,800 | 5,588 (96.3%) | 5,588 | 1,226,358 | 27.3 | `train` |

The text runs gave 354 to 370 scripts of the 471 asked (4,702 of 6,123) and 2,874 and 2,926 questions of the
3,611 asked. The third run of questions (seed 12) was not made: with the 3,364 of M1-10 there are 8,952.

## Rejection by kind and voice (`scripts/quality_report.py` over the runs of a set)

| Slice | Dialogues: utterances, rejected | Questions: utterances, rejected |
| --- | --- | --- |
| all (ordinary; no backchannel, no stop phrase) | 56,334, 1,431 (2.5%) | 11,600, 221 (1.9%) |
| the agent `a000` | 28,167, 782 (2.8%) | 5,800, 199 (3.4%) |
| the user voices | 28,167, 649 (2.3%) | 5,800, 22 (0.4%) |
| slices above 10% | `u077`: 28 of 210 (13.3%) | `u152`: 4 of 32 (12.5%) |
| first clip with a finding | 8,092 (14.4%) | 3,002 (25.9%) |
| tokens more than one frame late | 13 | 1 |

A rejected utterance is in no record. `u077` and `u152` stay in the registry (decision 0053).

## The runs (`--data` of later tasks takes `M2-04/20261206T<audio run>`)

| Text run | Kind | Scripts | Records | Audio runs (the first run of each command) |
| --- | --- | --- | --- | --- |
| `070409Z` | dialogues | 370 | 351 | `073125Z`, `073136Z` |
| `070429Z` | questions | 2,874 | 2,755 | `112234Z`, `112259Z`, `112324Z`, `112349Z`, `115026Z` |
| `072858Z` | dialogues | 369 | 356 | `132713Z`, `075453Z` |
| `072918Z` | dialogues | 355 | 344 | `133005Z`, `133030Z` |
| `072938Z` | dialogues | 355 | 342 | `134203Z`, `145122Z` |
| `072958Z` | dialogues | 369 | 350 | `145450Z`, `150120Z` |
| `073018Z` | dialogues | 365 | 350 | `075514Z`, `132839Z` |
| `073038Z` | dialogues | 365 | 350 | `151455Z`, `151520Z` |
| `073058Z` | questions | 2,926 | 2,833 | `112439Z`, `112504Z`, `112529Z`, `112655Z`, `112720Z` |
| `075149Z` | dialogues | 359 | 349 | `152049Z`, `152415Z` |
| `113349Z` | dialogues | 360 | 347 | `153045Z`, `153110Z` |
| `121138Z` | dialogues | 363 | 352 | `165737Z`, `170104Z` |
| `130201Z` | dialogues | 362 | 349 | `171035Z`, `171201Z` |
| `130428Z` | dialogues | 354 | 348 | `171327Z`, `172057Z` |
| `130453Z` | dialogues | 356 | 344 | `172727Z`, `172853Z` |

## Cost and what later code needs

- Billed under the tag M2-04: **$131.66** of the planned 180, $0.013 a record.
- The provider took L4 containers away many times on 2026-12-06: `records` now goes on from the clips a run kept
  (`patient`, `unsettled` in `scripts/tts_bakeoff.py`), and the later commands ran with `--gpu A10`.
- The workspace runs 10 GPU containers at a time; the commands were started from a queue, two for a text run.
- Reading all shards of the set takes about 40 minutes on a CPU (`train_thinker.py::turns`).
