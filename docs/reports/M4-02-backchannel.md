# M4-02 Backchannel data of stage 4b

Issue #121, decision 0059. Monologue scripts (an ordinary exchange, a monologue of the user, a reply), each
spoken in three variants as stage 4b. Reviewed by a script over every record (stream replay, events, levels of
the two channels); `scripts/export_viewer.py` opens the shards. No human listened.
**Done when (2,000 monologue dialogues x 3 variants): not met, 893 x 3 within the $20 of the task (decision 0059).**

## Runs (volume `saplex-runs`, below `M4-02/`)

| | Run |
| --- | --- |
| Text (`generate --monologues`) | `20261207T070444Z` |
| Records of the dialogues 0, 230, 460, 690 on (`shards/000000.tar`) | `20261207T073633Z`, `20261207T073713Z`, `20261207T073753Z`, `20261207T073833Z` |

## Text

| | |
| --- | --- |
| Dialogues started, finished | 1,300, 980 (the first 920 are spoken) |
| Replies kept by the reply rules | 2,017 of 4,728 (42.7%) |
| Monologue, characters: lowest, median, highest; sentences (median) | 147, 185, 227; 6 |

## Records (all four runs)

| | |
| --- | --- |
| Dialogues spoken, with a record | 920, 893 |
| Records (3 variants a dialogue), hours | 2,679, 40.5 |
| Split `train`, `dev`, `sealed` | 2,133, 126, 420 |
| Records whose streams do not replay | 0 |
| Records with the monologue (the rest end behind the first exchange) | 2,379 (793 dialogues) |
| Monologue, s: lowest, median, highest; of 20 to 40 s | 24.9, 31.0, 37.6; all |

## Backchannels of the agent (6,449, over the monologues)

| | |
| --- | --- |
| Clause ends with one | 6,449 of 12,963 (49.7%) |
| A record with a monologue: 1, 2, 3, 4, 5 | 4, 909, 1,251, 201, 14 |
| A second of monologue | 0.087 |
| SE behind the clause end, frames: 1, 2, 3, 4, 5, 6, 7 | 344, 1,251, 1,276, 1,303, 1,293, 941, 41 |
| Label SE, tokens, SS as built; inside a turn of the agent or the last frames of the monologue | 6,449; 0 |
| Shortest time between two SE | 1.36 s |
| Agent's channel audible from 0.4 s behind the SE; silent around the SE | 6,449; 6,449 |
| Items (10 of the bank), least and most often | ええ 477, はい 692 |

## Backchannels of the user over an answer (331)

| | |
| --- | --- |
| Inside the answer, audible in the user's channel | 331, 331 |
| The answer's stream is unchanged (by construction, tested) | all |
| Items (12 of the bank), least and most often | ええ 15, わかる 36 |

## What follows

- M4-03 trains 4b on the four shards; `-v1` and `-v2` are other timings of the same dialogue and stay in the
  split of their dialogue.
- More monologues: `generate --monologues <n> --seed 1`, then `records --stage 4b --variants 3` (decision 0059).
- Billed: $18.07 of 20 (tag M4-02): text 4.1 with its smoke runs, records 14.0.
