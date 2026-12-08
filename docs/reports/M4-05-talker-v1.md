# M4-05 Talker v1

Talker v1 is candidate D after 500 + 14,000 steps on all agent audio (19,094 records of `train`, 239 h; data
`M4-05/20261207T120504Z`), text lead 3, jitter of group heads on 30% of the examples. Checkpoints:
`M4-05/20261207T134237Z` on the runs volume. Canonicalizer table: `data/talker_canon_ja.json` (518 tokens: 306 to
PAD, 212 to a twin). **No human listened**: the judgement of dates, counters and names is the kana CER of the
coverage sentences (issue #51).

One H200 each, batch 4, the rates of spec 05. `evaluate` as in M1-14 on `dev` (301 turns: 121 of dialogues, 28
single turns, 152 coverage sentences); no turn of any run was silent; first sound 3 frames after the first word
piece (median) in every run.

| Run | Steps | Job: s, USD | Kana CER, %: dialogues, single, coverage, all |
|---|---|---|---|
| lead 3, seed 0 (`20261207T121355Z`) | 500 + 4,000 | 3,961, 6.47 | 12.9, 8.1, 35.8, 22.4 |
| lead 4 (`20261207T121439Z`) | 500 + 4,000 | 3,989, 6.52 | 11.9, 8.2, 39.5, 23.6 |
| lead 5 (`20261207T121525Z`) | 500 + 4,000 | 4,016, 6.56 | 104, 91, 99.7, 101 |
| **v1**: lead 3 + 10,000, seed 1 (`20261207T134237Z`) | 500 + 14,000 | 8,656, 14.14 | **8.0**, 5.5, 26.2, 15.7 |
| talker v0 (M1-14, pilot data, 500 + 6,000) | | | 11.2 on the pilot dialogues |
| the recognizer on the recorded audio of the same turns | | | 0.7, 1.9, 3.9, 2.2 |

| Gate | Value | Result |
|---|---|---|
| Kana CER <= 8% (dialogue turns of `dev`) | 7.98% | pass |
| Dates, counters and names | coverage sentences 26.2% (35.8% after 4,500 steps) | weak; kept as the open weakness of the talker (decision 0060) |
| Speed of a step of the engine (free run, bf16, one H200) | 14.6 ms median, 15.4 ms p99 of 80 ms | pass |

Lead: 4 gains 1.0 point on dialogues and loses 3.7 on coverage sentences against 3; 5 does not learn in 4,500
steps. The lead stays 3.

Billed for the task by 2026-12-07 16:40Z: $40.38 of $80 (`modal billing report`, tag `task`).
