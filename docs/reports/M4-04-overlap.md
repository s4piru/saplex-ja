# M4-04 Evaluator part 2 (E2, E4, E5)

Issue #112. `saplex.eval.overlap` scores E2, E4 and E5; E4 has numbers now, E2 and E5 with the data of M4-02
(decision 0056). No human listened.

## E4, user barge-in: 60 single turns of `dev`, the question of another item spoken into the answer

| | Target (spec 06) | Stage 3b + talker v0 | LLM-jp-Moshi-v1 (moshi 0.2.13) |
| --- | --- | --- | --- |
| Items with an answer that can be interrupted | | 49 of 60 | 40 of 60 |
| Stopped, of all items | >= 0.90 | 31 (0.52) | 34 (0.57) |
| Never stopped, of the interrupted | | 18 | 6 |
| Stop latency over those that stopped, p50 / p90 | median <= 1.0 s | 2.32 / 3.92 s | 0.88 / 2.96 s |
| Stopped within 1.0 s | | 0 | 18 |
| Took the turn again behind the clip | | 25 | 33 |

- The 3b model has not seen a barge-in (stage 4a, M4-03): it stops when its answer ends or late. These are the
  numbers that 4a starts from.
- An item without an interruptible answer counts as a failure: the trigger fires only while the agent's audio is
  heard and more of the answer remains.
- The relevance of the response (0 to 5) is not judged yet.

## Runs and cost

| Run | What | Cost |
| --- | --- | --- |
| `M4-04/20261206T170231Z-moshi0.2.13` | baseline, `--plain M3-04/20261206T055543Z-moshi0.2.13`, L4 | $0.35 |
| `M4-04/20261206T223949Z` | ours, `--plain M3-03/20261206T211632Z`, the profile of the 3b model, H200 | $2.79 |

Billed to M4-04: $3.18 of the planned 6 (a first baseline run with the code of another branch failed at once).
