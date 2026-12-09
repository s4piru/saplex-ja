# M7-C1: the settings of stage C, their smoke and the projected arms (no arm has run)

Smoke on one H200 on 2026-12-09: 10 updates of each stage with `--v2 --seed 1` on the data of
`configs/data/user_side_mix.json`, one after the other from the Mimi pack of 1b `M4-03/20261208T060151Z` (also the
`--anchor`); the student row from `M7-B11/20261209T181846Z/model-000750.pt`, which stands in for its 1b. Runs under
`/runs/M7-C1/`. Billed under the tag M7-C1: $3.24 (seven jobs). Settings: spec 04, "Stage C of plan v2".

| Stage (ear) | Run | `fits` peak, GiB of 140: records / 1b questions / streams | Seconds an update: stage / 1b | Updates: stage / 1b | KL to the pack of 1b before the first update, nats an id |
|---|---|---|---|---|---|
| 2 (Mimi) | `20261209T224517Z` | 93.2 / 76.4 / none | 0.46 / 1.10 | 8 / 2 | 0.000 (the model is the pack) |
| 3a (Mimi) | `20261209T224851Z` | 96.4 / 76.4 / none | 0.70 / 1.08 | 8 / 2 | 0.116 |
| 3b (Mimi) | `20261209T225203Z` | 93.3 / 77.3 / none | 3.25 / 6.43 | 8 / 2 | 0.064 |
| 4a (Mimi) | `20261209T225612Z` | 93.2 | 3.41 | 10 / none | no table `[v2]` |
| 4b (Mimi) | `20261209T230012Z` | 99.0 | 3.35 | 10 / none | Basis off |
| 3b (student) | `20261209T231421Z` | 94.0 / 77.5 / 87.6 | 4.02 / 8.05 | 8 / 2 | 0.000 (the model is the pack) |

- The limit of `fits` is 0.8 of the GPU (112 GiB); no update was left out. A job loads in 138 to 285 s.
- Seconds are of the update alone (`drawn`; 4a and 4b: the log); with the making of the batches an update takes
  0.64 s in 2, 4.03 s in 3b and 5.64 s in the student's 3b. An update of 1b in 3b has six micro-batches.
- With seed 1, steps 3 and 8 of the first ten are updates of 1b; of every 1,000 updates exactly 150 are (tested).
- The KL of 3a and 3b is what ten updates before moved the answers; a run from the pack stops above 1e-4.
- The student's run left out 48 windows of the read-out with a recording of a dev question. A first student run
  (`20261209T225931Z`, same numbers within 2%) ran before that rule; its pack is not to be used.

## Projected arms of C1 (a quarter: 750, 844, 375, 250, 250 updates; a checkpoint and a pack every 62)

Mean seconds an update at 15% updates of 1b, batches included: 0.60, 0.79, 3.86, 3.41, 3.35 (Mimi); the student
1.40 times that (measured in 3b alone). H200 at $6.39 an hour and $0.09 a job to start. Evaluation at the prices of
M7-A2: timing check (E11 80 conversations, E1 100, E4 60) $13.3; E3 138, E2 60, E5 60 $11.1.

| Arm | Trains | Hours | Training | Evaluation | Total |
|---|---|---|---|---|---|
| Mimi | 2 to 4b from `M4-03/20261208T060151Z` | 1.4 | $9.5 | timing check $13.3 | $22.8 |
| Student | 2 to 4b from B4's 1b | 2.0 | $13.3 | timing check, E3, E2, E5 $24.4 | $37.7 |
| Second mix (student) | 3b to 4b from the student's 3a | 1.4 | $9.3 | as the student $24.4 | $33.7 |
| All | | 4.8 | $32.1 | $62.1 | $94.2 of $100 |

- It fits with nothing to spare: a third mix or an arm with the Basis records ($34 each) does not. If the bill runs
  ahead, the plan's order leaves E3, E2 and E5 of the second mix out first: $83.1.
- Not in the numbers: the writing of the packs; 2 and 3a in whole, as the plan's price list reads (plus $6.0 for
  the Mimi arm, $8.4 for the student); the evaluation of a student pack through the engine. From ten updates a stage.
