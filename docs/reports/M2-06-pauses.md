# M2-06 Stage 2: timed answers to single questions

Runs lie below `M2-06/<run id>/` on the volume of the runs. One H200, 8 cores, 96 GiB. Start:
`M2-05/20261206T001701Z/model.pt` (the ear after 1b). Data: 3,364 single turns of the split `train` of M1-10
(those with one SE), batches of 8, LoRA 1e-4, 15 rows 1e-3. No pilot was run: the production run costs $1.12.

## Runs (`scripts/train_thinker.py::train --stage 2`)

| Run | Updates | Passes | Loss after 250, 500, 750, 1,000, last | s / update | GPU | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| overfit, 32 examples | 150 | | last 0.38 | 0.46 | 87.2 GiB | $0.32 |
| **`20261206T005738Z`** (the settings of the plan) | 1,125 | 2.7 | 1.24, 0.97, 0.90, 0.84, 0.81 | 0.46 | 92.3 GiB | $1.12 |
| `20261206T011442Z` | 3,375 | 8.0 | 2,000: 0.67; last 0.48 | 0.46 | 92.4 GiB | $2.92 |

The overfit run gives its 32 examples back: 274 of 274 pauses, 760 of 761 word pieces.

## The check (`pauses`): 138 single turns of the split `dev`, the turn of the record fed

| Number | 1,125 updates | 3,375 updates |
| --- | --- | --- |
| Pause targets | 1,253 | 1,253 |
| Pause exact | 476 (38.0%) | 502 (40.1%) |
| **Pause within one step** | **903 (72.1%)** | **944 (75.3%)** |
| Another token given for a pause | 115 (9.2%) | 102 (8.1%) |
| Within one step, of the pauses given | 79.3% | 82.0% |
| Within one step, targets of 0 to 5 steps (665) | 79.1% | 80.9% |
| Within one step, targets of 6 to 12 steps (588) | 64.1% | 69.0% |
| Word pieces | 2,777 of 3,492 (79.5%) | 2,695 (77.2%) |
| CER of the text of the word pieces given | 26.2% (1,307 of 4,986) | 29.6% (1,478) |

**Done when (within one step for at least 85%) is not met: 72.1%, and 75.3% after three times the updates.**

- The pauses given have the spread of the targets: no pause is preferred, the errors are scatter. Long pauses
  are the hard ones, as risk R2 of the plan says: a Japanese group takes long to speak.
- More passes over the same 3,364 turns do not close the gap: three times the updates give 3.2 points, and
  the word pieces get worse (the training loss falls from 0.81 to 0.48). The data is the limit.
- 8 to 9 points are lost where the model goes on with a word piece and the record ends the group.

## What follows (decision 0045), and the cost

- Later stages start from `M2-06/20261206T005738Z/model.pt`: the settings of the plan, the better text.
- More stage 2 data is the decision of the gate of M2 (M2-08); it comes with M2-04 (#96).
- $5.46 billed of the planned 40 (tag M2-06): the three runs 4.36 at list price, three checks 0.71, the loads.
