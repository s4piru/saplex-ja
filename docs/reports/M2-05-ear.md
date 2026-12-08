# M2-05 The ear: stages 1a and 1b

Runs lie below `M2-05/<run id>/` on the volume of the runs, windows below `windows/<run id>/` on the data
volume. One H200, 8 cores, 96 GiB. No pilot of 5% was run: the overfit runs gave the seconds per update.

## Data of stage 1a (`scripts/train_thinker.py::windows`, one L4)

| Windows | Run | Windows | Clips | Hours | Time, cost |
| --- | --- | --- | --- | --- | --- |
| 1 to 12 clips, 60 s at most | `20261205T194133Z` | 16,000 | 102,809 | 132.0 | 37 min, $0.68 |
| single clips | `20261205T215042Z` | 110,000 | 110,000 | 142.2 | 46 min, $0.86 |

Of 300,315 validated rows; no clip of a speaker of the test or development set, none above 12 s. The test set
is the 200 clips of M0-12. A first run was preempted and lost ($0.9): `windows` now keeps its codes in parts.

## Stage 1a: 16 examples an update, in 4 micro-batches

| Run | Data | Rate | Updates | Loss after 250, 500, 1,000, 1,500, 2,000, last | s / update | GPU | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261205T203106Z` | windows | 1e-4 | 2,000 | 3.42, 3.33, 3.28, 3.23, 3.23 | 1.34 | 82.8 GiB | $4.87 |
| `20261205T211350Z` | windows | 1e-3 | 1,500, stopped | 3.39, 3.28, 3.20, 3.16 | 1.32 | | about $5 |
| `20261205T211435Z` | windows of at most 150 frames (about 2,700) | 1e-3 | 2,000 | 3.41, 3.09, 1.45, -, 0.33 | 0.80 | 65.7 GiB | $3.00 |
| `20261205T223706Z` | single clips | 1e-3 | 1,000, stopped | 3.23, 3.09, 2.95 | 0.82 | | about $2 |
| **`20261205T223746Z`** | single clips | 1e-4 | 6,000 | 3.25, 3.12, 1.72, 1.37, 1.23, 1.09 | 0.91 | 72.3 GiB | $9.76 |

16 windows in one batch do not fit into the 140 GiB of the H200. The loss is the mean of the 250 updates before.

## The 1a gate (`hear`): 193 clips of Common Voice, both ears in the same batches of 16

| Ear | CER | Clips without an error | Clips at 20% or less |
| --- | --- | --- | --- |
| The thinker's own (15.89% in M0-12) | 15.86% (612 of 3,858) | 89 | 156 |
| New, 1a on the windows at 1e-4; on the short windows | 175.0%; 109.0% (sentences of the training set, learnt by heart) | | |
| **New, 1a on single clips** | **82.6%** (3,187) | 21 | 38 |
| New, after 1b | 78.2% (3,016) | | |

**The gate (at most 5 points worse than the thinker's own ear) is not met.** The new ear hears: 21 clips
without an error, many with one wrong word, and long inventions for the clips it does not understand.

## Stage 1b (`20261206T001701Z`, from the 1a run in bold) and its check (`answer`)

3,364 single turns of the split `train` (those with one SE; 775 have a long pause inside the turn and are left
out), 733 updates of 2 x 8 questions: loss 0.30, 0.11, 0.08 after 250, 500, 733 updates; 1.38 s an update,
86.3 GiB, $1.95. The check: 138 questions of the split `dev` (voices that the training did not hear), answers
of at most 128 tokens, the thinker as judge (decision 0043).

| Model | Same content as through its own ear | With the audio of another question | Equal character by character |
| --- | --- | --- | --- |
| After 1a | 11 of 138 (8.0%) | 0 | 0 |
| **After 1b** | **75 of 138 (54.3%)** | 2 (1.4%) | 9 |

**The gate (90%) is not met; the negative control passes** (54.3% falls to 1.4%). The judge is strict: an
answer on the right subject with other content counts as different.

## What follows (decision 0044), and the cost

- Stage 2 starts from `M2-05/20261206T001701Z/model.pt`; M2-06 and the gate of M2 measure the ear again.
- What limits it: 142 h heard once, an adapter without context in front of a frozen LLM, 3,364 questions for
  1b (2.8 passes). A pass of 1a costs $10; M2-04 gives 1a its synthetic windows and 1b more questions.
- Later code: `single_turn` leaves out a turn with a long pause (two SE); stage 2 loses 19% of its records to it.
- $32.73 billed of the planned 50 (tag M2-05): the windows 2.4, 1a about 25.3 (9.76 for the run that is kept),
  1b 2.5 with its overfit run, six checks 2.5.
