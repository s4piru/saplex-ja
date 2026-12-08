# 0045 Stage 2 goes on with pauses below their gate (M2-06)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a gate with a reasoned decision for each failing condition). The owner can overturn it.

- **Choice:** M2-06 is closed with 72.1% of the pauses within one step on the 138 single turns of `dev` (asked: 85%), and later stages start from `M2-06/20261206T005738Z/model.pt`, the run with the settings of the plan.
- **Reason:** the trainer is right (an overfit run gives 274 of 274 pauses back). Three times the updates give 75.3% and worse text (word pieces 77.2% against 79.5%): the 3,364 turns are the limit, not the training. More stage 2 data is what the plan answers risk R2 with, the plan puts that decision at the gate of M2 (M2-08), and the data comes with M2-04, which waits for the cap (#96). Waiting here would stop M2-07, M2-08 and M3 for no gain.
- **Undo:** start later stages from `M2-06/20261206T011442Z/model.pt` (75.3%), or train stage 2 again when M2-04 has added single turns (`scripts/train_thinker.py::train --stage 2`) and measure with `pauses`.
