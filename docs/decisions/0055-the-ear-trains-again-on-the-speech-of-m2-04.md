# 0055 The ear trains again on the user's speech of M2-04, and the chain behind it

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). The owner can overturn it.

- **Choice:** before the production run of 3b, stage 1a goes on from the ear of the second 1b run on the user's turns of the records of M2-04 (`train_thinker.py::turns`, their script lines as transcripts), then 1b, 2 and 3a run once more. Each run is billed to the task of its stage, within what that task planned and has not spent: 1a and 1b to M2-05, stage 2 to M2-06, 3a to M3-02, 3b and the checks to M3-03. This replaces "1a is not run again" of decision 0054.
- **Reason:** the fact probe (30 facts said by the voices of `dev`, 28 with audio) is answered for 27 through the thinker's own ear, for 6 through the new ear after 1b, and for 2 by the first 3b model: the ear is what fails, and the plan does not go past 3b without the probe. Stage 1a had heard Common Voice alone; the plan gives it 12,000 synthetic windows, which only M2-04 could make (decision 0044, "Undo").
- **Undo:** start 3b from `M3-03/20261206T144744Z/model.pt`, the 3a model on the ear of before.
