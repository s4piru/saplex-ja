# 0054 Stages 1b, 2 and 3a run again before 3b, without 1a

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). The owner can overturn it.

- **Choice:** M3-03 first trains 1b, 2 and 3a again on the single turns of M1-10 and M2-04 together, each for about three passes (1,500, 3,000 and 3,375 updates; the files of `configs/stages/` keep the steps of the plan and `--steps` gives these), under the tag and the planned amount of M3-03. Stage 3b starts from the new 3a model if `pauses --stage 3a` puts it above the old one, else from `M3-02/20261206T040502Z`. Stage 1a is not run again.
- **Reason:** the decisions 0044, 0045, 0047 and 0049 name the 3,364 single turns as the cause of the missed gates and M2-04 as the remedy; the three runs cost about $15 together. M2-04 adds nothing to the Common Voice windows of 1a, a pass of 1a costs $10, and from 3b on the adapter trains again.
- **Undo:** start 3b from `M3-02/20261206T040502Z/model.pt` (`scripts/train_thinker.py::train --stage 3b --start`).
