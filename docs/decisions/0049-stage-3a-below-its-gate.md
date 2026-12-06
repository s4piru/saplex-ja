# 0049 Stage 3a is closed below its "Done when", and later stages start from its longer run (M3-02)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a gate with a reasoned decision for each failing condition). The owner can overturn it.

- **Choice:** M3-02 is closed with 70.9% of the word pieces and turn ends of `dev` against 79.5% of stage 2 (asked: within 1 point). Later stages start from `M3-02/20261206T040502Z/model.pt`, 3,375 updates with room tone; `configs/stages/3a.toml` has these steps.
- **Reason:** three times the updates of the plan gained 7 points and the text improved (CER 44.6% to 36.3%), so the longer run is the better start; the training loss still falls after 8 passes over 3,364 turns, so more updates on the same turns promise little for `dev`. The plan's own input, digital silence, reaches the same 70.6% and is deaf under room tone (decision 0048). More single turns come with M2-04 (#96), after which 1a to 3a run again (about $17 at today's sizes).
- **Undo:** start later stages from `M3-02/20261206T034105Z/model.pt` (the steps of the plan), or train 3a again after M2-04 and measure with `pauses --stage 3a`.
