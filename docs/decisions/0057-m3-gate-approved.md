# 0057 The gate of M3 is approved with two conditions not met (M3-05)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: gate reviews, each failing condition with a reasoned decision). No human listened. The owner can overturn it.

- **Choice:** the gate of M3 is approved on `docs/reports/M3-gate.md`. M4-01 and M4-02 (data) start. M4-03 starts with the ear and the chain behind it and trains stage 4a only from a model that passes the fact probe.
- **Reason:** turn-taking, what this gate checks before overlap, holds: E1 0.13 (allowed 0.35) at an E3 of 0.949, one item of 138 under 0.95, against 0.47 at 0.928 for the baseline. The fact probe fails (4 of 28, decision 0055) because of the ear; the plan forbids going past 3b with it, and that is kept for the training of 4a. The data of M4 is made from text and speech and does not depend on the ear.
- **What it does not approve:** stage 4a on this model, more money, a deployment, a license. These stay as they are.
- **Undo:** set M3-05 back to `waiting` in `docs/guide/STATUS.md` and stop the GPU jobs of M4 with `modal app stop`.
