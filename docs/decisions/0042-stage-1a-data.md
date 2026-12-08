# 0042 Stage 1a trains on single Common Voice clips (M2-05)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a choice the plan leaves open).

- **Choice:** stage 1a trains on 110,000 validated clips of Common Voice 27.0 (142 h), one clip an example, at the rate of the plan (1e-4), and not on windows of 30 to 60 s. Its 12,000 synthetic windows wait for M2-04; the designed voices meet the adapter in 1b.
- **Reason:** on 16,000 windows of 1 to 12 clips (132 h) the loss stays at 3.2 for 2,000 updates at 1e-4 and at 1e-3: the adapter does not hear. On the 2,700 windows of at most 12 s it falls to 0.33, by heart: the test clips come out at 109% CER. On single clips, each seen once, it falls from 3.25 to 1.37 within 1,500 updates and to 1.09 after 6,000 (`docs/reports/M2-05-ear.md`).
- **Undo:** `scripts/train_thinker.py::train --stage 1a --data <windows run>` trains on any folder of windows; the windows of 1 to 12 clips are kept (`20261205T194133Z`).
