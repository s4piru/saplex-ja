# 0098 The ear comparison: neither frame distillation nor the thicker ear is adopted

- **Choice.** Stage 1a keeps the recipe of decision 0086 (J-CHAT windows, transcript loss). Nothing of amendment 1
  of the plan is adopted; step 3 of it is not run. Decided by the lead under the owner's delegation, 2026-12-09.
- **Reason.** No arm cleared the owner's bar (5 points under the control on cer-common-voice-dev, interval above
  zero). At 800 updates against the control: distillation +8.9 [+0.2, +21.9] points, the thicker ear +82.3 (it
  diverged; its first version +0.6 [-2.1, +3.3]), both +4.8 [+0.3, +9.3]; both against distillation alone -4.1
  [-17.1, +4.5]. The arm with distillation alone is not a fair test of it, and neither run of the thicker ear a
  fair test of that (`docs/reports/M7-B2-ear-comparison.md`).
- **After it.** The owner ruled out further Mimi-ear distillation in any case; M7-B5 (a streaming student of the
  thinker's own encoder) decides the ear. Its reference, the best Mimi-ear arm, is the full run of M7-B2 at 12,000
  updates: 58.0% on cer-common-voice-dev, 57.5% on cer-jchat-dev, 21 of 28 facts (start: 66.0%, 86.6%, 23).
- **Undo.** The arms' code is on the branch `exp/M7-B2-ear-comparison`; run them again from there.
