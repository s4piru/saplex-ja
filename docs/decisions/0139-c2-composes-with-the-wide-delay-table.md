# 0139 C2 composes with the wide delay table and the late starts (M7-C1)

Decided by the coordinator with three Fable judges (two for, one for a tie) under the owner's delegation, 2026-12-10.
- **Choice:** `se_offset` clear [1, 4, 12], trailing [3, 8, 18], `late_share` 0.05 (arm 2) for every composed dialogue
  of C2 and for D2's head data. The decoding setting is C4's. The third arm (PAD in pauses 1.0) runs on arm 2's data.
- **Why:** both arms pass the adoption rule; by "when in doubt, the agent speaks" arm 2 leads at T1.0: E11 CV 175 v 165,
  answered and not early +0.085 [+0.015, +0.155], E4 43 v 38 of 60, real-voice pauses taken 13 v 18 of 39; it passes
  at T0.8 too. Price: reply p50 on dev 0.80 s v 0.56. E1 as built is no gate: 61 of its 100 pauses follow a sentence.
- **Undo:** the three lines of `configs/data/timeline.toml` back; arm 1's 3b compositions made so far are kept.
