# 0126 C1's recipe for C2's stages 3b to 4b (M7-C1)

Decided by the lead under the owner's standing delegation, 2026-12-10, on `docs/reports/M7-C1-pause-arms.md`.
- **Choice:** C2 trains 3b to 4b on the student's ear (no fallback to Mimi) as C1's arms did: 3b with the updates of
  1b and the KL at hold weight 1.0, 4a and 4b without them; main's mix plus the pause turns (thinking pauses with room
  tone; J-CHAT and Common Voice turns with their own pauses; at least half of 3b's pause turns on real voices (plan
  v2, step 2)) composed with arm 2's delay table (0139); `held` 0.3, thinking pauses at 0.20 (0143); evaluated without
  the nudge, decoding by C4.
- **Why:** at matched decoding arm 2 answers more of E11 than the student (dev +0.130 at T0.8; Common Voice not early
  +0.100 and +0.105) and takes over less at filler or particle pauses (-0.310, -0.207); facts hold through 4b.
- **Undo:** C2's stage calls and mix manifest; the 3b sets composed so far are kept.
