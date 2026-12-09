# 0099 The ear is a streaming student of the thinker's own audio encoder (departs from the paper)

- **Choice.** The user's frame embedding comes from a streaming student of Qwen3-Omni's audio encoder through the
  thinker's own audio projector, in place of the summed tables of the Mimi codes and `user_in_proj`. The owner
  approved departing from the paper's Mimi ear on 2026-12-09 (amendment 2 of plan v2); the lead decided by her bar.
- **Reason.** After D2 (arXiv 2610.17124, Stage I). The ear alone, frozen thinker, no LoRA, on a causal mel (run
  `M7-B5/20261209T151016Z`): cer-common-voice-dev 19.8% against 58.0% of the best Mimi-ear arm (paired -38.1
  [-45.8, -32.2] points), cer-jchat-dev 29.7% against 57.5%, the probe 22 of 28 against 21 (the arm's last
  checkpoint has 25, inside the arm's own spread of 21 to 26), real-speech facts 28 of 51 (offline encoder 39).
  The engine step has p99 53.0 ms with the student in place of the Mimi encoding. The streaming tests pass; the
  student was trained on 400 h of J-CHAT training parts and the leak check passed.
- **After it.** Stages 1a, 1b and C train on the student and records carry the user's audio; packs with the Mimi
  ear still load. Gate 2 is this decision; decision 0098 closed the Mimi-ear comparison. C1 compares E11, E1 and E4
  with the Mimi ear and falls back to it before C2 if the new ear is clearly worse.
- **Undo.** Train and serve with a pack of the Mimi ear (`M7-B2/20261209T083402Z` or ear D).
