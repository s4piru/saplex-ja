# 0103 The full build of the user side (M7-A3)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) the real single turns of 2026-12-09 come from clips already on the data volume: 4,200 ReazonSpeech clips that the B4 question build kept (`user-side/20261209T083652Z`) and the clips of `user-side/20261209T034208Z` and `…054946Z`; no download. (2) The pilot's 116 real records are deleted from `saplex-runs`; its replies are composed again onto the data volume. (3) Each kind mixes to the size of its plain set (a stage reads as much as before); a kind without real records mixes processed and plain at 0.30 : 0.25; 4a reads the 3b data and 8 times the barge-in mix (as M4-03). (4) Until the Common Voice dialogues exist, the manifest has no real pool for 3b, 4a and 4b.
- **Reason:** (1) the day's Common Voice downloads were spent; B4 clips are training data. (2) one location for real voices. (3) keeps the M4-03 amounts and weights. (4) a few hundred dialogues of 71 speakers read 20 times over would teach those voices.
- **Undo:** (1) `fetch`, then `reply` and `real` on its run. (3) `mix` without a size; drop `BARGE_IN`. (4) `manifest --real dialogues=<sets>`.
