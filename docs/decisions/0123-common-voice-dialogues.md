# 0123 The Common Voice dialogues of the user side (M7-A3)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) one fetch of 970 Common Voice speakers (6 clips each), three reply runs and `real --times 2`, for $9.6 of
  the $11.5 left. (2) `clean` leaves out a dialogue whose speaker said a clip that an M7-B4 build holds outside `train`,
  and a single turn of such a clip. (3) The manifest now has a real pool for 3b (and so 4a and 4b).
- **Reason:** (1) the money left. (2) a record does not keep which clips its dialogue used. (3) 1,966 dialogues of 1,000
  speakers are read at most twice.
- **Undo:** (2) name the full sets instead of the `-train` copies. (3) `manifest` without `dialogues=` in `--real`.
