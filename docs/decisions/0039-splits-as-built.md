# 0039 The sets of M1 keep the split by voice number as built: 157, 10 and 33 voices (M1-10)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation).

- **Choice:** `voices.split` stays as it is: user voices below `u180` are train, `u180` to `u189` dev, `u190` and above sealed. The 200 voices of the registry are numbered up to `u228` (29 numbers were dropped when the bank was made), so 157 voices are train, 10 dev and 33 sealed, not 180, 10 and 10 as decision 0036 said. The sets of M1-10 and M1-11 were written with this split and are not rewritten.
- **Reason:** found when the sets were counted, after their records were written. The sealed set is larger than planned (about 14% of the records instead of 5%), which costs training data but cannot leak: a sealed record was never used, so its voice can still be moved to train later, and never the other way.
- **Undo:** set `DEV, SEALED = 207, 217` in `src/saplex/datagen/voices.py` (the last ten voices sealed, the ten before them dev) and write `meta.split` of the existing shards again; do it before a larger set is generated, if the training data of M2 are short.
