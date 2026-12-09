# 0097 Basis hold-out by person (M7-A9)

- **Choice:** replaces the hold-out sentence of 0084. Held out are the pieces of the 6 folders that share a person with the fewest other folders (ties by the folder's sha256 rank); their 13 persons are never the agent or the user of a training record (`basis.held_speakers`, `configs/eval/heldout.json` key `basis`).
- **Reason:** with `n % 8 == 3` on folders, 10 of the 11 held persons also spoke in training folders, and no split by whole folders is speaker-disjoint. Banning the persons of those folders would cost about 22% of the material (42.5 -> 33.1 h); this choice costs about 6% (43.9 -> 41.3 h).
- **Undo:** change `HELD` and the choice in `saplex.datagen.basis.index`, then fetch and convert again.
- Decided by the agent under the owner's standing delegation (2026-12-04).
