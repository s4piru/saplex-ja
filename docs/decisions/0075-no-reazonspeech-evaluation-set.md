# 0075 No ReazonSpeech evaluation set until the owner allows archives beyond `medium` (M7-A1)

Decided by the coding agent under the owner's delegation of 2026-12-04; the owner can overturn it.

- **Choice:** task A1 builds no E11, CER or fact set of ReazonSpeech, and no archive is held out. The held-out real speech of the plan is Common Voice (`docs/reports/M7-A1-real-speech.md`) and J-CHAT.
- **Reason:** the owner's rule of 2026-12-07 allows the subset `medium` (the archives 0 to 115) and more only by that rule (spec 08), whose text for "more" is not in the repository. `scripts/build_real_sets.py::archives` found that the folders of windows which ear D (`M4-03/20261208T005124Z`) trained on hold 91% or more of the sentences of each of the 116 archives, and 17% at most of any of the 3,980 others: no archive of `medium` is unread. ReazonSpeech has no speaker field, so an archive that training read cannot be split by speaker.
- **Departs from the plan:** A1 names held-out speakers of ReazonSpeech; E11, CER and facts in real voices rest on Common Voice alone until J-CHAT (B1).
- **Undo:** the owner allows two archives beyond `medium` for evaluation (for example 116 and 117, about 9 hours each). Then write them as held out in `saplex.cloud.reazon`, make `reazonspeech` refuse them, and build the sets with the functions of `saplex.cloud.real_sets` (a group is five neighbours of an archive).
