# 0044 Stage 2 starts from an ear that misses its gates (M2-05)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a gate with a reasoned decision for each failing condition).

- **Choice:** stage 2 (M2-06) starts from `M2-05/20261206T001701Z/model.pt`, though the ear misses both gates of spec 04: 78 to 83% CER on the Common Voice clips against 15.9% through the thinker's own ear (allowed: 5 points more), and 54.3% of the answers with the same content (asked: 90%). The negative control passes (1.4% with the audio of another question).
- **Reason for 1a:** the ear hears (21 of 193 clips without an error), its loss has flattened at 1.09, and one more pass costs $10 for a gain that the curve does not promise. From stage 2 on LoRA trains on what the adapter gives, and from 3b on the adapter trains again.
- **Reason for 1b:** 3,364 questions are all there are before M2-04; the answers that differ are mostly on the subject of the question. A deaf chain would show at the gate of M2 (M2-08), which is the next decision on this.
- **Undo:** train 1a and 1b again with the data of M2-04 (`scripts/train_thinker.py::train --stage 1a`, then `1b`), and start stage 2 from that run.
