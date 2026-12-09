# 0104 The folded ear is held by its vectors, not by a CER

- **Choice.** Task M7-B10 asked for the CER of the folded ear against the unfolded one. It is dropped: the
  engine's vectors (the ear folded, in bf16, a frame at a time) are compared with those of training (the
  trainer's ear, unfolded, the whole wave) directly, on dev audio (`saplex.cloud.profile_step.equal`).
- **Reason.** A CER reads the ear through the thinker's prompt and moves by points between runs; the vectors
  are what the thinker reads, and they are 0.99% of the mean value apart where training's own bf16 is 1.03% from
  float32 (`docs/reports/M7-B10-engine-student.md`). No later code or decision uses the CER.
- **How to undo.** `scripts/train_thinker.py::hear --sets` gives the CER of the unfolded ear of a trainer's pack;
  give its model the weights `ear.*` of `paper_ja.folded` and run the same sets.
- **Status.** Decided by the coding agent under the owner's standing delegation (a step that changes neither the
  code, the model nor a later decision); the owner can overturn it.
