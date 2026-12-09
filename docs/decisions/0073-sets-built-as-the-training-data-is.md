# 0073 The evaluation sets are built as the training data is

- Choice: designed voices through `tts_bakeoff.synthesize` and the recognizer gates, retried with a new seed up to `TRIES` times; an item with a clip that never passes is left out. Open JTalk (default voice) once per clip.
- Choice: the held-out voice check raises in `records.record` and in the trainer loaders, instead of noting a finding.
- Choice: `saplex.eval.factsets` holds the writer side; the reader of the stored format is `saplex.eval.sets` (task M7-A2). Fact scoring is `saplex.eval.native.right`.
- Reason: one code path for clean clips; a build that leaks must stop.
- Undo: delete `M7-A1/sets` on the volume and rebuild with `scripts/build_sets.py`.
