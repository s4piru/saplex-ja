# 0106 The pack of 1,000 updates is the new 1b of the streaming ear

- **Choice.** `M7-B4/20261209T222420Z/model-001000.pt` is the 1b pack that the later stages start from (the run has
  no `model.pt`); its dev fact test v2 accuracy, 142 of 171 (83.0%), is the reference of stage C.
- **Reason.** The plan's rule: the most facts right on dev (127 at step 0), and the run stopped at 1,500 after two
  packs without a gain. The keep rule holds without a branch: hearing on both dev sets, LoRA on and off, the stream
  rows, the swap test and the train/dev gap are not worse (docs/reports/M7-B4-1b.md). Paired with the 1b of the Mimi
  ear: +70.2 points [+63.2, +76.6]. Recorded dev turns did not gain (57 and 58 of 118). No human listened.
- **Undo.** Start the next stage from another `model-<step>.pt` of the run (each has its measure under `dev/`), or
  from the 1a pack `M7-B11/20261209T181846Z/model-000750.pt`.
