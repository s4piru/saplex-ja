# 0103 Stage 1b on the student starts from the 1a pack of 750 updates; stage 1a reads stream batches

- **Choice.** 1b (M7-B4) starts from `M7-B11/20261209T181846Z/model-000750.pt` (unless M7-B8's new base passes its
  own rule: decision 0104 then compares the two). 1a draws every second micro-batch as streams of at most 60 s.
- **Reason.** No pack is worse on cer-jchat-dev once repetition loops are told from hearing (750: capped +0.07
  [-1.28, +1.36]; its plain gap is 3 windows); 750 has the lowest cer-common-voice-dev (18.1%, -1.88 [-4.07, +0.19],
  not significant; all four packs are lower) and no stream row worse (120 s of room tone: +5.82 at step 0, -0.27 at
  750). The owner asked on 2026-12-09 for the re-scoring and to revisit the first version of this decision (step
  0). 60 s: the ear reads 8.3 s back, the longest stream batch needs 96.0 of 140 GiB. No human listened.
- **Undo.** Start 1b from `M7-B6/20261209T163937Z`; take `streams` out of `1a.toml`.
