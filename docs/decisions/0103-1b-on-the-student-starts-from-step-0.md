# 0103 Stage 1b on the student starts from step 0; stage 1a reads stream batches

- **Choice.** 1b (M7-B4) starts from step 0, `M7-B6/20261209T163937Z/model.pt`: no pack of the 1a run
  `M7-B11/20261209T181846Z` is kept, and M7-B8's condition is met. Stage 1a draws every second micro-batch as
  streams of at most 60 s, gradient through the whole stream; that run drew half its windows from ReazonSpeech.
- **Reason.** The rule fixed beforehand (docs/reports/M7-B11-1a-student.md): the pack of 750 updates is the lowest
  on cer-common-voice-dev that is not worse on cer-jchat-dev (18.1% against 19.9%), but its paired interval
  [-4.07, +0.19] reaches 0; the other three are worse on cer-jchat-dev. 60 s: the ear reads 8.3 s back and the
  longest stream batch needs 96.0 of 140 GiB. ReazonSpeech is 9% of the windows. No human listened.
- **Undo.** Start 1b with `--start M7-B11/20261209T181846Z/model-000750.pt`; take `streams` out of `1a.toml`.
