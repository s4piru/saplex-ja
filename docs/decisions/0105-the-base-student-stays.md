# 0105 The base student stays: read speech did not help it on cv-dev

- **Choice.** The streaming ear's base stays `M7-B5/20261209T122543Z/model.pt` (`ear_train.BASE` unchanged). Neither
  file of `M7-B8/20261209T193655Z` (10,000 more updates on 81.5 h of ReazonSpeech and 27.2 h of J-CHAT) is adopted.
- **Reason.** The rule fixed beforehand needs a lower cv-dev CER with the paired interval below zero; both are higher:
  +1.74 [-0.88, +5.13] at 5,000 and +3.11 [+0.04, +7.08] at 10,000 (docs/reports/M7-B8-student-read-speech.md).
  No human listened. No third run, as planned.
- **Undo.** Set `ear_train.BASE` to `M7-B8/20261209T193655Z/model-005000.pt` and give packs the base they were made
  from (point 6 of the task, not written).
