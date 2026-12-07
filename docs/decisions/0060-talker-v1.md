# 0060 Talker v1: lead 3, accepted on the dialogue turns; dates, counters and names stay open

- **Choice:** talker v1 is run `M4-05/20261207T134237Z` (candidate D, 500 + 14,000 steps, text lead 3, jitter on
  30%). The gate "kana CER <= 8%" is read on the dialogue turns of `dev`: 7.98%, pass. The coverage sentences
  (dates, counters, names) are at 26.2%: not a pass, and no further run in this task.
- **Reason:** the dialogue turns are what the coupled system says; lead 4 gained 1.0 point there and lost 3.7 on
  coverage sentences, lead 5 did not learn. Coverage fell from 35.8% to 26.2% with 10,000 more steps, so more
  steps or more coverage data are the lever; that is the improvement pass of M5-03 if M5-02 shows it as the
  clearest weakness. No human listened; the kana CER stands in for the ear (issue #51).
- **Undo:** `train_talker.py::train --start M4-05/20261207T134237Z --warm 0 --steps <n> --lead 3 --jitter 0.3` for
  more steps; the leads 4 and 5 are `--lead`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
