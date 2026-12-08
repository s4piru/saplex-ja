# 0056 E4 is measured now, E2 and E5 with the data of M4-02

- **Choice:** M4-04 closes with E4 for our model after stage 3b and for the baseline, 60 items each, made from
  the single turns of `dev` (`--barged 60`). E2 and E5 are scored by code and tests only; their numbers come
  with the backchannel and noise items of M4-02. The task planned no GPU: $6 are spent under its tag.
- **Reason:** E4 needs only records that exist. E2 and E5 need user backchannels and noise clips that no
  record has before M4-02, and the stage 3b model has not been trained on overlap, so E4 is a starting point.
- **Undo:** run `run_paper.py::evaluate` and `measure_baseline.py::evaluate` again when M4-02 has its items.
- Decided by the agent under the owner's standing delegation (2026-12-04).
