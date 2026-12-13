# 0147 Basis: a record in which the agent answers a silent user turn is refused (M7-A9, review of #316)
- **Choice:** `convert` refuses a record whose user channel is silent throughout, or in which the first held agent
  turn after the start of a user turn whose part of the user channel is silent (loudest 10 ms below -50 dBFS, as
  0146) starts at most 2 s after that turn's end (`unanswerable`; counted in `records.json`).
- **Why:** such a record teaches the agent to answer silence, with no audible cause for its turn; the review found
  393 silent user turns in 312 records, 111 of them answered (104 records, 2,523 s) and 2 records silent throughout.
  The other touched records (silence, then no agent turn) are consistent and stay. Cost: about 105 records of 2,764.
- **Undo:** remove `unanswerable` from `saplex.cloud.basis.convert` and build again. Lead, owner's delegation.
