# 0125 A stopped script is not history (M7-D1)

- **Choice** (the lead agent's, under the owner's standing delegation of 2026-12-04): when the user speaks behind a turn that has ended while the head's script of it is not whole, the turn goes on: the script is thrown away, the next one is written from both parts as one turn (7 quiet frames between them, `CAP` over all of it), and the mouth is fed it from script-start. A whole script stays the turn before, as it was, also one that the mouth has in part or was spoken over while it read: the mouth's context is its own.
- **Reason:** M7-D2's builder kept a stopped script with 1 to 4 tokens as the turn before, and 429 of 3,028 scripts right behind one have 3 tokens or fewer (0 of 3,331 with none before).
- **Measured** (`docs/reports/M7-D1-head.md`, "A stopped script in the history"): on the served head neither way writes a fragment (0 of 29 each) and both have the fact in 27 of 29; the choice costs 5 tokens and 0.56 s to CONFIRMED at the median. It is a rule for the history, not the cure of a defect that was measured.
- **Also:** a user who speaks before the script of the turn before is whole (about two tokens a frame while nothing is fed) is heard as going on, whoever spoke between.
- **Undo:** give `script.advance` `done=True` in `Beside.hear`.
