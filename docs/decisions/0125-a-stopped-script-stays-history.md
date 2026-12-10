# 0125 A stopped script stays in the head's history (M7-D1)

- **Choice** (the lead agent's, under the owner's standing delegation of 2026-12-04): **not adopted**: the rule that a
  turn goes on behind a script that was not whole. The head's history keeps a stopped script as the turn before, as
  served today.
- **Reason** (`docs/reports/M7-D1-head.md`, "A stopped script in the history"): on the served head a stopped script
  makes no fragment (0 of 29 scripts of 3 tokens or fewer either way), the checked fact is in 27 of 29 both ways, and
  the rule costs 0.56 s to CONFIRMED at the median. It would also merge user speech that starts before the previous
  script is whole into one turn, even after the mouth has answered by itself.
- **Undo:** merge the branch `fix/M7-D1-cut-script-history` (kept unmerged; `script.advance` takes `done`).
