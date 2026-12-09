# 0084 Basis records: two-party stretches, the cut of an overlap and the word-loss weight (M7-A9)

- **Choice:** a stretch holds two speakers only; a third speaker's turn (0.3 s guard) ends it and is never mixed into the user's channel. Stretches are 10 to 60 s, cut at 3 s of silence or a 1.5 s overlap of two turns over 1.2 s. A long user turn that starts mid-way in a long agent turn cuts it at the next group start sounding 5 to 19 frames later (`barge_in.cut`). The weight of an agent turn is 1 up to 8 tokens, then 8 / tokens, at least 0.1; it is kept in the event, no loss reads it yet. Held out: conversation numbers with `n % 8 == 3` (6 of 51).
- **Reason:** mixing a third voice into the user channel hides who the agent answers; the synthetic cut is reused so that real and synthetic overlaps share one rule; a rule on an opaque number needs no list of ids.
- **Undo:** change `MARGIN`, `IDLE`, `OVERLAP_MAX`, `SHORT`, `FLOOR` or `HELD_*` in `saplex.datagen.basis` and convert again.
- Decided by the agent under the owner's standing delegation (2026-12-04).
