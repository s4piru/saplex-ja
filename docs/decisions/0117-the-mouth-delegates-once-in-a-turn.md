# 0117 The mouth delegates once in a turn, and the token stays out of the repetition history (M7-D3)

- **Choice:** `Mask.asks` is set when the mouth takes the floor (SE) in a turn of the user that is not delegated, nor was, and cleared by the first word piece of the mouth's turn, the delegate token or another; the token is taken out of the history that the repetition rules read, in the authors' state machine and in ours. The bias (`tune(delegate=<bias>)`) and the net act only where `asks` holds.
- **Reason:** a head record delegates at most once in a turn, first. With a bias or the net, a mouth that could delegate again would do so at every legal frame and never read, and one that could delegate behind a word piece would be forced to in mid-sentence, which no record shows; a second delegation of one turn of the user gets no script (`script.advance`). In the history, the token would be penalised or banned as a repeated word piece (the net would then sample from rows that are all banned), though it is no word of the reply.
- **Undo:** set `asks` once in `start` as before (M7-D1) and drop the two `pop`s.
- Decided by the agent under the owner's standing delegation (2026-12-04).
