# 0058 A barge-in is planned in the text and its dialogue is spoken anew

- **Choice:** M4-01 draws at script time which answers the user speaks over and how many tokens are heard; the
  judge and the regeneration work on that text; the whole dialogue is then spoken through the unchanged
  `records` flow as stage 4a, and the composer yields at the first group boundary at or behind the planned
  tokens (spec 03 has the audio facts first and speaks only the regenerated turns again). The "うん" half of a
  minimal pair is a user backchannel and comes with M4-02; its barge-in half is made here.
- **Reason:** the clips and alignments of M2-04 pass between jobs and are not stored in a form that can be
  composed again, so reuse needs a second pipeline; one path costs about $0.03 a dialogue.
- **Undo:** store what `records_job` is given, then cut the stored dialogues with `saplex.datagen.barge_in`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
