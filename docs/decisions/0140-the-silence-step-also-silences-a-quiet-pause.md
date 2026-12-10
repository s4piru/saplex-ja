# 0140 — The silence step also silences a quiet pause (M7-C8)

Choice: in a record whose chain has the step `silence` (0.25 of the processed and real records), the inside of a
quiet pause of a user turn is digital silence like the outside of the turn, with the same margin and fade.
Why: the step silenced only outside the turns, so in those records zeros followed every turn end (about 10% of the
answers of those pools in the second C1 arm's data) and no pause (2 of 445): a mark of the label, and the opposite
of a gated line, which sends nothing in a pause too. With the wide delay table (0139) the length of a silence no
longer tells the two apart. Two Fable judges, both for it. It departs from the letter of "never digital silence"
for a pause in those records only; its purpose, no acoustic mark of a pause, is what it serves.
Check: at the end of C2's 3b, the dev sets with the step forced on against the plain copies (turns answered).
Undo: revert this pull request and recompose the processed and real sets only.
