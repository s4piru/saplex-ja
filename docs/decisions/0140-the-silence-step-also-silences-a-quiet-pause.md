# 0140 — The silence step also silences a quiet pause (M7-C8)

Choice: in a record whose chain has the step `silence` (0.25 of the processed and real records), the inside of a
quiet pause of a user turn is digital silence like the outside of the turn, with the same margin and fade; a record
with a pause that sounds between its margins has no step `silence` (1 to 2 of 54 local 3b records; the real pool's
share is unmeasured: count `silence` in its chains, `meta.gen["user_side"]`).
Why: the step put zeros behind every turn end of those records (about 10% of the answers in the second C1 arm's
data) and in no pause (2 of 445): a mark of the label, and the opposite of a gated line, which sends nothing in a
pause too. With the wide delay table (0139) a silence's length no longer tells the two apart. Two Fable judges agreed.
It departs from "never digital silence" for a pause in those records only; it serves its purpose, no mark of a pause.
Check: at the end of C2's 3b, the dev sets with the step forced on against the plain copies (turns answered).
Undo: revert this pull request and recompose the processed and real sets only.
