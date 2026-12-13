# 0149 C2's 4b reads its manifest as decision 0145 set it (M7-C2)

Lead; owner's delegation, 2026-12-10; the comparison that decision 0145 asked for before 4b.
**Choice:** 4b runs on `configs/data/user_side_mix.json:4b` unchanged (`late_real` 0.50 by records), `held` 0.3.
**Reason:** against 3b's end, 4a's end has fewer take-overs in every set (E1 45 v 51, real 6 v 9 of 39 and 30 v 39 of
300), E11 dev voices equal (197, early 2 v 3), E4 45 of 49 stopped (second arm 43). E11 Common Voice fell 187 to 173,
but by the traces clean answers are 162 v 164 and unanswered turns with room 3 v 3; the rest is the closed loop
(decision 0150) and answers begun in a clip's last 0.5 s (`docs/reports/M7-C2-run.md`). No judge: no measure is worse
once the traces are read; 4a's pack is measured again on Common Voice with the changed loop.
**Undo:** lower `late_real`, write `stages.4b` again and run 4b again from `M7-C2/20261213T181646Z` (about $8).
