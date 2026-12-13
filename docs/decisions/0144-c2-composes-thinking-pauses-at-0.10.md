# 0144 C2 composes thinking pauses at 0.10 and reads C1's real pause clips (M7-C8)

Lead with one Fable judge, owner's delegation, 2026-12-10; amended 2026-12-11 as built; replaces 0143's 0.20.
**Choice:** `thinking_pause.prob` 0.10 for C2's synthetic compositions; natural-pause J-CHAT clips (C1's 1,284 left
after those sharing speech, 643 new) composed anew. 3b: `real_3b` 0.62, 10,237 records, its 6,440 real read once; 4,718
of 36,207 user turns pause (0.130), 2,428 on real voices (0.515, also by distinct clips); C1's clips at draw 0 only;
Track C's first three `-3b-p` by name (fixed order, never by pause content) in the plain pool. 4a and 4b: at least 0.45
on real voices. The first remakes are retired (repeated ids and a bank fault, fixed in #326). **Reason:** at 0.20 only
0.09 of 3b's pause turns were on real voices; arm 2 measured the delay table, `held` 0.3 and 0143's limits at 0.10.
**Undo:** `prob` in timeline.toml; `real_3b`, `[sets].dialogues` in user_side.toml.
