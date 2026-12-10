# 0144 C2 composes thinking pauses at 0.10 and reads C1's real pause clips (M7-C8)

Lead with one Fable judge, owner's delegation, 2026-12-10. Replaces the 0.20 of decision 0143; its `held` rules stay.
**Choice:** `thinking_pause.prob` 0.10 for every synthetic composition of C2; C1's natural-pause J-CHAT clips (about
1,300 once those sharing speech with C2's dialogues are left out) are composed again with today's code and read at
two draws a stage; 3b starts only with at least half of its pause turns on real voices (plan v2, step 2), 4a and 4b
with at least 0.45; a shortfall is closed by a seeded pick of newly written dialogues left out, never by pause
content. **Reason:** at 0.20 only 0.09 of 3b's pause turns were on real voices (a recorded clip never gets a drawn
pause); the delay table, `held` 0.3 and 0143's limits were measured on arm 2 at 0.10; more pause frames push towards
waiting, against "when in doubt, speak". **Undo:** `prob` in configs/data/timeline.toml; the 0.20 `-w` folders stay.
