# 0143 C2 keeps `held` 0.3 and composes thinking pauses at 0.20 (M7-C1)

Lead with one Fable judge, owner's delegation, 2026-12-10. **Choice:** `thinking_pause.prob` 0.20 (arms: 0.10);
`held` 0.3 in 3b to 4b; 0.5 from 4a (never 1.0) only if at 3b's end (T1.0, no nudge) take-overs are ≥ 30% on
e1-jchat-dev-v2 and ≥ 50% at synthetic sentence ends, E11 answers ≥ 190 dev and ≥ 175 CV of 200, early starts ≤ 10
and ≤ 40, dev reply p50 ≤ 0.90 s, and silenced copies (0140) take over ≤ 5 points more than plain. Then 4b returns
to 0.3 if at 4a's end stops are < 85% of interruptible, interruptible < 45/60, stopped < 40/60, E11 down ≥ 4/200,
reply p50 up > 0.10 s, or real-voice take-overs down < 3 points. **Reason:** `held` 1.0 (third arm) kept E11 and cut
E1 (sentence ends -8, -9 of 61; e1-jchat -3, -4 of 39), but E4 fell 43 to 37 of 60 at T0.8; the owner ranks E11 and
E4 above E1; 0.20 already doubles arm 2's pause frames. **Undo:** `held` in configs/stages/4a.toml and 4b.toml.
