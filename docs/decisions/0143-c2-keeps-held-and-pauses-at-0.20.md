# 0143 C2 keeps `held` 0.3 and composes thinking pauses at 0.20 (M7-C1)

Decided by the lead with one Fable judge under the owner's standing delegation, 2026-12-10.
- **Choice:** `thinking_pause.prob` 0.20 (as main; C1's arms 0.10); `held` 0.3 in 3b, 4a and 4b; 0.5 from 4a (never
  1.0) only if at 3b's end (T1.0, no nudge): take-overs ≥ 30% on e1-jchat-dev-v2, ≥ 50% at synthetic sentence-end
  pauses; E11 answered ≥ 190/200 dev, ≥ 175/200 CV; early ≤ 10 dev, ≤ 40 CV; dev reply p50 ≤ 0.90 s; silenced copies
  of e1-jchat-dev-v2 (0140) take over ≤ 5 points more than plain. Raised, 4b returns to 0.3 if at 4a's end (T1.0):
  stops < 85% of interruptible, interruptible < 45/60, stopped < 40/60, E11 answered down ≥ 4/200 on a set, reply
  p50 up > 0.10 s, or real-voice take-overs down < 3 points.
- **Reason:** the third arm (`held` 1.0, arm 2's data) kept E11 (T0.8 +7, +13 of 200; T1.0 -1, -2, noise), cut E1
  (sentence ends -8, -9 of 61; e1-jchat -3, -4 of 39), but E4 fell 43 to 37 of 60 at T0.8 [-0.20, -0.017]; the owner
  ranks E11 and E4 above E1 ("when in doubt, speak"); the synthetic E1 gain is all at sentence ends; 0.20 already
  doubles arm 2's pause frames. The arms only guide: C2 differs in scale, real-voice data, quiet-pause fix.
- **Undo:** `held` in configs/stages/4a.toml and 4b.toml; `thinking_pause.prob` in configs/data/timeline.toml, and
  recompose.
