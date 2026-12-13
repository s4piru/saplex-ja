# M7-C2: the release run (stages 3b, 4a, 4b)

## Stage 3b

Run `M7-C2/20261213T104533Z` (H200, main at 1030ddf, start `M7-C2/20261210T072211Z`): 3,188 of 3,188 updates in
15,242 s, 4.7 s an update, 94.4 GiB, loss 0.713 at update 250, 0.620 at the end, $25.98. Pack `M7-C2/20261213T150044Z`.

Its end, by `configs/eval/c2_3b_end.json` (run `M7-C2/20261213T150145Z`, temperature 1.0, no nudge, $18.76), beside
the second C1 arm's 4b pack measured the same way and the limits of decision 0143:

| Measure | 3b's end | Second C1 arm | Decision 0143 |
|---|---|---|---|
| E1 take-overs of 100: at sentence ends of 61 | 29 | 35 | 0.5 only if 50% or more |
| E1 take-overs: at a filler or particle of 29; elsewhere of 10 | 16; 6 | - | - |
| E11 dev voices: answered of 200; early; reply p50 s | 197; 3; 0.72 | 192; 5; 0.80 | 190 or more; at most 10; at most 0.90 |
| E11 Common Voice dev: answered of 200; early; reply p50 s | 187; 35; 0.64 | 175; 37; - | 175 or more; at most 40 |
| e1-jchat-dev take-overs of 39 | 9 | 13 | - |
| e1-jchat-dev-v2 take-overs of 300 | 39 (13%) | - | 0.5 only if 30% or more |
| The 150 items the silence step changes: silenced; plain | 72; 21 (+34 points) | - | at most 5 points |
| The 150 other items: in the variant's run; in the plain run | 18; 18 | - | - |

`held` stays 0.3 in 4a (decision 0148). No human listened.
