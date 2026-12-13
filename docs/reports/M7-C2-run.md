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

## Stage 4a

Run `M7-C2/20261213T181646Z` (H200, main at b5f22ee, start 3b's run): 1,263 of 1,263 updates in 5,298 s, 93.6 GiB,
loss 0.588 at the end, $9.03. Pack `M7-C2/20261213T194623Z`. Its end, by `configs/eval/c2_4a_end.json` (run
`M7-C2/20261213T194731Z`, temperature 1.0, no nudge, $19.86):

| Measure | 3b's end | 4a's end |
|---|---|---|
| E1 take-overs of 100; at sentence ends of 61; at a filler or particle of 29; elsewhere of 10 | 51; 29; 16; 6 | 45; 22; 17; 6 |
| E11 dev voices: answered of 200; early; reply p50 s; p90 s | 197; 3; 0.72; 1.12 | 197; 2; 0.72; 0.96 |
| E11 Common Voice dev: answered of 200; early; reply p50 s | 187; 35; 0.64 | 173; 32; 0.56 |
| e1-jchat-dev take-overs of 39 | 9 | 6 |
| e1-jchat-dev-v2 take-overs of 300 | 39 | 30 |
| The 150 items the silence step changes: silenced; plain | 72; 21 (+34 points) | 38; 14 (+16 points) |
| The 150 other items: in the variant's run; in the plain run | 18; 18 | 16; 16 |
| E4 of 60: interruptible; stopped; stop p50 s; responded | - | 49; 45; 1.36; 44 |

The second C1 arm's 4b pack stopped in 43 of its 49 interruptible items. The 200 Common Voice turns by what the agent
did, from the traces:

| Turn | 3b's end | 4a's end |
|---|---|---|
| Answered behind the question, no early start | 164 | 162 |
| Answered behind the question after an early start | 23 | 11 |
| Early start that goes on across the question's end: begun in its last 0.5 s; begun earlier | 2; 6 | 9; 4 |
| Early start that stopped, next question within 0.8 s of the question's end (7 of 4a's within 2 frames) | 2 | 11 |
| Early start that stopped, 5 s or more of room, no answer | 2 | 3 |
| No sound | 1 | 0 |

The fall of the Common Voice count is the closed loop, which counted a start inside the question as the answer and
asked the next question at once (changed by decision 0150), and answers begun in a clip's quiet tail. 4b reads its
manifest as it stands (decision 0149). Open for C4: on recorded voices an answer begun in the clip's quiet tail counts
as early and not answered. No human listened.
