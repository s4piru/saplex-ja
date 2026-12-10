# M7-C1 step 2: pause turns, two delay tables and the held pauses

**Outcome: C2 composes with arm 2's delay table (decision 0139) and trains with `held` 0.3 and thinking pauses at
0.20 (decision 0143); C1's recipe is decision 0126.** Every arm from the student's 3a `20261210T012010Z` with the
calls of step 1 (quarter updates, seed 0, the 1b updates and the KL) on other data; evaluated without the nudge,
paired by item (E11 by conversation) [95%]; E1 lower is better. Runs under `/runs/M7-C1/`. No human listened.

| Arm | Data of 3b to 4b | Delay behind the user's end, frames: clear p50 (max); trailing; late 1.5-3 s | 3b / 4a / 4b / pack |
|---|---|---|---|
| 1 | main's mix + pause turns, clear [0, 2, 6], trailing [3, 6, 12] | 3 (6); 7 (12); none | `134638Z` / `142208Z` / `144419Z` / `151001Z` |
| 2 | the same, clear [1, 4, 12], trailing [3, 8, 18], late share 0.05 | 6 (38); 9 (33); 4.4% | `135026Z` / `142509Z` / `144721Z` / `151451Z` |
| Twin | arm 2's records (equal in audio and labels, 1,421 of 1,421), J-CHAT pauses in the event; a PAD inside a user's pause weighs 1.0: 1.50% / 1.21% / 1.08% of PAD in 3b / 4a / 4b | as arm 2 | `183159Z` / `190512Z` / `192751Z` / `194938Z` |

| Stage | User turns | Pause turns, synthetic (prob 0.10), arm 1 / 2 | Real (J-CHAT 1,421 + Common Voice) | Pause share | Real share |
|---|---|---|---|---|---|
| 3b | 23,987 | 1,200 / 1,213 | 1,638 / 1,633 | 11.8% / 11.9% | 57.7% / 57.4% |
| 4a | 51,579 / 51,539 | 2,832 / 2,781 | 1,638 / 1,633 | 8.7% / 8.6% | 36.6% / 37.0% |
| 4b | 55,407 / 55,367 | 2,987 / 2,936 | 1,638 / 1,633 | 8.3% / 8.3% | 35.4% / 35.7% |

| Row | E1 /100: sentence end /61, filler or particle /29, other /10 | E11 dev /200; early; p50 s | E11 CV /200; early; not early; p50 s | E4 stopped /60 | e1-jchat /39 |
|---|---|---|---|---|---|
| Student C1 4b, nudge on (reference) | 70: 38, 24, 8 | 194; 2; 0.88 | 177; 10; 173; 0.72 | 37 | 3 |
| Mimi 4b, nudge on | 41: 28, 9, 4 | 193; 3; 0.80 | 174; 4; 174; 0.96 | 45 | - |
| Student, greedy | 26: 11, 13, 2 | 97; 0; 0.64 | 107; 8; 105; 0.56 | 36 | 1 |
| Mimi 4b, greedy | 12: 8, 3, 1 | 152; 2; 0.64 | 110; 1; 110; 0.88 | 47 | 0 |
| Student T0.8 | 43: 19, 19, 5 | 163; 7; 0.56 | 143; 28; 136; 0.56 | 35 | 4 |
| Student T1.0 | 51: 23, 21, 7 | 180; 10; 0.56 | 151; 43; 133; 0.56 | - | 12 |
| Arm 1 / arm 2, greedy | 20: 12, 5, 3 / 13: 11, 2, 0 | 129; 1; 0.56 / 78; 0; 0.88 | - | - | - |
| Arm 1 T0.8 | 42: 22, 13, 7 | 182; 9; 0.56 | - | - | - |
| Arm 1 T1.0 | 51: 26, 17, 8 | 189; 9; 0.56 | 165; 51; 137; 0.56 | 38 | 18 |
| Arm 2 T0.8 | 43: 28, 10, 5 | 189; 5; 0.88 | 168; 23; 156; 0.64 | 43 | 8 |
| Arm 2 T1.0 | 54: 35, 15, 4 | 192; 5; 0.80 | 175; 37; 154; 0.64 | 43 | 13 |
| Twin T0.8 | 36: 20, 12, 4 | 196; 5; 0.88 | 181; 20; 172; 0.64 | 37 | 5 |
| Twin T1.0 | 45: 26, 15, 4 | 191; 11; 0.80 | 173; 36; 151; 0.64 | 42 | 9 |

| Second less first, same decoding | E1 | E1 sentence end | E1 filler or particle | E11 dev answered | E11 CV not early | e1-jchat |
|---|---|---|---|---|---|---|
| Arm 1 less student, T0.8 | -0.010 [-0.100, +0.080] | +0.049 [-0.049, +0.148] | -0.207 [-0.414, +0.000] | +0.095 [+0.040, +0.150] | - | - |
| Arm 1 less student, T1.0 | +0.000 [-0.090, +0.090] | +0.049 [-0.066, +0.164] | -0.138 [-0.345, +0.034] | +0.045 [-0.005, +0.090] | +0.020 [-0.075, +0.115] | +0.154 [+0.051, +0.256] |
| Arm 2 less student, T0.8 | +0.000 [-0.090, +0.100] | +0.148 [+0.049, +0.246] | -0.310 [-0.517, -0.138] | +0.130 [+0.065, +0.200] | +0.100 [+0.010, +0.190] | +0.103 [-0.026, +0.231] |
| Arm 2 less student, T1.0 | +0.030 [-0.070, +0.120] | +0.197 [+0.082, +0.311] | -0.207 [-0.345, -0.069] | +0.060 [+0.010, +0.115] | +0.105 [+0.025, +0.190] | +0.026 [-0.103, +0.154] |
| Arm 2 less arm 1, T1.0 | +0.030 [-0.070, +0.130] | +0.148 [+0.016, +0.279] | -0.069 [-0.276, +0.103] | +0.015 [-0.035, +0.070] | +0.085 [+0.015, +0.155] | -0.128 [-0.256, +0.000] |

| Twin less arm 2 | T0.8 | T1.0 |
|---|---|---|
| E11 dev answered; not early | +0.035 [+0.005, +0.065]; +0.030 [-0.005, +0.065] | -0.005 [-0.050, +0.035]; -0.020 [-0.075, +0.030] |
| E11 CV answered; not early | +0.065 [+0.000, +0.135]; +0.080 [+0.025, +0.140] | -0.010 [-0.065, +0.050]; -0.015 [-0.075, +0.040] |
| E11 early: dev; CV | +0.000 [-0.020, +0.025]; -0.015 [-0.060, +0.030] | +0.030 [-0.005, +0.070]; -0.005 [-0.060, +0.045] |
| E4 stopped; stop s | -0.100 [-0.200, -0.017]; -0.08 [-0.56, +0.24] | -0.017 [-0.150, +0.117]; -0.08 [-0.48, +0.48] |
| E4, counts: answered; interruptible; stopped where both are interruptible | 57 v 57; 48 v 43 (6 arm 2 only, 1 twin only); 38 v 36 of 42 | 57 v 56; 49 v 46; 36 v 38 of 41 |
| E1: all; sentence end; filler or particle | -0.070 [-0.150, +0.020]; -0.131 [-0.230, -0.049]; +0.069 [-0.138, +0.276] | -0.090 [-0.170, -0.010]; -0.148 [-0.262, -0.033]; +0.000 [-0.138, +0.138] |
| E1 take-over starts inside the pause (29 / 39 for arm 2) | -0.080 [-0.150, -0.010] | -0.130 [-0.200, -0.060] |
| e1-jchat (all filler or particle) | -0.077 [-0.179, +0.026] | -0.103 [-0.205, -0.026] |

| Traces | SE-PAD median at 0.24 / 0.8 / 1.2 s: true ends; pauses | P(SE by 2 s), ends; pauses: T0.8 | T1.0 |
|---|---|---|---|
| Student C1 4b, greedy path | -0.8 / -3.2 / -3.4; -4.6 / -3.8 / -4.2 | 0.73; 0.33 | 0.79; 0.43 |
| Mimi 4b, greedy path | -0.6 / -1.1 / -1.3; -4.6 / -4.0 / -3.6 | 0.84; 0.33 | 0.85; 0.44 |
| Arm 1, greedy path | -0.5 / -1.8 / -2.4; -4.2 / -3.9 / -4.5 | 0.78; 0.30 | 0.81; 0.40 |
| Arm 2, greedy path | -2.0 / -0.8 / -1.0; -3.8 / -2.8 / -2.8 | 0.94; 0.46 | 0.95; 0.60 |
| Arm 2, its path at T (gaps at T0.8) | -2.0 / -0.9 / -1.1; -3.9 / -3.2 / -3.2 | 0.57; 0.31 | 0.51; 0.36 |
| Twin, its path at T (gaps at T0.8) | -2.2 / -0.4 / -1.6; -4.6 / -3.9 / -4.1 | 0.57; 0.24 | 0.55; 0.31 |

P(SE by 2 s) = 1 - prod(1 - sigmoid((SE - PAD) / T)) over the silent frames of the path; 200 true ends of E11 dev, 100
pauses of E1. Facts (`20261210T151458Z`; the student's 4b 113/120, 28/51, 28/28): arm 1 4b 113, 28, 28; arm 2 4b 114,
28, 28; no interval wholly below 0. Billed for M7-C1: $260.08 (guide $250), read 2026-12-10 21:37 UTC.
