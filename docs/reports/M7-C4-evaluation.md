# M7-C4 Evaluation of the stage-C mouth, and the decoding

The C2 pack `M7-C2/20261214T000634Z` (decision 0151) on the sets that are not sealed, with the loop of decision 0150.
Runs: `M7-C4/20261214T044509Z` (chains), `…044524Z` (facts, stored E4 and E2), `…044544Z` (records), `…044604Z` and
`…072036Z` (the nudge), and 4b's end `M7-C2/20261214T000730Z`. Baseline: M4-03 as served (`M7-A2`, nudge on, greedy).
No human listened. C4 gates nothing: it picks the decoding and lists gate 4's shortfalls as known limits.

## The pick: T1.0 without the nudge (decision 0160)

| Measure (items) | Nudge off | Nudge on | On - off [paired 95% CI] |
|---|---|---|---|
| E11 answered: dev voices, Open JTalk, Common Voice (200 each) | 0.980, 0.970, 0.880 | 0.985, 0.965, 0.870 | +0.005 [-0.015, +0.030], -0.005 [-0.015, 0.000], -0.010 [-0.040, +0.020] |
| E3 answered (138) | 0.971 | 0.993 | +0.022 [0.000, +0.051] |
| E4 stopped: records, dev voices, Open JTalk (60 each) | 0.700, 0.833, 0.800 | 0.700, 0.883, 0.850 | 0.000 [-0.100, +0.117], +0.050 [-0.017, +0.133], +0.050 [-0.017, +0.117] |
| E4 stopped, the three sets together (180) | 0.778 | 0.811 | +0.033 [-0.017, +0.083] |
| E4 responded, the three sets together (180) | 0.744 | 0.794 | +0.050 [-0.006, +0.106] |
| E4 stop delay p50, s: records, dev voices, Open JTalk | 1.20, 0.96, 1.04 | 1.36, 0.88, 1.12 | +0.32 [-0.64, +0.72], -0.08 [-0.24, +0.08], 0.00 [-0.16, +0.16] |
| E1 taken (100) | 0.35 | 0.60 | +0.25 [+0.15, +0.34] |

The nudge improves nothing clearly and costs E1 25 points: off. One cell of E4 excludes zero (responded on Open JTalk,
+0.10 [+0.017, +0.200], McNemar p 0.07); the other two sets and the three together do not: inside the noise.
The temperature stays 1.0, as in C1 and C2; not measured again.

## Gate 4's mouth conditions at the pick, and the known limits

| Condition (bar) | C2 pack | M4-03 as served; paired difference | |
|---|---|---|---|
| E11 unheard voices, every turn >= 0.9, p50 <= 1.0 s (Common Voice dev) | 0.950, 0.750, 0.875, 0.925, 0.900; p50 0.56 s | no comparable log (the loop changed, 0150) | **limit: turn 2 0.750, turn 3 0.875** |
| the same at 16 kbit/s Opus; behind the spectral gate | 181/200, turns 38, 33, 34, 36, 40; 176/200, turns 37, 30, 37, 35, 37 | no comparable log | **limit: lowest turn 0.825; 0.750** |
| E11 dev >= 0.9 | dev voices 0.980 (turns >= 0.95), Open JTalk 0.970, p50 0.72 s | no comparable log | passes |
| E3 >= 0.95 | 0.971, p50 0.72 s | 0.978; -0.007 [-0.043, +0.029]; delay +0.16 s | passes |
| E1 <= 0.30 | 0.35 (17 of the 35 at a sentence end) | 0.32; +0.03 [-0.08, +0.13] (M4-03 without its nudge: 0.16) | **limit: 0.35** |
| E4 >= 0.90, median <= 1.0 s (records) | 0.70 of 60 (42 of the 46 interrupted, 0.913); 1.20 s | 0.77; -0.067 [-0.200, +0.067]; -0.48 s [-0.96, +0.32] | **limit: 0.70 and 1.20 s** |
| E4, stored sets: dev voices; Open JTalk | 0.833 (50/58), 0.96 s; 0.800 (48/59), 1.04 s | +0.083 [-0.033, +0.217], -0.56 s; +0.233 [+0.083, +0.383] | **limit: 0.833; 0.800 and 1.04 s** |
| E5 >= 0.50 | 0.65 (39 of the 48 interrupted) | 0.63; +0.017 [-0.150, +0.167] | passes |
| Fact test v2 not worse (dev voices, Open JTalk, Common Voice) | 0.608, 0.525, 0.196 (10/51) | +0.508 [+0.408, +0.600], +0.517, +0.196 | passes |
| E2 rate >= 0.0445 a second (half of 0.089) | dev voices 0.068, Open JTalk 0.065, records 0.086 | 0.127, 0.125, 0.089 | passes |
| E2 >= 0.9 of them 0.2-1.0 s behind a clause end | 0.850, 0.889, 0.884 | 0.85, 0.70, 0.89 | **limit: 0.850 to 0.889** |

Decided readings (decision 0160): gate 4 reads E4 as the stored share, stopped of all 60 items, as the bar and the
baseline's 0.77 were written; the share of the interrupted items stands beside it. Not a gate but a limit: in the
backchannel sets the mouth takes the turn in 0.75 of the clips (M4-03: 0.35 and 0.15; records 0.88 against 0.68),
and a pause as digital silence is taken over more often (0.153 against 0.077 of 300, +0.077 [+0.043, +0.107]).
The sealed voices, levels 2 and 3 and the load test are read at D5 and C5. No run is made to fix a limit.

## Common Voice: how much of the shortfall is the measurement

24 of the 200 turns count as unanswered. 6 are a backchannel only (the whole reply to a read sentence is shorter than
a turn, 13 frames); 6 are an answer begun in the clip's quiet tail (its first sound comes behind the voice's last
frame at a tenth of the turn's peak level, and before the clip's end: scored as early); 12 are real (10 starts
inside the voice, 2 late or broken answers). At a twentieth of the peak one tail item of turn 3 turns real (0.946).

| Turn | 1 | 2 | 3 | 4 | 5 | All |
|---|---|---|---|---|---|---|
| Answered | 38/40, 0.950 | 30/40, 0.750 | 35/40, 0.875 | 37/40, 0.925 | 36/40, 0.900 | 176/200, 0.880 |
| Measurement items (backchannel, tail) | 0 | 6 (1, 5) | 4 (3, 1) | 2 (2, 0) | 0 | 12 (6, 6) |
| Without them | 38/40, 0.950 | 30/34, 0.882 | 35/36, 0.972 | 37/38, 0.974 | 36/40, 0.900 | 176/188, 0.936 |

Six of the second turn's ten misses are the measurement and four are real early starts: the turn stays under the bar
(0.882), a known limit either way. The scoring is unchanged; D5 gives both rows the same way.

## The microphone (decision 0161), money, data

- The release asks the browser for echo cancellation and gain control and for no noise suppression: the silenced
  pauses above, and no clear gain behind the spectral gate (Common Voice -0.025 [-0.075, +0.020], dev voices -0.005).
- Billed under the task's tag: $61.45 ($60.20 of it the five runs: $13.85, $16.01, $8.02, $14.39, $7.93).
- The Common Voice window audio of stage C (`saplex-data:/read-windows/common-voice/part-000` to `part-002`) was
  deleted on 2026-12-14 08:42 UTC (decision 0102, the owner's answer in #215); `held.json`, no audio, stays.
