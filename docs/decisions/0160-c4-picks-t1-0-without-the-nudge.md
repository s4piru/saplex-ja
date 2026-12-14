# 0160 C4 picks T1.0 without the nudge; gate 4's shortfalls are known limits (M7-C4)

**Choice:** the C2 pack is decoded at silence temperature 1.0 with no nudge (`{"nudge": 0, "silence_temperature":
1.0}`, C1's decoding); D5 measures with it. Gate 4 reads E4 as the stored share (stopped of all 60 items), with the
share of the interrupted items beside it. Each shortfall is a known limit with its number in
`docs/reports/M7-C4-evaluation.md`; no run is made to fix one.
**Reason:** by decision 0157, paired on the same items: the nudge changes E11 by +0.005, -0.005 and -0.010 and E4's
stops by +0.033 [-0.017, +0.083] over the three sets (180 items), all inside the noise, and raises E1 from 0.35 to
0.60 (+0.25 [+0.15, +0.34]). The temperature was not measured again (C1 chose 1.0 over 0.8 for E11).
**Undo:** set `nudge` in the engine's profile (4.0 is the old value); no retraining.
