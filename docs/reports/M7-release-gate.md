# M7-D5 The release gate (gate 4)

**Gate 4 is approved with known limits (decision 0172).** Candidate: the C2 mouth `M7-C2/20261214T000634Z` (T1.0, no
nudge, decision 0160) with the D3 head `M7-D3/20261214T062358Z` (bias 0, net off, 0162) behind its switch: the owner's
decision of 2026-12-14, taken before the head's sealed rows were read (0171). Releasing is the owner's action.

- **The head misses three bars:** 0.686 of native mode on sealed Common Voice (24 against 35 of 45) against 0.80; copy
  errors on numbers and names 6/30 = 0.200, at the bound 0.20 of 0169, not under it; on the sealed designed voices E4
  stops 0.48 s later [+0.08, +0.72] than with the head off. Also: Common Voice turn 2 0.868 without the measurement
  items.
- **The mouth misses:** E1 0.35 against 0.30; E4 stopped 0.817 / 0.800 sealed and 0.700 dev against 0.90, medians 0.96 /
  1.20 / 1.20 s; E2 placement 0.765 / 0.844 against 0.9; Common Voice E11 0.860 with the measurement items (lowest turn
  0.775); levels 2 and 3 (0167).

Every row on the plain sets (0169), sealed sets read once at `--gate 4`. Marks by number; differences head on less head
off (mouth less M4-03 for facts), paired 95% intervals, McNemar p. Head off = the mouth's plan, head on = the head's.

| Condition (bar) | Head off | Head on | Paired / note | Mark |
|---|---|---|---|---|
| E11 sealed designed voices: every turn >= 0.9, p50 <= 1.0 s | 40, 38, 39, 40, 37 of 40, lowest 0.925; 0.72 s | 40, 40, 38, 37, 39, lowest 0.925; 0.72 s | +0.000 [-0.030, +0.030] | pass / pass |
| E11 sealed Open JTalk | 40, 37, 40, 39, 39, lowest 0.925; 0.72 s | 40, 36, 38, 40, 40, lowest 0.900; 0.72 s | -0.005 [-0.030, +0.020] | pass / pass |
| E11 sealed Common Voice, with the measurement items | 172/200 0.860, lowest turn 0.775; 0.56 s | 181/200 0.905, lowest 0.825; 0.64 s | +0.045 [0.000, +0.100] | miss / miss |
| the same without them (off: 20 items, 8 backchannel and 12 tail; on: 9, 1 and 8) | 172/180 0.956, lowest 0.921 | 181/191 0.948, lowest 0.868 | | pass / miss (turn 2) |
| E11 dev >= 0.9 (C4, logged) | 0.980, 0.970 | | | pass |
| E3 >= 0.95 (logged; head on: dev) | 0.971 | 0.983 | +0.017 [-0.033, +0.083]; delay +0.08 s [0.00, +0.16] | pass |
| E1 <= 0.30 (logged; head on: dev) | 0.35 | 0.35 | +0.000 [-0.080, +0.080] | miss / not worse |
| E4 >= 0.90, median <= 1.0 s, dev records | 0.700, 1.20 s | 0.717, 1.52 s | +0.017 [-0.117, +0.167]; both stopped (34): -0.08 s | miss / not worse |
| E4 sealed designed voices | 0.817, 0.96 s, 27 within 1.0 s | 0.750, 1.36 s, 14 | -0.067 [-0.183, +0.050]; both stopped (41): +0.48 s [+0.08, +0.72] | miss / worse on delay |
| E4 sealed Open JTalk | 0.800, 1.20 s | 0.833, 1.04 s | +0.033 [-0.083, +0.150]; delay -0.16 s [-0.40, +0.32] | miss / not worse |
| E5 >= 0.50 (logged; head on: dev) | 0.65 | 0.75 | +0.100 [-0.050, +0.250] | pass |
| Facts v2 not worse than M4-03: sealed designed voices | 75/120 0.625 against 15/120 0.125 | | +0.500 [+0.400, +0.600] | pass |
| the same, Open JTalk | 73/120 0.608 against 2/120 0.017 | | +0.592 [+0.500, +0.675] | pass |
| the same, Common Voice | 12/45 0.267 against 2/45 0.044 | 24/45 0.533 | +0.222 [+0.067, +0.378]; head on against off +0.267 [+0.133, +0.400] | pass |
| E2 rate >= 0.0445 a second | 0.0609, 0.0578 | | | pass |
| E2 >= 0.9 of them 0.2-1.0 s behind a clause end | 0.765, 0.844 | | | miss |
| On topic, level 2, unheard voice: clearly above 12 of 35 | 32/35 (3 partly), head loaded and off | | M4-03 8/35 blind: 24 against 0, p 1.2e-7; against M6-08's 12/35: 20 against 0, p 1.9e-6 | pass |
| Load test 20/20; levels 2 and 3 (C5) | 20/20; 76/80 | 78/80 | below 0.9 at one turn each (0167) | pass; limit |
| Accuracy >= 0.8 of native mode, sealed Common Voice | | 24/45 against native 35/45: 0.686 (numbers 19/26 and 24/26, times 0/3 and 2/3, names 5/16 and 9/16) | 11 against 0, p 0.001 | miss |
| Median latency <= 1.0 s, delegated turns included | | facts 0.72 / 0.72 s; E11 0.72 / 0.80, 0.72 / 0.80, 0.64 / 0.64 s | 58 of 69 fact turns delegated | pass |
| The mouth's step p99 < 80 ms, head running | | 57.0, 55.1, 55.9, 54.6 ms | over 80 ms: 3, 1, 0, 1 steps; longest 112.4 ms | pass |
| Copy errors, numbers and names, < 0.20 (0169) | | 6/30 = 0.200 (numbers 3/22, names 3/8; times 2/2) | dev: 2/25 Common Voice, 7/29 designed voices | miss |

**Known limit, the late stops after a delegation** (dev E4, 60 items, `M7-D5/20261214T134430Z` run 1 against
`M7-C2/20261214T000730Z` run 6): stopped 0.717 against 0.700, +0.017 [-0.117, +0.167]; medians 1.52 against 1.20 s, on
the 34 items both stopped 1.60 against 1.68 s, -0.08 [-0.56, +0.80]; within 1.0 s 13 against 17. Of the 30 head-on stops
later than 1.0 s, 14 came in turns without a delegation (late with the head off too: 12 of 13), 16 after one, where the
head off stopped 6 within 1.0 s, 5 later and 5 not at all: about 6 in-time stops of 60 lost. At the barge-in the head's
script is closed and nothing more is fed; the mouth voices the script it already holds. Trained behavior: no rule.

**On topic:** the 35 answers of level 2 in the unheard voice (M6-08's seven conversations, the head loaded and off) and
M4-03's 35 of `M6-08-texts.md`, shuffled together and read blind before the key was opened (yes, partly, no; on M4-03
the reading agreed with M6-08's in 25 of 35); McNemar by question. No human listened.

**Runs** (list USD): native mode on `facts-common-voice-sealed` `M7-D5/20261214T134223Z` (0.13, copied to
`M7-D5/native-sealed.json`); the mouth `…134252Z` (`d5_mouth.json`, 24.05); M4-03 `…134328Z` (`d5_baseline.json`, 9.16);
the head on dev `…134430Z` (`d5_head_dev.json`, 11.99); the head `…153905Z` (`d5_head.json`, 22.23); level 2 by
`scripts/check_live.py`, recordings `20261214T154257Z-1000` to `-1007`, synthetic voices (1.10).
`/runs/M7-A1/used.jsonl`: 56 lines, **20 at gate 4**, one per set and run (native mode 1, mouth 10, M4-03 3, head 6).

**Still the owner's:** her own voice on a closed deployment (`SAPLEX_RECORD=1`); the release (step 3 of `M6-release.md`
with `SAPLEX_HEAD`, from main after D5) and the staging steps of 0163 (the deployed load test, one start and one restore
of the memory snapshot, iPhone and Android); Lemon's release values (M7-L3).

**Bill:** D5 $80.98 billed (read 2026-12-14 19:10 UTC; the dry runs and checks before the gate $12.23, the runs above
$68.66 at list price); the ceiling was $100.
