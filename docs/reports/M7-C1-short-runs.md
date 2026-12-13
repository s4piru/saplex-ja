# M7-C1: short runs of stage C (the Mimi arm and the student arm, one mix)

**Outcome: the student arm is clearly worse than the Mimi arm on E1 (E4 leans the same way, not clearly); by the
owner's fallback rule C2 was not started (decision 0124).** Stages 2, 3a, 3b, 4a, 4b at a quarter of the updates
(`--v2 --fraction 0.25`, seed 0), data `configs/data/user_side_mix.json` as of `431d344` (no real dialogue in 3b to
4b), one H200 a job, runs under `/runs/M7-C1/`. Mimi arm from the 1b pack `M4-03/20261208T060151Z`, student arm
from `M7-B4/20261209T222420Z/model-001000.pt`; the 1b pack is also `--anchor`, hold weight 1.0. Code: `431d344`
(stages 2 and 3a of the Mimi arm on `a1de35a` and `d84daf9`, the same trainer); main was merged behind the runs. No
human listened.

| Stage | Updates: stage / of 1b | Mimi: run; `fits` peak GiB; s an update; KL to 1b at the start; job | Student: the same |
|---|---|---|---|
| 2 | 636 / 114 | `20261209T234640Z`; 93.2 / 76.4; 0.44 / 0.98; 0.000; 624 s, $1.06 | `20261210T010618Z`; 94.5 / 77.4 / 87.5; 0.48 / 1.32; 0.000; 801 s, $1.36 |
| 3a | 717 / 127 | `20261209T235746Z`; 96.4 / 76.4; 0.67 / 1.04; 0.238; 896 s, $1.53 | `20261210T012010Z`; 97.7 / 77.4 / 87.5; 0.78 / 1.33; 0.035; 1,061 s, $1.81 |
| 3b | 313 / 62 | `20261210T001630Z`; 93.3 / 77.3; 3.50 / 6.60; 0.337; 1,758 s, $3.00 | `20261210T013835Z`; 94.0 / 77.5 / 87.6; 4.16 / 7.79; 0.036; 2,233 s, $3.81 |
| 4a | 250 | `20261210T004656Z`; 93.2; 3.35; 1,026 s, $1.75 | `20261210T021622Z`; 93.9; 4.78; 1,379 s, $2.35 |
| 4b | 250 | `20261210T010432Z`; 99.0; 3.28; 1,028 s, $1.75 | `20261210T023955Z`; 99.7; 4.54; 1,315 s, $2.24 |

`fits`: records / questions / streams, of 140 GiB (112 allowed); no update was left out. Seconds an update: from
`drawn`; in 4a and 4b the mean of the log by steps. Training: Mimi 1.48 h, $9.09; student 1.89 h, $11.57 (list
price). The longest example of 3b reaches the cut of 2,048 frames on the real data; the `frames` 2,462 in both
results of 4a is a record's uncut length (cut at 2,048 in training; `frames_of` is repaired). The student's
read-out left out 48 windows with a recording of a dev question; the Mimi arm's windows of codes name no clip, so
B4's dev recordings cannot be left out of its read-out.

**The arms differ in more than the ear.** The stage data, the questions of the updates of 1b, their counts and the
hold are the same. The windows that these updates read out (114 + 127 + 62 an arm) are not: codes of Common Voice
clips, of user turns and of M4-03 in the Mimi arm; J-CHAT and ReazonSpeech audio in the student arm, every second
micro-batch a stream batch of up to 60 s, with detail weights. And the Mimi arm trains its audio adapter in 3b, 4a
and 4b (5e-05), while the student's ear is frozen from stage 2 on. The gaps below are of the arms as run.

## Facts by stage (the trainer's path, turn by turn; every pack of an arm in one container, paired with its 1b)

Probe: the 28 records of `M3-03/20261206T150254Z`, answered as `answer` asks the new ear. Real speech:
`facts-common-voice-dev`. Designed: `facts-dev-voices`. Difference to the arm's 1b over the 199 items [95%]; runs
`20261210T001348Z`, `012216Z` (Mimi), `030224Z` (student).

| Pack | Mimi: probe of 28; real speech of 51; designed of 120 | all less 1b | Student: the same | all less 1b |
|---|---|---|---|---|
| 1b | 10; 1; 21 | | 27; 28; 114 | |
| 2 | 16; 3; 41 | +0.141 [+0.085, +0.201] | 28; 27; 111 | -0.015 [-0.050, +0.020] |
| 3a | 18; 3; 44 | +0.166 [+0.095, +0.236] | 28; 30; 118 | +0.035 [-0.005, +0.080] |
| 3b | 16; 4; 42 | +0.151 [+0.085, +0.216] | 28; 28; 114 | +0.005 [-0.035, +0.045] |
| 4a | 18; 2; 43 | +0.156 [+0.095, +0.221] | 28; 28; 113 | +0.000 [-0.040, +0.045] |
| 4b | 18; 3; 43 | +0.161 [+0.095, +0.226] | 28; 28; 113 | +0.000 [-0.040, +0.040] |

- **No stage loses content** in either arm. The student keeps what its 1b has through 4b, also in 4a and 4b,
  which have no update of 1b and no KL (probe and real speech, 79 items: 4a and 4b each 56, lost 2 and won 2
  against 3b's 56; 3b less 1b +0.013 [-0.076, +0.101]). The Mimi arm's 1b never held the facts (22 of 171); it
  gains with the updates of 1b (M4-03 without them: 10 to 8 of the probe after stage 2).

## Timing check (the 4b packs in the served engine; `configs/eval/c1_timing.json`, the same items, paired)

Packs `20261210T013428Z` (Mimi) and `031732Z` (student); runs `013505Z` and `031900Z`; baseline: the served
model in M7-A2 (`20261209T071119Z`, `071255Z`). Turns of E11 are 200 in 40 conversations.

| Measure | Baseline | Mimi arm | Student arm | Student less Mimi [95%], p |
|---|---|---|---|---|
| E11 dev voices: turns answered; conversations all answered | 191; 32 | 193; 34 | 194; 35 | +0.005 [-0.025, +0.040], 1.00 |
| E11 Common Voice dev: turns answered; conversations | 162; 16 | 174; 22 | 177; 23 | +0.015 [-0.030, +0.060], 0.48 |
| E11 Common Voice dev: turns answered early | 2 | 4 | 10 | +0.030 [+0.005, +0.060], 0.13 |
| **E1: taken over in the pause, of 100 (lower is better)** | 32 | 41 | **70** | **+0.290 [+0.180, +0.400], < 0.0001** |
| E4: stopped, of 60 (of those interrupted) | 46 (49) | 45 (48) | 37 (46) | -0.133 [-0.283, +0.000], 0.10 |
| **E4: responded behind the barge-in, of 60** | 46 | 44 | **35** | **-0.150 [-0.300, -0.017], 0.06** |

## The rules of 2026-12-10 for C2

1. **Fallback: fired, by E1 alone** (70 of 100 thinking pauses taken; E11 a tie, median delay 0.88 s against 0.80).
   E4 is weaker support: responded is borderline (p 0.06, the interval ends one item from 0), stopped a tie.
2. 4a and 4b lose nothing (0 of 79 net): no updates of 1b and no KL in 4a and 4b.
3. The facts after 3b are not below 1b: the hold weight stays 1.0. Its cost to timing was not separated (no
   ablation): timing holds with it in the Mimi arm (against the baseline E1 +0.09 [-0.02, +0.20]), not in the
   student arm, and nothing here says whether the KL, the ear or another difference above is the cause.
4. No miss that the mix explains: both arms heard the same mix of stage data and tie on E11 Common Voice; the 28 of
   51 on real speech is the 1b pack's own. The second mix was not measured: its 3b (`20261210T033645Z`, main's
   manifest, $3.86) ran and its 4a was stopped when the owner cut it. No ablation, no E3, E2, E5.

Billed for M7-C1: $55.82 of $100 at 05:24 UTC on 2026-12-10 (the smoke included).

Step 2 (the pause turns, the two delay arms and the third arm): `docs/reports/M7-C1-pause-arms.md`.
