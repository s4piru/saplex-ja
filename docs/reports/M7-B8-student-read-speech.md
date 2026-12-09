# M7-B8 The student once more, with read speech

Code: spec 04, "Streaming ear". No human listened. Rule fixed beforehand: a file becomes the base only if its
cer-common-voice-dev is lower than run `M7-B5/20261209T151016Z` (paired 95% interval below zero) and its cer-jchat-dev
not higher.

## Run `M7-B8/20261209T193655Z` (one L40S)
| Fact | Value |
|---|---|
| Start | the base student `M7-B5/20261209T122543Z/model.pt`, new AdamW state, running floor (`ear.causal`) |
| Data | 108.6 h, 64,417 windows: ReazonSpeech archives 001-00c 81.5 h (all of it; 8 archives built by M7-B7 for this, 54.6 h, $0.04) and J-CHAT 27.2 h of B5's 121 parts with seed 0; leak checks (`jchat.parts`, `heldout.check_clips`) before the first update: none |
| Updates | 10,000 of 4, 31 min, $1.37; files `model-005000.pt` and `model.pt` (= 10,000) |
| Memory | longest batch with backward and AdamW 11.0 GiB, peak 11.05 GiB of 44.4; no batch skipped |
| Distance train / dev (base at 30,000: 0.362 / 0.363) | 1,000: 0.364 / 0.364; 5,000: 0.362 / 0.363; 10,000: 0.360 / 0.363 |

## Measure (`streaming_ear.py::measure --model`, one H200 each, mel of a stream; `::shift --against M7-B5/20261209T151016Z/after`, rule-2 references)
| File (rows) | cv-dev plain / capped | less base, plain [95%] | capped [95%] | jchat-dev plain / capped | less base, plain [95%] | capped [95%] | facts / 51 | probe / 28 | cost |
|---|---|---|---|---|---|---|---|---|---|
| base `M7-B5/20261209T151016Z/after` | 19.84 / 19.23 | | | 28.52 / 22.28 | | | 28 | 22 | |
| 5,000 `M7-B8/m5k-20261209T202516Z/after` | 21.59 / 21.07 | +1.74 [-0.88, +5.13] | +1.85 [-0.72, +5.23] | 31.19 / 23.14 | +2.66 [+0.51, +5.23] | +0.86 [-0.09, +1.95] | 31 | 24 | $0.97 |
| 10,000 `M7-B8/m10k-20261209T202521Z/after` | 22.96 / 21.66 | +3.11 [+0.04, +7.08] | +2.43 [-0.14, +5.80] | 29.41 / 22.77 | +0.88 [-0.73, +2.83] | +0.48 [-0.37, +1.26] | 26 | 25 | $0.95 |

- CER in %; offline encoder in both runs: cv-dev 12.9, facts 39, probe 27. jchat-dev bootstrap over dialogues.

## Result
Rule (the lead's, fixed before scoring): pass = cv-dev lower with the plain interval wholly below zero, and jchat-dev
not worse (worse = plain and capped intervals both wholly above zero). **No file passes**: both are higher on cv-dev
(neither is worse on jchat-dev by this rule). The base stays `M7-B5/20261209T122543Z/model.pt` (decision 0105); no
code for packs that name their base; 1b starts from where the lead's M7-B11 decision puts it. No third run.
Cost of M7-B8: $3.29 at list price (+ tables and shifts, cents); M7-B7 windows $0.04.

The code of this run (windows over several sources with shares, a start from a student file) is not on main: branch
`exp/M7-B8-student-read-speech` (pull request #232, closed unmerged), since no further run of it is planned.
