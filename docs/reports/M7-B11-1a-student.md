# M7-B11: stage 1a on the student, short

Run `M7-B11/20261209T181846Z` (H200): the ear alone, the LoRA at zero, 1,000 updates of 16 at 5e-5 from step 0
(`M7-B6/20261209T163937Z`). Data: 121 J-CHAT parts (188,306 windows, `sentences_rule` 2) and ReazonSpeech alone as
read speech (19,645 windows; the Common Voice windows were not built yet), half of the draws each (`--shares
read:reazonspeech=0.5`). **1b starts from the pack of 750 updates** (decision 0107). No human listened.

## Packs (`hear`, clips alone; less step 0 of run `M7-B6/20261209T164212Z` in points [95%]; rows under `hear/<pack>/`)
| Pack | cv-dev (200) | less step 0 | capped at the reference length | jchat-dev (268, rule 2) | less step 0, by dialogue | capped | loss, its 250 updates |
|---|---|---|---|---|---|---|---|
| step 0 | 19.9% | | | 28.5% | | | |
| `model-000250.pt` | 18.7% | -1.20 [-3.18, +0.77] | -0.79 [-2.61, +1.11] | 31.4% | +2.87 [-0.03, +6.66] | -1.20 [-2.42, +0.11] | 0.794 |
| `model-000500.pt` | 18.3% | -1.61 [-4.25, +1.07] | -1.20 [-3.79, +1.32] | 32.1% | +3.59 [+0.16, +8.31] | -1.40 [-2.82, +0.10] | 0.700 |
| `model-000750.pt` | 18.1% | -1.88 [-4.07, +0.19] | -1.33 [-3.35, +0.58] | 30.3% | +1.77 [-0.29, +4.19] | +0.07 [-1.28, +1.36] | 0.677 |
| `model-001000.pt` | 18.8% | -1.13 [-3.14, +1.02] | -0.72 [-2.60, +1.28] | 32.2% | +3.76 [+0.91, +7.83] | -0.51 [-1.57, +0.52] | 0.656 |

- The rule (`pick`): a pack is worse on jchat-dev only if its plain and its capped interval both lie wholly above
  0; the lowest cv-dev CER among the packs that are not worse is kept, if it is lower than that of step 0. No pack
  is worse and all four are lower on cv-dev (none significantly): the pack of 750, the lowest, is kept.
- Under the first reading (kept only if the cv-dev interval lies below 0) no pack would be kept: the best reaches +0.19.
- The plain jchat-dev gaps are repetition loops of the transcript on 6, 6, 3 and 7 YouTube windows (step 0: none);
  without those windows +0.04, +0.22, +0.81, +0.49, every interval with 0 in it. Sentence rule 2 itself moved the
  gaps by under 0.1 point (docs/reports/M7-B1-jchat-dev.md). Scored again from the kept transcripts on CPUs, nothing
  heard again (`streaming_ear.py::shift`; `heard_sets` and `pick` on the rows of the run): no number differs.

## Stream rows on cv-dev, each against the clips alone of its own pack (`hear --rows`)
| Row | step 0 (M7-B6) | pack of 750, kept (`hear/model-000750/`) |
|---|---|---|
| `tone-20` | +1.64 [-1.16, +4.60] | +5.58 [-2.17, +18.03] |
| `tone-120` | +5.82 [+2.39, +9.65], worse | -0.27 [-2.64, +2.23] |
| `talk-20` | +0.72 [-2.60, +4.25] | 0.00 [-3.12, +3.63] |
| `talk-120` | +1.40 [-1.89, +4.98] | +0.34 [-2.65, +3.77] |

- At the pack of 750 no row is worse by its interval; its `tone-20` is one clip written to 214 characters (158 of
  the row's 163 more errors): single clips that run away move a stream row, either way.

## Stream batches, memory, time, cost
| | |
|---|---|
| A stream (every second micro-batch) | 0-10 s of room tone at the live level, the window, then the windows that follow it in its source, each behind 0-10 s of that tone: 1 to 6 windows, each next one only while 60 s hold it; the sentences joined; the gradient reaches the ear through all of it. How many streams of the run have one window was not measured (windows drawn evenly from 5 to 30 s give `chain` one window in 9.6% of streams, two in 66.1%, three in 22.5%); 10 s of tone is more than the 8.3 s the ear reads back |
| Memory (`fits`: backward, optimizer state) | longest plain micro-batch 80.4 GiB, longest stream micro-batch 96.0 GiB of 140 (limit 112); peak of the run 92.8 GiB; 0 updates out of memory |
| Time; cost at list price (billed under M7-B11: $5.56) | 1.84 s an update (M7-B6, no streams, no shares: 1.71); load 124 s, training 1,873 s, four packs heard in 757 s; 12 updates with `fits` of both batches (`20261209T181509Z`) $0.27, the run with its packs heard in the same container $4.69, the stream rows of the pack of 750 $0.53, the re-scoring on CPUs under $0.05 |

## For the next tasks
- M7-B4: `train --stage 1b ... --start M7-B11/20261209T181846Z/model-000750.pt`, the rates of `[student]` of
  `1b.toml` as they are. Stream batches of its read-out: add `streams = 60` to that table (code and test are
  here). `fits` tries the longest micro-batch of 1a and of the record stages only: 1b has to try its own first.
- Not measured: the 28-item facts probe and the 51 real-speech facts (`streaming_ear.py::measure` loads no pack).
