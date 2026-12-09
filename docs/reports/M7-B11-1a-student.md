# M7-B11: stage 1a on the student, short

Run `M7-B11/20261209T181846Z` (H200): the ear alone, the LoRA at zero, 1,000 updates of 16 at 5e-5 from step 0
(`M7-B6/20261209T163937Z`). Data: 121 J-CHAT parts (188,306 windows, `sentences_rule` 2) and ReazonSpeech alone as
read speech (19,645 windows; the Common Voice windows were not built yet), half of the draws each (`--shares
read:reazonspeech=0.5`). **No pack beats step 0: 1b starts from step 0** (decision 0103); M7-B8's condition is
met. No human listened.

## Packs (`hear`, clips alone, paired with step 0 of run `M7-B6/20261209T164212Z`; rows under `hear/<pack>/`)
| Pack | cv-dev (200) | less step 0 [95%] | jchat-dev (270) | less step 0 [95%] | jchat-dev worse | loss, its 250 updates |
|---|---|---|---|---|---|---|
| step 0 | 19.9% | | 29.6% | | | |
| `model-000250.pt` | 18.7% | -1.20 [-3.18, +0.77] | 32.5% | +2.94 [+0.07, +6.39] | yes | 0.794 |
| `model-000500.pt` | 18.3% | -1.61 [-4.25, +1.07] | 33.2% | +3.66 [+0.28, +7.73] | yes | 0.700 |
| `model-000750.pt` | 18.1% | -1.88 [-4.07, +0.19] | 31.2% | +1.68 [-0.66, +4.28] | no | 0.677 |
| `model-001000.pt` | 18.8% | -1.13 [-3.14, +1.02] | 33.2% | +3.67 [+0.65, +7.44] | yes | 0.656 |

- The rule (`pick`): the only pack not worse on jchat-dev is the pack of 750, and its interval on cv-dev reaches
  0: it does not beat step 0. No pack's interval on cv-dev is below 0.
- The references of cer-jchat-dev are of the old sentence rule (117 of 270 differ under rule 2, which the run
  trained on). The stored rows scored against rule 2 (268 windows) differ as much: +2.87, +3.59, +1.77, +3.76.

## Stream rows on cv-dev, each against the clips alone of its own pack (`hear --rows`)
| Row | step 0 (M7-B6) | pack of 750, not kept (`hear/model-000750/`) |
|---|---|---|
| `tone-20` | +1.64 [-1.16, +4.60] | +5.58 [-2.17, +18.03] |
| `tone-120` | +5.82 [+2.39, +9.65], worse | -0.27 [-2.64, +2.23] |
| `talk-20` | +0.72 [-2.60, +4.25] | 0.00 [-3.12, +3.63] |
| `talk-120` | +1.40 [-1.89, +4.98] | +0.34 [-2.65, +3.77] |

- At the pack of 750 no row is worse by its interval; its `tone-20` is one clip written to 214 characters (158 of
  the row's 163 more errors).
- `tone-20` and `tone-120` end with the same 12 s before the clip (the tone repeats every 4 s, the leads differ by
  100 s: samples within 3% of the tone's level, mel within 0.004, computed on a CPU with a stand-in for soxr), and
  the ear reads 8.3 s back plus the running peak of the mel. Yet 64 of 200 texts differ between the two rows at
  step 0 (+4.2 points) and 38 at the pack of 750 (-5.8): single clips that run away move a stream row, either way.

## Stream batches, memory, time, cost
| | |
|---|---|
| Share | every second micro-batch: 2 of the 4 of an update, 8 of its 16 examples |
| A stream | 0-10 s of room tone at the live level, the window, then the windows that follow it in its source, each behind 0-10 s of that tone: 1 to 6 windows, the first always and each next one only while 60 s hold it behind its tone; the sentences joined. How many streams of the run have one window was not measured (windows drawn evenly from 5 to 30 s give `chain` one window in 9.6% of streams, two in 66.1%, three in 22.5%) |
| Loss, gradient | the decoder reads every frame of the stream; the gradient reaches the ear through all of it (10 s of tone is more than the 8.3 s the ear reads back, and the longest stream batch fits) |
| Memory (`fits`: backward, optimizer state) | longest plain micro-batch 80.4 GiB, longest stream micro-batch 96.0 GiB of 140 (limit 112); peak of the run 92.8 GiB; 0 updates out of memory |
| Time | 1.84 s an update (M7-B6, no streams, no shares: 1.71); load 124 s, training 1,873 s, four packs heard in 757 s |
| Cost, list price (billed under M7-B11: $5.56) | 12 updates with `fits` of both batches (`20261209T181509Z`) $0.27; the run with its packs heard in the same container $4.69; the stream rows of the pack of 750 $0.53 |

## For the next tasks
- M7-B4: `train --stage 1b ... --start M7-B6/20261209T163937Z`, the rates of `[student]` of `1b.toml` as they are.
  Stream batches of its read-out: add `streams = 60` to that table (code and test are here); `fits` runs in 1a
  only, so 1b tries its longest batch first. Streams are of windows; record stages freeze the ear and have none.
- Not measured: the 28-item facts probe and the 51 real-speech facts. `streaming_ear.py::measure --model` loads a
  student file of `ear_train`, not a pack with `ear.` keys: `ear.ears` would have to build the ear of a pack.
