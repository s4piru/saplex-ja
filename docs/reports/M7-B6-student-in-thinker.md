# M7-B6: the thinker hears through the student (step 0)

Pack of step 0: `M7-B6/20261209T163937Z/model.pt` (`train_thinker.py::student`): the base student of decision 0099,
nothing trained, LoRA at zero; 782 keys, 37.76 M trained parameters of the ear. No human listened. Billed for the
task: $2.37 (check and rows $0.80, the run with 40 samples $0.48, 1a $0.62, the rest the pack).

## Step-0 check and rows (`hear`, run `20261209T164212Z`, the trainer's path, paired clip by clip)
| Row | Set (clips) | CER | against | difference [95%] | worse |
|---|---|---|---|---|---|
| clip alone, soxr | cer-common-voice-dev (200) | 19.9% | decision 0099: 19.8% | +0.10 [-0.92, +1.17] | no |
| clip alone, soxr | cer-jchat-dev (270) | 29.6% | decision 0099: 29.7% | -0.13 [-1.00, +0.88] | no |
| `down`: `ear.down` in the place of soxr | cv-dev | 20.0% | clip alone | +0.07 [-1.34, +1.31] | no |
| `tone-20`: 20 s of room tone at the live level, the clip | cv-dev | 21.6% | clip alone | +1.64 [-1.16, +4.60] | no |
| `tone-120`: 120 s of room tone, the clip | cv-dev | 25.8% | clip alone | +5.82 [+2.39, +9.65] | **yes** |
| `talk-20`: another clip, 10 s of room tone, the clip | cv-dev | 20.7% | clip alone | +0.72 [-2.60, +4.25] | no |
| `talk-120`: the same in 120 s | cv-dev | 21.4% | clip alone | +1.40 [-1.89, +4.98] | no |

- Decision 0099's rows: run `M7-B5/20261209T151016Z` (`after`), same clips and order. No gap in the error rate,
  but 23 and 129 clips are written differently. The 40 samples of silence of M7-B5's stream behind each clip are
  not the cause: with them (run `20261209T165306Z`, a line not in the code) 24 and 113 still differ (19.9%; 30.1%,
  +0.44 [-0.48, +1.49]), and that run and the first differ in 1 clip of 200 on cv-dev. The share grows with the
  text (15 and 68 characters a clip). Cause not isolated: on a CPU the vectors equal M7-B5's within 1e-5 (test);
  on the GPU the two paths were not compared. There the trainer hears one clip at a time with the mel made on the
  GPU in float32 and writes under autocast; M7-B5 heard a padded batch with the mel made on the CPU and cast to
  bf16, and wrote in bf16 without autocast.
- A stream row is worse, so stage 1a needs the stream batches of the plan (section 5): long room tone alone fails.

## Stage 1a on the student, 20 updates (run `20261209T165345Z`, H200; load 318 s, both checks and the updates 43 s)
| | student ear | Mimi ear (M7-B2) |
|---|---|---|
| Windows | 207,951: 121 J-CHAT parts, `read:reazonspeech` (4 parts, `check_clips` passed) | J-CHAT |
| Longest micro-batch, forward and backward, with the optimizer's state (`fits`) | 77.9 GiB of 140 | - |
| Peak over the run | 78.0 GiB | 72.3 GiB |
| Seconds per update (16 windows) | 1.71 | 0.99 |

- As this run was: `fits` tried the micro-batch with the most audio (since repaired: the most frames plus
  characters, so M7-B11's `worst` in result.json may be another batch and number), and the loss made the mel
  inside its autocast (on a CPU a bf16 matmul, not checked on the GPU; since repaired to float32, as `hear`
  measures). Memory and time do not depend on the second; M7-B11 starts from the pack of step 0, not from here.

## For the next tasks

- M7-B11: `train --stage 1a --data jchat:<parts>,read:reazonspeech --start M7-B6/20261209T163937Z` (1,000 updates,
  a pack every 250: about 30 min); its step 0 is the table above, `hear --against M7-B6/20261209T164212Z/clip`
  pairs a pack with it. Still B11's: the stream batches, the `sentences_rule` check, the shares.
- M7-B9: record stages, `duplex_loss.inputs`, `hear --data`, `answer`, `teach` and `measure_ear.py` read Mimi
  codes only; `thinker_loss.user` is where a wave becomes vectors. `hear --rows` gives B4 its stream rows.
  Until then `hear --data`, `pauses` and `train` of the record stages refuse a student pack before the load
  (`loaded(codes=True)`, to take away there).

## M7-B9: stage 3b on the student, 10 updates (run `M7-B9/20261209T180950Z`, H200, from the pack of step 0)
| | student ear | Mimi ear (M3-03, `M3-03-3b.md`) |
|---|---|---|
| Dialogues | 351 of M2-04 (`073125Z`, `073136Z`), the user's wave through `ear.down` | 5,077 |
| Longest micro-batch with the optimizer's state (`fits`) | 93.5 GiB of 140 | - |
| Peak over the run | 91.9 GiB | 93.5 GiB |
| Seconds per update (2 x 6 dialogues of 2,048 frames) | 5.12 | 3.4 |

- Load 109 s, `fits` and the 10 updates 59 s; billed $0.32 with the CPU `check`. Loss 13.9: nothing of the
  duplex stages is trained in this pack. No read-ahead: the loader was not timed on the GPU; on a laptop
  `user_wave` takes 0.08 s for a dialogue of 2,048 frames, at most about 0.9 s of an update of 12.
