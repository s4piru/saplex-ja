# M7-A3 A voice-diverse user side: tools, pilot and full build

Tools: `saplex.datagen.augment`, `saplex.datagen.user_side`, `saplex.cloud.user_side`, `scripts/user_side.py`
(spec 03, "User side"). No training run has read these sets yet, and no human listened.

## Pilot (decision 0077)

Processed: `M7-A3/20261209T034208Z`, 200 records (3.51 h) of the four kinds, 26 voices. Real: 90 single turns and 26
dialogues; their shards on `saplex-runs` were deleted, and the full build composed the same replies again onto
`saplex-data` (`20261209T212245Z`). Every record is `train`, read back as written, and passes `check_record`.

Steps in the 200 chains: level 200, voice 145, band 106, Opus 105, gate 68, tone 53, silence 46. Qwen3-ASR heard
the first user utterance of 60 records before and after the chain; kana CER of "after" against "before":

| Chains with | Utterances | CER | Above 0.20 |
|---|---|---|---|
| all | 60 | 1.21% (39 of 3,226) | 0 |
| voice / band / Opus / gate / tone / silence | 47 / 36 / 31 / 23 / 16 / 15 | 1.34% / 1.38% / 0.82% / 1.15% / 1.49% / 0.88% | 0 |

Pilot fetch: Common Voice has 3,487 speakers outside `test.tsv` and `dev.tsv` (3,408 with 5 usable clips, 210,740
clips); 65 of 90 clips and 31 of 50 of ReazonSpeech kept; user speech at -36.9 to -10.5 dBFS in the records.

Pilot cost: $0.75 at list price (process $0.13, fetch $0.13, reply $0.31, real $0.17, checks $0.01).

## The full build for stages 2 to 4b (2026-12-09)

Real records lie on the private volume `saplex-data` below `user-side/records/` (a trainer names
`/data/user-side/records/<set>`); the processed ones on `saplex-runs` below `M7-A3/<run>/<source number>/`.
Manifest: `configs/data/user_side_mix.json` (seed 0); `--data configs/data/user_side_mix.json:<stage>`.

| Pool, kind | Runs or sets | Records | Hours |
|---|---|---|---|
| processed, single turns | `M7-A3/20261209T190954Z` (16 parts) | 9,727 | 47.53 |
| processed, dialogues | `M7-A3/20261209T164425Z` (30 parts) | 5,077 | 125.22 |
| processed, barge-in (of M7-A4) | `M7-A3/20261209T204506Z` (4 parts) | 675 | 15.65 |
| processed, backchannel | `M7-A3/20261209T204424Z` (4 parts) | 2,133 | 32.27 |
| real, single turns: ReazonSpeech clips of B4 (`user-side/20261209T083652Z`, the first 4,200), without B4's dev clips | `20261209T170037Z-train`, `…191325Z-train`, `…192944Z-train` | 3,612 | 15.82 |
| real, single turns: Common Voice and ReazonSpeech of `user-side/20261209T054946Z`, `…034208Z` | `20261209T210743Z`, `…212245Z` | 253 | 1.00 |
| real, dialogues (Common Voice speakers of those two fetches; not in the manifest, decision 0107) | `20261209T210743Z-3b`, `…212245Z-3b` | 96 | 1.22 |
| plain | `[sets]` of `configs/data/user_side.toml` (M1-10, M1-11, M2-04, M7-A4, M4-02) | 17,612 | 220.7 |

The single turns count M1-10's records of `train` with more than one turn (9,727; the trainer keeps 8,952).
Yields: replies kept 4,092 of 4,200 ReazonSpeech clips, agent clips that pass 3,672 (90%), records 3,670. 58 of
them speak a clip that B4's question build holds in its dev split: `clean` copied the three sets without them
(`-train`; the full sets stay), and the manifest names the copies.
Recognizer on processed samples (first user utterance before and after): kana CER 0.86% (32 single turns), 1.11%
(60 dialogues), 0.94% (8 barge-in), 0.69% (8 backchannel); none above 0.20.

| Stage (`--data …:<stage>`) | Folders | Records read | Hours | real / processed / plain |
|---|---|---|---|---|
| 2, 3a | 15 | 9,201 | 42.9 | 42% / 33% / 25% |
| 3b | 30 | 5,139 | 126.2 | 0 / 54% / 46% (real dialogues to come) |
| 4a (3b + 8 x barge-in) | 62 | 10,419 | 247.7 | 0 / 52% / 48% |
| 4b (4a + backchannel) | 66 | 12,441 | 278.4 | 0 / 51% / 49% |

Audio check (`scripts/user_side.py::audio`, every 10th record of every folder of the manifest read):
every record of the 56 folders has `audio.flac` (18,428 records); every one read (1,871) is 24 kHz, two channels of
its frames; channel 0 is louder than channel 1 where the user speaks in 1,865. The 6 others are processed 4a and 4b
records whose user speaks under the agent (barge-ins, backchannels) at a drawn level down to -35 dBFS.

Worst case first (`process --longest 8`, `M7-A3/20261209T164035Z`: the 8 longest records of the longest 3b and 4a
runs, up to 200 s): 2.8 GiB of the L4's 24 GiB at the peak; the TTS of the replies peaked at 13.7 GiB (batch 16).
Losses: the first dialogue jobs stopped at their 2 h deadline with 24 of 30 parts (`--run` finished the 6); the
first `real` lost its recognition to the deadline while it waited for an L4 (now `hear_job`, in parts of 200).

| Cost (list price, tag M7-A3) | |
|---|---|
| processed: dialogues $5.05 (two jobs of 2 h, then $0.81), single $1.37, barge-in $0.62, backchannel $1.27, worst case and samples heard $0.13 | $8.44 |
| real: 4 reply runs $3.81, 5 `real` chains and the audio check about $6.0 (the rest of the bill) | about $9.8 |
| **Billed under M7-A3 this month, pilot included** | **$19.00 (the full build $18.21)** |

## Not done, and limits

- Common Voice dialogues (the real share of 3b, 4a, 4b): the day's downloads were spent. After the reset (about
  23:55 UTC), with ONE download: `fetch --speakers 1320 --each 6 --utterances 0 --minutes 120`, then `reply
  --clips <fetch run> --first <0, 1400, ...> --count 1400`, `real --scripts <reply run> --times 2 --minutes 120`
  for each, and `manifest` with `--real "single=<sets>,dialogues=<sets>-3b+..."`. Estimate: about 5,100
  exchanges, 2,300 dialogues, about $11.
- J-CHAT as a source of user turns is not built (plan v2 names it).
- Real single turns are 3,865 of the 4,028 asked (96%). The leak check ran on every record written
  (`heldout.check`); no Common Voice speaker of `test.tsv` or `dev.tsv` is in a fetch, `HELD_ARCHIVES` is empty.
- Decision 0077 holds: ReazonSpeech gives single turns only; a reply whose clip fails is not made again; a dialogue
  of a recorded speaker is a row of independent exchanges; speed change reaches recorded clips only.
