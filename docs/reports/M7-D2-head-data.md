# M7-D2 Head data

Records that teach the mouth when to delegate and how to read the head's script (`docs/spec/03-data-pipeline.md`,
"Head records" and "Head data"; decisions 0110 and 0114). Sets are on the data volume, `head/<set>/shards/`
(`/data/head/<set>` in a job). No human listened: the clips pass the gates of every reply (issue #51).

## Sets

| Set | Records | Hours | self | read | early | cut | none | Scripts whole / cut |
|---|---|---|---|---|---|---|---|---|
| pilot, all delegated `20261210T000106Z` | 218 | 1.98 | 17 | 239 | 44 | 16 | 42 | 293 / 17 |
| pilot, labelled `20261210T000106Z-20261210T005831Z` | 214 | 1.85 | 55 | 183 | 41 | 14 | 41 | 234 / 13 |
| full, all delegated | running | | | | | | | |
| full, labelled | to do | | | | | | | |

The columns `self` to `none` count the agent's turns by `head` of their event. Shares of the labelled pilot: self
16%, read 55%, early 12%, cut 4%, none 12%. The pilot planned 14% of the delegated turns as `cut` and kept 4%
(a single turn and the last turn of a record cannot be cut); the full build plans 28%.

## Runs (task `M7-D2` on the volume of the runs; list price of the container)

| Run | Job | GPU | Result | Seconds | USD |
|---|---|---|---|---|---|
| `20261210T000106Z` | write, pilot (two starts: the first ended on a record without quiet frames) | H200 | 270 records planned of 45 folders (plain 108, processed 132, real 30), 817 scripts of 821 turns of the rule, 409 readings asked, 359 kept (44 not one or two sentences, 6 without a number or a name of the script) | 879 (the first start: about 660) | 1.50 (about 1.1) |
| `20261210T003040Z` | speak, pilot | L4 | 345 of 363 lines pass their gates | 986 | 0.29 |
| `20261210T000106Z` | build, pilot (twice) | L4 | the two pilot sets; 50 and 54 records have no usable reading for their first delegated turn, 2 are refused | 405 + 272 | 0.20 |
| `20261210T005831Z` | label, pilot, mouth `M4-03/20261208T103018Z` | H200 | 238 turns `read` | 187 | 0.32 |
| `20261210T012250Z` | label, pilot, D3's provisional LoRA (the check below) | H200 | 238 turns `read` | 196 | 0.33 |
| `20261210T005707Z` | write, full (seed 1) | H200 | 1,800 records planned of 45 folders (plain 720, processed 880, real 200), 5,291 scripts of 5,342 turns of the rule, 2,674 readings asked, 2,397 kept (234 not one or two sentences, 41 without a number or a name of the script, 2 for a character or the length) | 4,782 | 8.15 |

Billed to the task so far: $4.27 (`modal billing report`, 2026-12-10).

## What the numbers decide

- **Scripts.** A script has 16 / 21 / 29 tokens (quartiles); 48 of 817 reach the 40 of the cap. A user clip is 1.7
  turns of the rule on average: a pause of 0.64 s or more inside it ends a turn, and the head answers each part.
- **Issue #171** (scripts with and without prefill differ on 3 of 12 turns of D1). Not a defect of prefill: over
  38 turns of 8 dialogues (20 longer than 8 s, each with a pause), the scripts with and without prefill are the
  same on 38 of 38, with all the time between two frames and with 2 slices a frame. Between the two speeds 6 of 38
  are the same: the user goes on behind a pause that ended a turn, the head's script for that part is stopped
  where it is and stays as the turn before. Prefill changes when the head starts (first token 0.71 s against
  1.11 s in D1), so what is stopped differs. D1's own rows were not run again (that needs the mouth, $3.45).
  The data comes through the runtime's path as it is; from the full build on, a script that the user goes on
  behind inside a clip stays as far as the served head writes it (5 frames to the first token, 1.6 a token).
- **Labels** (decision 0114). With the script as positions the 4b mouth's loss on the reading is higher on 232 of
  238 turns (median 3.74 against 1.71 nats a word piece): it has never read a position. The plan's margin can
  only be measured on a mouth with a head LoRA. So a turn is the mouth's own where its loss without the
  script is below 1.0 nat (41 of 238) and the script has no number or name (38 turns of the labelled pilot). Deciles of the loss
  without the script: 0.77, 1.08, 1.25, 1.49, 1.71, 1.97, 2.19, 2.73, 3.59; median by pool: plain 1.41, processed
  1.73, real 3.80.
- **The plan's rule on a mouth that reads** (one check, `M7-D2/20261210T012250Z`): the pilot set labelled with D3's
  provisional LoRA `M7-D3/20261210T010654Z`, which was trained on these same records, so the script's help is
  overstated. The script lowers its loss on 235 of 238 turns (median 0.32 with, 1.61 without; deciles of the
  help 0.44, 0.67, 0.81, 0.95, 1.13, 1.33, 1.52, 1.92, 2.32). Turns that each rule makes the mouth's own:

  | Margin of the plan's rule (nats) | Plan's rule | Decision 0114 (below 1.0 alone) | Both |
  |---|---|---|---|
  | 0.3 | 15 | 41 | 12 |
  | 0.5 | 29 | 41 | 25 |
  | 1.0 | 101 | 41 | 39 |

  The turns the plan's rule frees first are those of decision 0114. This LoRA labels nothing that is kept.
- **Rerun the labels** on another mouth (a pack with `ear.*` keys hears through the streaming ear):
  `SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::label --data <set> --pack <task>/<run>`, then
  `...::build --run <write> --audio <speak> --labels <label run> --alone 1.0` (decision 0114; `--margin <nats>`
  without `--alone` is the plan's rule).
- **Readings.** 26 of the 359 pilot readings are in kana alone; from the labelled pilot set on they are refused
  when the script has kanji. A word of a script in Latin letters is not checked in its reading.
- **D3's two rules hold by construction:** the mouth delegates only at the frame two behind its SE, the first
  word piece of its turn, and once in an agent's turn; a user's turn has one agent's turn.
- **Not built:** a delegate in a pause that ends a turn of the rule before the user goes on (the script would be
  fed and cut inside the user's turn); a head that fails in the middle of a script.
