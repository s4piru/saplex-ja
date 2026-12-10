# M7-D2 Head data

Records that teach the mouth when to delegate and how to read the head's script (`docs/spec/03-data-pipeline.md`,
"Head records" and "Head data"; decisions 0110 and 0114). Sets are on the data volume, `head/<set>/shards/`
(`/data/head/<set>` in a job). No human listened: the clips pass the gates of every reply (issue #51).

## Sets

| Set | Records | Hours | self | read | early | cut | none | Scripts whole / cut | Scripts with a number / time / name / none of them | Of 3 tokens at most |
|---|---|---|---|---|---|---|---|---|---|---|
| pilot, all delegated `20261210T000106Z` | 218 | 1.98 | 17 | 239 | 44 | 16 | 42 | 293 / 17 | | 0 |
| pilot, labelled `20261210T000106Z-20261210T005831Z` | 214 | 1.85 | 55 | 183 | 41 | 14 | 41 | 234 / 13 | | 0 |
| full, all delegated `20261210T005707Z` | 1,350 | 11.16 | 112 | 1,375 | 197 | 137 | 265 | 1,658 / 82 | 136 / 37 / 158 / 1,415 | 46 |
| full, labelled `20261210T005707Z-20261210T041117Z` | 1,350 | 11.08 | 351 | 1,136 | 197 | 137 | 265 | 1,419 / 82 | 136 / 37 / 158 / 1,176 | 42 |
| facts `20261210T025454Z` | 806 | 4.34 | 0 | 806 | 0 | 0 | 0 | 806 / 0 | 502 / 294 / 183 / 0 | 9 |

The columns `self` to `none` count the agent's turns by `head` of their event; a script counts once for each
thing it has. The pilot sets have the old filler (no comma): D3's final run reads the full set, labelled again
with C2's 4b, and the facts. Labelled full set: self 17%, read 54%, early 9%, cut 7%, none 13%, so **83.2% of the agent's turns are
delegated** (1,735 of 2,086); 87.9% with the fact set read once beside it. The fact turns are then 32% of the
delegated turns: for under a quarter, D3 names the full set twice (19%) or reads three of the six fact shards (20%).

## Runs (task `M7-D2` on the volume of the runs; list price of the container)

| Run | Job | GPU | Result | Seconds | USD |
|---|---|---|---|---|---|
| `20261210T000106Z` | write, pilot (two starts) | H200 | 270 records planned, 817 scripts, 359 of 409 readings kept | 879 + 660 | 2.6 |
| `20261210T003040Z` | speak, then build (twice), pilot | L4 | 345 of 363 lines pass their gates | 986 + 677 | 0.49 |
| `20261210T005831Z`, `20261210T012250Z` | label, pilot: the 4b mouth `M4-03/20261208T103018Z`, D3's provisional LoRA | H200 | 238 turns `read` each | 187 + 196 | 0.65 |
| `20261210T005707Z` | write, full (seed 1) | H200 | 1,800 records planned of 45 folders (plain 720, processed 880, real 200), 5,291 scripts, 2,397 of 2,674 readings kept | 4,782 | 8.15 |
| `20261210T021737Z` | speak, full | L4 | 2,244 of 2,401 lines pass | 4,504 | 1.32 |
| `20261210T005707Z` | build, full: all delegated, then labelled | L4 | 1,350 records each (391 have no usable reading for their first delegated turn, 59 are refused); 239 turns made the mouth's own | 2,192 + 2,094 | 1.25 |
| `20261210T041117Z` | label, full, the 4b mouth | H200 | 1,370 turns `read`, 296 below 1.0 nat alone | 395 | 0.67 |
| `20261210T024722Z`, `20261210T025454Z` | write, facts (20, then 1,100 planned of `M7-B4/20261209T083652Z/train-000` and `-001`) | H200 | 902 of 1,100 readings kept | 281 + 2,120 | 4.09 |
| `20261210T033058Z` | speak, then build, facts | L4 | 810 of 906 lines pass; 806 records | 1,760 + 1,087 | 0.84 |

Billed to the task: $20.57 of $30 (`modal billing report`, 2026-12-10).

## What the numbers decide

- **Labels** (decision 0114). With the script as positions the 4b mouth's loss on the reading is higher on 232 of
  238 pilot turns (1,297 of 1,370 in the full set): it has never read a position, so the plan's rule cannot be
  asked of it. Deciles of its loss without the script, full set: 0.68, 0.97, 1.15, 1.35, 1.55, 1.79, 2.08, 2.47, 3.12.
- **The plan's rule on a mouth that reads** (one check): the pilot set labelled with D3's provisional LoRA
  `M7-D3/20261210T010654Z`, trained on these same records, so the help is overstated. The script lowers its loss
  on 235 of 238 turns (median 0.32 with, 1.61 without). Turns that each rule makes the mouth's own:

  | Margin of the plan's rule (nats) | Plan's rule | Decision 0114 | Both |
  |---|---|---|---|
  | 0.3 / 0.5 / 1.0 | 15 / 29 / 101 | 41 | 12 / 25 / 39 |

  Decision 0114 is counted here on the 4b mouth's losses (run `20261210T005831Z`: 41 turns under 1.0 nat, of which
  the build made 38 the mouth's own); on the LoRA's own losses it is 46, and Both 12 / 26 / 46.
- **Rerun the labels** on another mouth (C2's 4b; a pack with `ear.*` keys hears through the streaming ear):
  `SAPLEX_TASK=M7-D2 modal run --detach scripts/head_data.py::label --data 20261210T005707Z --pack <task>/<run>`,
  then `...::build --run 20261210T005707Z --audio 20261210T021737Z --labels <label run> --alone 1.0`.
- **Issue #171** is no defect of prefill: over 38 turns the scripts with and without it are the same on 38 of 38,
  at either speed of the head; between the speeds 6 of 38 are, because a stopped script stays as the turn before.
- **A stopped script makes the next ones fragments (the head, not the data).** From the full build on, a script
  that the user goes on behind keeps what the served head has written by then (1 to 3 tokens behind a pause of
  0.7 to 1 s). In the pilot, where it stayed whole, 0 of 409 scripts that are read have 3 tokens or fewer; in the
  full write 118 of 2,674 (100 of the 1,258 whose turn has such a pause): one kana, a bare numeral, as D3 saw.
- **D3's findings** (decision 0115). (1) Short scripts are in the full sets, as the head writes them; M7-B4's
  train questions ask to repeat facts and give few more (19 of 1,100), so the pool `fact` takes every plain
  utterance whose script has a number or a name. (2) The filler was joined to the reading by a pause alone; a
  reply closes such a phrase with `、` (136 readings start with はい、). Every filler now ends with the comma,
  and behind another filler, in a quarter of those turns (19% of all), そうですね follows (3 or 6 word pieces).
  (3) See the table. A delegated turn has at most one delegate, with its first word piece (D3's two rules).
- **The three stored sets are to be built again** (review of PR #248; not counted in the shards). (a) A turn
  behind a cut script has a delegate, though the delegation went over to it and the runtime allows none there
  (`Mask.asks`): 82 turns in each full set, in 78 to 82 records; none in the fact set. (b) A second filler stands
  right behind the comma of the first, with no pause, 9 to 19 frames before its sound: 19% of the delegated
  turns, about 370 and 325 turns of the full sets (spread over their 1,350 records) and about 151 records of the
  fact set. The code now leaves that delegate out and puts the second filler behind a pause, three frames before
  its sound. Build step only (plan, clips and labels stay; the labels choose the same 296 turns): remove
  `head/<set>/shards` first, since a build refuses parts that have no `build.json`.
- **For a later build:** turns in which the user asks for one fact stated earlier (new user speech); fillers of
  other lengths; a delegate in a pause that ends a turn; a reading of more than two sentences (120 fact scripts).
