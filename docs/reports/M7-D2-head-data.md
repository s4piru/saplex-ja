# M7-D2 Head data

Records that teach the mouth when to delegate and how to read the head's script (spec 03, "Head data"; decisions
0110, 0114, 0127). Sets: data volume, `head/<set>/shards/` and `records.json`. No human listened (issue #51).

## Sets (rebuilt for issue #172)

D3 reads each set once, the labelled copies (the 4b mouth `M4-03/20261208T103018Z`, `--alone 1.0`) or the all
delegated ones. Turns: read / cut / early / none / the mouth's own (`self`); a fact turn is a turn of the pool recall.

| Set: write run (speech run), labelled copy | Records | Hours | Turns, all delegated (labelled) | Real: records; delegated |
|---|---|---|---|---|
| full `20261210T071258Z` (`075637Z`), `-20261210T105607Z` | 1,362 | 10.24 | 1,394 (1,161) / 137 / 201 / 243 / 85 (318) | 311; 454 of 1,975 (453 of 1,742) |
| real `20261210T081138Z` (`081816Z`), `-20261210T091204Z` | 117 | 0.70 | 128 (125) / 16 / 17 / 31 / 0 (3) | all |
| real 2 `20261210T110137Z` (`114032Z`), `-20261210T115805Z` | 94 | 0.59 | 105 / 18 / 14 / 21 / 0 (0) | all |
| recall `20261210T101510Z` (`102807Z`) | 187 | 1.09 | 319 fact turns read | none |
| recall 2 (users run `20261210T110739Z`) | waiting for GPU (C1 first): 500 lines spoken | | | none |

Real voices, labelled sets and recall read once: records 522 of 1,760 (0.30); turns 804 of 2,729 (0.29): delegated
800 of 2,089 (0.38), own 4 of 321, fact 0 of 319. The real sets are the user-side folders of 3b to 4b (`--folders`,
`--after` the runs before). Fact turns: 319 of 2,408 delegated turns (0.13; recall 2 is to bring them to about 1/5);
questions answered, by type: number 74, time 24, name 34 (55 records end after the statement: the question's reading
failed the gates). Scripts of 3 tokens or fewer, of those read: full 19 of 1,732 (16 behind a stop, fragments, 0.9%;
3 whole), real sets 0 of 298, recall 0 of 319 (median 14 tokens); the served head gave none behind a pause (0 of
29), 3 whole of 16 without. One shard of each set: one delegate on the first word piece of each delegated turn, none
behind a carried-over cut, every filler ends on its comma with a pause behind, no reading ahead of its script, no
script over 40 tokens. Records of `left_out.json` (d3b-000073 to -076): 0 in the stored sets and in the rebuild.

## The head of `write` against the served head (decision 0127)

`write` hears at the served head's pace (`head_data.Served`). Check (`served`, run `20261210T063653Z`; twice in one
process: 45 of 45 the same): the dev fact items that `M7-D1/20261210T052200Z` held on the served engine, at the
measure's frame and at every start of writing the mouth's own delegation may set, the 1st to 3rd quiet frame (scratch
run `20261210T070118Z`, 15 of the 29 items with a pause tried at every start):

| Items | Same at the measure's frame | Same at some start | Differ at every start |
|---|---|---|---|
| 16 without a pause | 7 | 12 | 4: facts-dev-003, -009, facts-common-voice-dev-003, -009 |
| 29 with a pause | 8 | 8 of the 15 | 7 of the 15: facts-dev-008, -030, -031, -034, -037, -038, -051 |

The stored rows do not keep where the served mouth delegated by itself; that frame changes a script with no pause
too. Behind a pause the served head wrote 4 to 10 tokens; `hear` keeps 4 to 18 (median 10), the old rule 1 to 3.

## The mouth's SE (the owner's word of 2026-12-10)

A delegated turn: SE, DELEGATE as the first word piece, the filler (ends on its comma, a pause behind), the reading;
the mouth's own: SE, the source's answer; `early`: SE 2 to 4 frames before the user's last loud frame (`head.plan`).
Before, a source record kept the SE of its user-side dialogue (`timeline.compose`), the facts drew 2 + crc32 % 5.
Now `head_data.parts` draws every offset with `timeline.se_offset`, the function and keys of the composed dialogues
(`configs/data/timeline.toml` `[se_offset]`: clear [0, 2, 6], trailing [3, 6, 12], `late_share` 0 of `late` [19, 38]),
SE = last loud frame + max(1, offset). Frames from the user's last loud frame to SE, one shard: median (range) turns.

| Set | read | cut | none | early | self |
|---|---|---|---|---|---|
| before: full, labelled (facts) | 3 (1-7) 85 (4 (2-6) 134) | | 3 (1-6) 19 | -4 (-74..-2) 20 | 3 (1-6) 37 |
| full, labelled | 3 (1-5) 73 | | 2 (1-4) 21 | -4 (-74..-2) 20 | 3 (1-5) 50 |
| real / real 2, labelled | 2 (1-6) 125 / 3 (1-5) 105 | 2 (1-4) 16 / 3 (1-6) 18 | 3 (2-5) 31 / 2 (1-5) 21 | -3 / -2 | 4 (2-5) 3 |
| recall | 3 (1-6) 219 | | | | |

No user turn is trailing. A real turn takes its kind from its source record (`user_turn.kind`): the user-side
builder sets it with `user_side.trailing` (a continuing particle; on main since this build), so the head data has
no rule of its own; the folders read here predate the rule. When C1 decides the delay, the build alone runs again,
under a new name (`build.json` refuses another table): `SAPLEX_TASK=M7-D2 modal run --detach
scripts/head_data.py::build --run <write run> --audio <speech run> [--labels <label run> --alone 1.0] --tag c1`
for each set above. Real folders built again with the rule have new names: `write --folders` of those first.

## Runs (task `M7-D2`, billed $43.36 on 2026-12-10, $20.57 before this rebuild; list prices)

| Jobs | Runs (`20261210T…`) | Cost |
|---|---|---|
| `write` (H200): 1,794, 157, 150, 294 planned; `served` and scratch checks | `071258Z`, `081138Z`, `110137Z`, `101510Z`; `063653Z`, `065534Z`, `070118Z` | $4.36, 0.59, 0.58, 1.10; 0.29 |
| `users` (L4): 359 of 460 records (number 189, time 84, name 86); a 2nd run | `063657Z`, `110739Z` | $1.49 the last start |
| `speak` (L4): 2,089 of 2,211, 223 of 228, 228 of 247, 387 of 477 lines pass | `075637Z`, `081816Z`, `114032Z`, `102807Z` | |
| `label` (H200): 1,390, 128, 105 turns read; `build` (L4) | `105607Z`, `091204Z`, `115805Z` | $0.64, 0.29, 0.29; full 0.69 + 0.61 |

## What the numbers decide

- **Labels by another mouth** (C2's 4b): `label --data <all-delegated set> --pack <task>/<run>`, then `build --run
  <write run> --audio <speech run> --labels <label run> --alone 1.0`, for the full, real and real 2 sets.
- **J-CHAT's real dialogues** come in by naming their folder, no code change: `write --folders <folder>` (a path is of
  the pool real; `left_out.json` holds), then `speak`, `build`, `label`, `build --labels`: one more set.
- **May be deleted** (not deleted): data volume `head/20261210T000106Z`, `head/20261210T000106Z-20261210T005831Z`,
  `head/20261210T005707Z`, `head/20261210T005707Z-20261210T041117Z`, `head/20261210T025454Z`; runs volume
  `M7-D2/20261210T` + `000106Z`, `003040Z`, `005703Z`, `005707Z`, `005831Z`, `012250Z`, `021737Z`, `024722Z`,
  `025454Z`, `033058Z`, `041117Z` (the old sets), `064837Z`, `065534Z`, `070118Z` (scratch).
