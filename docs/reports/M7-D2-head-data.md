# M7-D2 Head data

Sets: data volume, `head/<set>/shards/` and `records.json` (spec 03, "Head data"; decisions 0110, 0114, 0127). No
human listened (issue #51).

## Sets (rebuilt for issue #172)

D3 reads each set once, the labelled copies (the 4b mouth `M4-03/20261208T103018Z`, `--alone 1.0`) or the all
delegated ones. Turns: read / cut / early / none / the mouth's own (`self`); a fact turn is a turn of the pool recall.

| Set: write run (speech run), labelled copy | Records | Hours | Turns, all delegated (labelled) | Real: records; delegated |
|---|---|---|---|---|
| full `20261210T071258Z` (`075637Z`), `-20261210T105607Z` | 1,362 | 10.24 | 1,394 (1,161) / 137 / 201 / 243 / 85 (318) | 311; 454 of 1,975 (453 of 1,742) |
| real `20261210T081138Z` (`081816Z`), `-20261210T091204Z` | 117 | 0.70 | 128 (125) / 16 / 17 / 31 / 0 (3) | all |
| real 2 `20261210T110137Z` (`114032Z`), `-20261210T115805Z` | 94 | 0.59 | 105 / 18 / 14 / 21 / 0 (0) | all |
| recall `20261210T101510Z` (`102807Z`) | 187 | 1.09 | 319 fact turns read | none |
| recall 2 `20261210T171758Z` (`172810Z`) | 97 | 0.56 | 164 fact turns read | none |

Real voices, labelled sets and both recall sets read once: records 522 of 1,857 (0.28); turns 804 of 2,893 (0.28):
delegated 800 of 2,089 (0.38), own 4 of 321, fact 0 of 483. The real sets are the user-side folders of 3b to 4b
(`--folders`, `--after` the runs before). Fact turns: 483 of 2,572 delegated turns (0.19 against the target of 1/5;
recall 0.13 alone); questions answered, by type: number 113, time 34, name 52 (85 records end after the statement:
the question's reading failed the gates). Scripts of 3 tokens or fewer, of those read: full 19 of 1,732 (16 behind a
stop), real sets 0 of 298, recall sets 0 of 483 (median 14 and 13 tokens). Records of `left_out.json` (d3b-000073
to -076): 0 in the stored sets and in the rebuild.

## The head of `write` against the served head (decision 0127)

`served` (run `20261210T063653Z`; a second pass in one process: 45 of 45 the same) on the dev fact items that
`M7-D1/20261210T052200Z` held on the served engine: the same at the measure's frame 7 of 16 without a pause, 8 of 29
with one. Behind a pause the served head wrote 4 to 10 tokens; `hear` keeps 4 to 18 (median 10), the old rule 1 to 3.

## The mouth's SE (the owner's word of 2026-12-10)

`head_data.parts` draws every offset with `timeline.se_offset` (spec 03). Frames from the user's last loud frame to
SE, one shard: median (range) turns.

| Set | read | cut | none | early | self |
|---|---|---|---|---|---|
| full, labelled | 3 (1-5) 73 | | 2 (1-4) 21 | -4 (-74..-2) 20 | 3 (1-5) 50 |
| real / real 2, labelled | 2 (1-6) 125 / 3 (1-5) 105 | 2 (1-4) 16 / 3 (1-6) 18 | 3 (2-5) 31 / 2 (1-5) 21 | -3 / -2 | 4 (2-5) 3 |
| recall / recall 2 | 3 (1-6) 219 / 2 (1-6) 164 | | | | |

No user turn is trailing: the folders read here predate `user_side.trailing`. A new timeline needs the build alone
(`build --tag`, spec 03); real folders built again with the rule need `write --folders` first. The sets of today
predate the wait behind a `self` turn (`head.compose`, spec 03): the build after C1's decision has it. The fixed
`answered` drops 1 of the 294 recall plans (a number): 1 of the 187 records, 2 of the 319 fact turns; run
`20261210T101510Z-answered` is that write without it (plan.json filtered on CPU), which the recall build names.
`build` now leaves out a plan whose user turns of the rule are not those `write` counted (`turns differ`): recall 2,
1 of 98 (a frame 7e-6 from the loudness threshold); 0 in the other sets (checked on CPU).

## Runs (task `M7-D2`, billed $46.46 on 2026-12-10, $20.57 before this rebuild, recall 2 $3.10; list prices)

| Jobs | Runs (`20261210T…`) | Cost |
|---|---|---|
| `write` (H200): 1,794, 157, 150, 294, 144 planned; `served` and scratch checks | `071258Z`, `081138Z`, `110137Z`, `101510Z`, `171758Z`; `063653Z`, `065534Z`, `070118Z` | $4.36, 0.59, 0.58, 1.10, 0.89; 0.29 |
| `users` (L4): 359 of 460 records (number 189, time 84, name 86); 184 of 250 (100, 42, 42) | `063657Z`, `110739Z` | $1.49, 0.72 the last starts |
| `speak` (L4): 2,089 of 2,211, 223 of 228, 228 of 247, 387 of 477, 197 of 245 lines pass | `075637Z`, `081816Z`, `114032Z`, `102807Z`, `172810Z` | recall 2 $0.16 |
| `label` (H200): 1,390, 128, 105 turns read; `build` (L4) | `105607Z`, `091204Z`, `115805Z` | $0.64, 0.29, 0.29; full 0.69 + 0.61, recall 2 0.06 |

## What the numbers decide

- **Labels by another mouth** (C2's 4b) and **J-CHAT's real dialogues** (`write --folders`, one more set): the jobs
  in the order of spec 03, "Head data".
- **May be deleted** (not deleted): data volume `head/20261210T000106Z`, `head/20261210T000106Z-20261210T005831Z`,
  `head/20261210T005707Z`, `head/20261210T005707Z-20261210T041117Z`, `head/20261210T025454Z`; runs volume
  `M7-D2/20261210T` + `000106Z`, `003040Z`, `005703Z`, `005707Z`, `005831Z`, `012250Z`, `021737Z`, `024722Z`,
  `025454Z`, `033058Z`, `041117Z` (the old sets), `064837Z`, `065534Z`, `070118Z` (scratch).
