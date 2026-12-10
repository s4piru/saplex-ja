# M7-D2 Head data

Sets: data volume, `head/<set>/shards/` and `records.json` (spec 03, "Head data"; decisions 0110, 0114, 0127). No
human listened (issue #51).

## Sets (built with C1's delay table, `--tag c1`)

D3 reads each set `<set>-c1` once, the labelled copies (the 4b mouth `M4-03/20261208T103018Z`, `--alone 1.0`) or the
all delegated ones: the plans below built again with the table of decision 0139 (`build` alone, spec 03). Turns:
read / cut / early / none / the mouth's own (`self`); a fact turn is a turn of the pool recall.

| Set: write run (speech run), labelled copy | Records | Hours | Turns, all delegated (labelled) | Real: records; delegated |
|---|---|---|---|---|
| full `20261210T071258Z` (`075637Z`), `-20261210T105607Z` | 1,357 | 10.33 | 1,386 (1,153) / 132 / 200 / 243 / 84 (317) | 311; 454 of 1,961 (453 of 1,728) |
| real `20261210T081138Z` (`081816Z`), `-20261210T091204Z` | 116 | 0.71 | 126 (123) / 14 / 17 / 31 / 0 (3) | all |
| real 2 `20261210T110137Z` (`114032Z`), `-20261210T115805Z` | 94 | 0.60 | 104 / 17 / 14 / 21 / 0 (0) | all |
| recall `20261210T101510Z-answered` (`102807Z`) | 186 | 1.11 | 317 fact turns read | none |
| recall 2 `20261210T171758Z` (`172810Z`) | 97 (1 plan `turns differ`; 0 in the other sets) | 0.58 | 164 fact turns read | none |

Real voices, labelled sets and both recall sets read once: records 521 of 1,850 (0.28); turns 798 of 2,870 (0.28):
delegated 794 of 2,069 (0.38), own 4 of 320, fact 0 of 481. Fact turns: 481 of 2,550 delegated turns (0.19 against
the target of 1/5); questions answered, by type: number 112, time 34, name 52 (85 records end after the statement:
the question's reading failed the gates). Scripts of 3 tokens or fewer, of those read: full 19 of 1,718 (16 behind a
stop), real sets 0 of 292, recall sets 0 of 481 (median 14 and 13 tokens). Records of `left_out.json` (d3b-000073
to -076): 0. The shard check: 0 errors in every set.

## The head of `write` against the served head (decision 0127)

`served` (run `20261210T063653Z`; a second pass in one process: 45 of 45 the same) on the dev fact items that
`M7-D1/20261210T052200Z` held on the served engine: the same at the measure's frame 7 of 16 without a pause, 8 of 29
with one. Behind a pause the served head wrote 4 to 10 tokens; `hear` keeps 4 to 18 (median 10), the old rule 1 to 3.

## The mouth's SE (C1's table, decision 0139)

Frames from the user's last loud frame to the mouth's SE (`timeline.se_offset`), every shard, the turns that are not
early: median (range) turns; late starts (19 to 38 frames); delegated turns at SE 8 or more and 11 or more.

| Set (labelled copy) | clear | trailing | late | delegated: SE 8+ / 11+ of (before c1: 11+) |
|---|---|---|---|---|
| full | 6 (1-37) 1,680 | 9 (3-34) 165 | 80 | 557 / 177 of 1,761 (6 of 1,774); labelled 489 / 152 of 1,528 |
| real / real 2 | 6 (2-36) 171 / 6 (1-37) 142 | | 12 / 8 | 49 / 18 of 171, 42 / 16 of 142 (0, 0) |
| recall / recall 2 | 6 (1-38) 317 / 6 (1-35) 164 | | 19 / 11 | 86 / 28 of 317, 48 / 16 of 164 (0, 0) |

- **SE 11+:** `hear` drops the delegation behind the emulated clip (by design); no script depends on it: the real
  set written again under this table (`20261210T190528Z`) has the 336 scripts of `081138Z`, all the same.
- **SE 8+:** the served head has written much of the script before SCRIPT; `head.feeds` feeds it at D1's pace from
  SCRIPT on, up to about 1.6 times slower than serving (by the table 27% of clear, 74% of trailing turns). Not
  changed: to be measured on the engine before the head's gate (issue #173).

Trailing turns: the full set's composed folders (the real folders predate `user_side.trailing`). The c1 sets have the
wait behind a `self` turn; recall reads `20261210T101510Z-answered`, the write without the plan that `answered` fails.

## Runs (task `M7-D2`, billed $49.15 on 2026-12-10, $20.57 before this rebuild, recall 2 $3.10; list prices)

| Jobs | Runs (`20261210T…`) | Cost |
|---|---|---|
| `write` (H200): 1,794, 157, 150, 294, 144 planned; `served`, scratch and the c1 check | `071258Z`, `081138Z`, `110137Z`, `101510Z`, `171758Z`; `063653Z`, `065534Z`, `070118Z`, `190528Z` | $4.36, 0.59, 0.58, 1.10, 0.89; 0.29, 0.79 |
| `users` (L4): 359 of 460 records (number 189, time 84, name 86); 184 of 250 (100, 42, 42) | `063657Z`, `110739Z` | $1.49, 0.72 the last starts |
| `speak` (L4): 2,089 of 2,211, 223 of 228, 228 of 247, 387 of 477, 197 of 245 lines pass | `075637Z`, `081816Z`, `114032Z`, `102807Z`, `172810Z` | recall 2 $0.16 |
| `label` (H200): 1,390, 128, 105 turns read; `build` (L4), the c1 sets | `105607Z`, `091204Z`, `115805Z` | $0.64, 0.29, 0.29; c1: full 0.65 + 0.61, the others 0.45 |

## What the numbers decide

- **Labels by another mouth** (C2's 4b) and **J-CHAT's real dialogues** (`write --folders`, one more set): spec 03.
- **May be deleted** (not deleted): data volume `head/20261210T000106Z`, `head/20261210T000106Z-20261210T005831Z`,
  `head/20261210T005707Z`, `head/20261210T005707Z-20261210T041117Z`, `head/20261210T025454Z`; runs volume
  `M7-D2/20261210T` + `000106Z`, `003040Z`, `005703Z`, `005707Z`, `005831Z`, `012250Z`, `021737Z`, `024722Z`,
  `025454Z`, `033058Z`, `041117Z` (the old sets), `064837Z`, `065534Z`, `070118Z`, `190528Z` (scratch); and
  `head/<set>` of every set above without `-c1`, which the c1 sets replace.
