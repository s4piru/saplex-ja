# M7-D3 The head LoRA: the final run

Stage `head` on the C2 thinker (`M7-C2/20261213T225858Z`, pack `M7-C2/20261214T000634Z`; decision 0153), `--final`.
The head pack is `M7-D3/20261214T062358Z/pack.pt` (step 1000), served with bias 0 and the safety net off (decision
0162). Dev sets only; no sealed set read. No human listened. Pilot: `docs/reports/M7-D3-head-lora.md`. Billed: M7-D3
$34.55 in December (the pilot $6.80 of it, and a start that stopped in its first minutes, no file written); M7-D2 $2.18.

| run | what | list price |
|---|---|---|
| `M7-D2/20261214T053302Z`, `…053305Z`, `…053308Z`; `build` | `label` of the full, real and real 2 sets by the C2 4b (H200), then `build --labels <run> --alone 1.0 --tag c1` (L4) | 1.43; 0.71 |
| `M7-D3/20261214T062358Z` | training: 1,000 of 1,000 updates in 3,810 s (load 157 s) | 6.49 |
| `M7-D3/20261214T072846Z` | `configs/eval/head_final_cv.json`: 5 runs of 51 items | 10.67 |
| `M7-D3/20261214T072852Z` | `configs/eval/head_final_voices.json`: 3 runs of 60 items | 9.97 |

## Data: D2's sets, labelled by the C2 4b (decision 0114's rule, `--alone 1.0`)

| set (`/data/head/…`) | records (delegating) | turns read / cut / early / none / self | by the 4b of M4-03 |
|---|---|---|---|
| full `20261210T071258Z-20261214T053302Z-c1` | 1,357 (1,019) | 790 / 132 / 200 / 243 / 680 | 1,153 / … / 317 |
| real `20261210T081138Z-20261214T053305Z-c1` | 116 (101) | 90 / 14 / 17 / 31 / 36 | 123 / … / 3 |
| real 2 `20261210T110137Z-20261214T053308Z-c1` | 94 (79) | 72 / 17 / 14 / 21 / 32 | 104 / … / 0 |
| recall `20261210T101510Z-answered-c1`, recall 2 `20261210T171758Z-c1` | 186, 97 (all) | 317, 164 read | the same |

- Below 1.0 nat a word piece without the script: 755 of 1,376 full-set references (M4-03: 279 of 1,390). No rebuild
  was owed: the `-c1` sets (2026-12-10, 18:36-19:48 UTC, from 6473305) hold the fixes of the reviews of #248 and #297;
  #171's history fix was not adopted (0125). All records `train`, no held-out voice. Mix: the five sets 7 times and the
  40 folders of `configs/data/user_side_mix.json:4b`: 25,503 examples, 10,374 delegate (40.7%); KL weight 1.0.

## Training (`parts.jsonl`, mean cross-entropy without weights): why step 1000

| updates | loss | delegate | read | word piece | pad | pause | se | ss | KL |
|---|---|---|---|---|---|---|---|---|---|
| 1 to 100 | 0.666 | 9.88 | 1.62 | 0.819 | 0.036 | 1.81 | 1.18 | 0.33 | 0.009 |
| 901 to 1000 | 0.463 | 0.85 | 0.34 | 0.798 | 0.035 | 1.62 | 1.00 | 0.20 | 0.009 |

`read` holds at 0.33-0.34 from update 700 on, the delegate is lowest at the end, and the KL, pad, word piece, se and
ss stay as they were. Memory: the worst micro-batch 101.1 GiB (`fits`), the peak 97.5 GiB; no update skipped.

## Measures (`{"nudge": 0, "silence_temperature": 1.0}` on both sides; the same items)

| set: items, turns | setting | right (number, time, name) | native | delegated | not copied: number, time, name | script said whole | delay all / delegated, s | step p99 (max), ms |
|---|---|---|---|---|---|---|---|---|
| Common Voice dev: 51, 78 | C2 pack alone | 10 (1/23, 2/10, 7/18) | 39 | 0 | | | 0.64 / none | 54.2 (61.0) |
| | head, bias 0 | 32 (19/23, 6/10, 7/18) | 39 | 61 | 0/19, 1/7, 2/6 | 29/61 | 0.72 / 0.80 | 53.4 (60.2) |
| | head, bias +3 | 29 (18, 6, 5) | 39 | 78 | 1/19, 1/7, 7/12 | 36/78 | 0.80 / 0.80 | 51.4 (54.4) |
| | head, bias -3 | 18 (7, 5, 6) | 39 | 22 | 1/7, 0/3, 0/2 | 9/22 | 0.64 / 0.72 | 51.3 (53.3) |
| | head, net on | 29 (16, 6, 7) | 39 | 62 | 2/18, 1/7, 3/7 | 29/62 | 0.80 / 0.88 | 51.3 (149.3); 3 over 80 |
| dev voices: 60, 140 | C2 pack alone | 35 (8/15, 9/15, 9/15) | 58 | 0 | | | 0.72 / none | 54.5 (66.5) |
| | head, bias 0 | 41 (13/15, 7/15, 10/15) | 58 | 121 | 2/14, 7/14, 5/15 | 45/121 | 0.80 / 0.80 | 55.8 (71.7) |
| | head, net on | 41 (14, 7, 9) | 58 | 125 | 1/15, 7/14, 6/15 | 44/126 | 0.80 / 0.80 | 55.8 (83.0); 1 over 80 |

Paired (`python -m saplex.eval.paired`): head bias 0 against the pack alone, right +25 / -3 (p < 0.0001) on Common
Voice, +13 / -7 (p 0.26) on dev voices; delay +0.08 s [0.00, +0.24] and [0.00, +0.16]. Against bias 0: +3 right
-4 / +1 (p 0.38), -3 right -14 / +0 (p 0.0001), the net -4 / +1 (p 0.38) and on dev voices 5 / 5 (p 1.0). The script
is fed a median 0.56 s after the user's turn ends (p90 0.64 and 0.80 s). No conversation stuck.

## Gate 4's conditions of the head on dev (D5 reads the sealed sets), and the known limits

- Accuracy on real speech against native mode: 32 of 39 (82%, the bar 80%); dev voices 41 of 58 (71%). Median delay
  0.72 s, delegated 0.80 s (bar 1.0 s). Step p99 53.4 and 55.8 ms (bar 80 ms).
- Copy errors on numbers and names: 2 of 25 (Common Voice), 7 of 29 (dev voices); on times 1 of 7 and 7 of 14.
- Known limits, no run to fix them: times on dev voices not copied in 7 of 14; a script said whole in 48% and 37% of
  delegated turns; scripts of 1 to 3 tokens rare in the data (18 in the full set, 0 in recall); native mode answers 7
  and 18 items that the head misses.
