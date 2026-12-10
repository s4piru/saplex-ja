# M7-D3 The head LoRA: the pilot

A provisional head LoRA, never released: 200 updates of the stage `head` on the 4b of `M4-03/20261208T112843Z`,
then `configs/eval/head_pilot.json` on the engine as served with its head, at real-time pace, sets of dev, one
H200. Data: D2's pilot set `/data/head/20261210T000106Z` named three times, with `M2-04/20261206T073125Z`,
`M4-01/20261207T033302Z`, `M4-02/20261207T073633Z`: 654 of 1,567 examples have a head. No human listened.

| run | what | billed ($6.80 of the pilot's $12) |
|---|---|---|
| `M7-D3/20261210T010654Z` | training, 200 of 200 updates in 558 s (load 117 s) | $1.33 |
| `M7-D3/20261210T012107Z` | measures, 7 runs, 124 conversations in 3,071 s of 3,600 | $5.47 |

## 1 The pipeline holds end to end

Mean cross-entropy of a target by kind, without weights, and the mean KL (`parts.jsonl`, a line an update):

| updates | loss | delegate | read (behind a delegation) | word piece | pad | pause | se | ss | KL |
|---|---|---|---|---|---|---|---|---|---|
| 1 to 25 | 0.894 | 17.49 | 3.46 | 1.52 | 0.036 | 2.10 | 1.08 | 0.31 | 0.013 |
| 76 to 100 | 0.660 | 1.49 | 1.09 | 1.41 | 0.034 | 1.92 | 1.05 | 0.28 | 0.024 |
| 176 to 200 | 0.613 | 0.98 | 0.93 | 1.38 | 0.035 | 1.84 | 1.02 | 0.25 | 0.024 |
| targets | | 1,578 | 41,282 | 114,238 | 1,020,837 | 55,680 | 9,229 | 9,229 | 1,075,264 |

- Memory: `fits` on the worst micro-batch 95.1 GiB, the peak 92.9 GiB, the limit about 112 GiB (0.8 of the GPU):
  `frames` stays 2,560. No update was split or left out. 2.71 to 2.74 s an update.
- The engine with the head pack ran all 7 runs; steps that ended behind the next frame: 2 of 23,819 with the head
  (87.8 and 80.1 ms), 1 of 8,619 without. No conversation was stuck (`paper_step.Stuck`, the RuntimeError a
  verifier saw): 0 of 124; one that is, is now left out of its run and that run's native column, with its state
  under `failed` (the other settings keep it: `paired` compares settings on the items that both have).

## 2 The measures (checked turns right; `python -m saplex.eval.paired` on the result pairs the runs)

| set: items, turns | setting | right | native, same items | only native / only ours, p | delegated turns | checks delegated / script has the fact / copied | not copied: number, time, name | delay all / delegated, s | done p50 / p90 / p99 (max), ms |
|---|---|---|---|---|---|---|---|---|---|
| Common Voice dev: 20, 31 | head off | 0 of 20 | 13 of 20 | 13 / 0, 0.0002 | 0 of 31 | | | 0.96 / none | 51.8 / 54.4 / 58.8 (71.1) |
| | head, bias 0 | 4 of 20 | 13 of 20 | 9 / 0, 0.004 | 22 of 31 | 14 / 8 / 4 | 2 of 4, 0 of 2, 2 of 2 | 0.96 / 1.04 | 51.7 / 53.5 / 56.6 (73.5) |
| | head, bias +3 | 6 of 20 | 13 of 20 | 7 / 0, 0.016 | 30 of 31 | 20 / 12 / 6 | 2 of 5, 0 of 2, 4 of 5 | 1.04 / 1.04 | 52.1 / 54.1 / 56.3 (69.9) |
| | head, bias -3 | 1 of 20 | 13 of 20 | 12 / 0, 0.0005 | 1 of 31 | 1 / 1 / 1 | 0 of 1, none, none | 0.96 / 0.56 | 51.5 / 53.0 / 54.6 (76.0) |
| | head, net on | 5 of 20 | 13 of 20 | 9 / 1, 0.021 | 22 of 31 | 14 / 9 / 4 | 2 of 4, 0 of 2, 3 of 3 | 1.04 / 1.12 | 52.2 / 54.3 / 57.0 (87.8) |
| dev voices: 12, 27 | head off | 2 of 12 | 12 of 12 | 10 / 0, 0.002 | 0 of 27 | | | 0.96 / none | 51.7 / 53.9 / 63.0 (82.5) |
| | head, bias 0 | 5 of 12 | 12 of 12 | 7 / 0, 0.016 | 12 of 27 | 4 / 4 / 4 | 0 of 1, none, none (the other 3 are topic, not counted here; all 3 copied) | 0.96 / 1.12 | 52.1 / 54.0 / 56.0 (80.1) |

- **Head on against off, the same items:** Common Voice, 20 pairs: +4 / -0 at bias 0 (p 0.125), +6 / -0 at +3
  (p 0.031), +5 / -0 with the net; dev voices, 12 pairs: +4 / -1 (p 0.375). Delay at bias 0: 0.96 s both
  (Common Voice 27 pairs, dev voices 25); 0.96 against 1.04 at +3 (28 pairs) and with the net (27).
- **The counts match:** every item of every run has a reply of native mode (20 of 20, 12 of 12). The review was
  right that one without would drop out silently: a plan now stops before the engine opens (spec 06).
- **Where bias +3 loses:** 8 of 20 scripts lack the fact (native mode misses 7 of the 20, 6 of them among these 8; in
  4 the head says that no such fact was said, M7-D1's side), and 6 of the 12 with it are not copied. The whole script
  is in the reply for 8 of 24 scripts (bias 0), 12 of 30 (+3), 9 of 23 (net), 2 of 13 (dev voices); median character
  error 0.17 to 0.23.

## 3 The bias and the net

- Bias -3 / 0 / +3: the mouth delegates in 1 / 22 / 30 of 31 turns, 1 / 4 / 6 of 20 right; median delay 0.96 /
  0.96 / 1.04 s (bias 0 to +3: +0.08 s [-0.08, +0.16], 30 pairs; no change shown at this size).
- The net: no change shown at this size (22 of 31 delegated in each, one turn each way; right 5 against 4,
  p 1.0; delay +0.08 s [-0.08, +0.24]): the mouth takes the floor before the script has the fact (decision
  0116). Cut: the net with a bias or on dev voices, `facts-ojt-dev`, the rest of the items.

## 4 What the final run needs

| point | what the pilot says |
|---|---|
| updates | The delegation is learned by update 100. The reading is not: 0.93 nats a piece at the end, where a copy is near 0, and the rate had fallen to zero (cosine over 200). Run the stage's 1,000, and judge the checkpoints by `read` and by scripts read whole. |
| share, KL weight | 42% of the examples sufficed for the delegation and left the mouth as it was (pad, se, ss as before; 30 of 31 turns answered against 28; KL 0.013 to 0.024 nats at weight 1.0). Keep about 40% and 1.0; no other value was tried. |
| fillers, names | Learned, and wrongly joined: a filler opens 21 of 24 readings, but it runs into the script ("えません", "なるえそうですね"). D2's turns have 2 filler pieces in 97 of 105 turns of a shard: vary the count, and end the filler before the reading. Names are copied worst ("岩没さん", "徳家" for 岩沢, 徳川家康). |
| short scripts | The head answers a question about a number with the numeral alone ("七", "百", "五十": 3 of 24, 4 of 30 scripts), and the mouth talks around it. D2's shortest script of a shard has 4 tokens (median 23): add scripts of 1 to 3 tokens. |
| how often, cut turns | The mouth delegates in 71% of the turns on real speech and 44% on the synthetic voices, the data delegating every content turn: the labels of the full build decide, the bias moves it from 3% to 97%. A script the user spoke over was fed again whole in 2 of 24 turns: too few to judge. Early, none and self are not told apart by these measures. |
