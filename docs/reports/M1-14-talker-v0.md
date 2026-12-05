# M1-14 Talker v0

Candidate D after 500 + 6,000 steps is talker v0: kana CER 11.2% on the held-out pilot dialogues (gate: 15%),
`docs/decisions/0002-talker-candidate.md`. Its files are on the volume of the runs, `M1-14/20261205T163435Z/`
(`warmup/` and `main/checkpoint.pt`, `evaluation.json`, `samples/`, `listen/`). No human listened (issue #51).

## Data

`scripts/train_talker.py::prepare` -> `M1-14/20261205T155308Z/{train,dev}` (records without audio, `prefixes.json`
for the voice `a000`). Splits by the user's voice (decision 0039); the sealed records are in neither folder.

| Set | Train: records, hours | Dev: records, hours | Evaluated: records, turns |
|---|---|---|---|
| Pilot dialogues (M1-11) | 545, 14.0 | 28, 0.87 | 24, 121 |
| Single turns (M1-10) | 4,139, 20.3 | 163, 0.80 | 24, 28 |
| Coverage sentences (M1-10) | 1,482, 18.8 | 90, 1.11 | 24, 152 |
| All | 6,166, 53.1 | 281, 2.78 | 72, 301 |

## Runs

One H200 each, batch 4, seed 0, the rates of spec 05. `evaluate`: the free run in bf16 on the first 1,200 frames
of a record, D with its LoRA merged. Kana CER and the frames from the first word piece of a turn to its first
sound are those of `saplex.train.talker_eval`; no turn of any run was silent.

| Candidate, steps | Loss at the end | s a step: warm-up, main | Job: s, USD | Kana CER, %: dialogues, single, coverage, all | First sound, frames (median) |
|---|---|---|---|---|---|
| D, 500 + 1,000 | 2.21 | 0.61, 0.64 | 1,053, 1.72 | 24.3, 15.8, 42.3, 31.4 | 3 |
| A, 500 + 1,000 | 2.00 | 0.47, 0.20 | 926, 1.51 | 72.2, 55.0, 76.8, 72.7 | 3 |
| B, 500 + 1,000 | 2.09 | 0.47, 0.20 | 924, 1.51 | 94.8, 93.4, 94.5, 94.5 | 3 |
| C, 500 + 1,000 | 2.11 | 0.50, 0.29 | 1,162, 1.90 | 97.0, 92.9, 94.7, 95.7 | 3 |
| **D, 500 + 6,000** | 2.08 | 0.60, 0.58 | 4,300, 7.02 | **11.2**, 5.7, 25.4, 16.9 | 3 |
| A, 500 + 6,000 | 1.16 | 0.47, 0.19 | 3,508, 5.73 | 25.5, 12.1, 39.3, 30.3 | 3 |
| The records' own codes, decoded | - | - | - | 0.7, 1.9, 3.9, 2.2 | 3 |

- The curve of D still falls: 24.3% to 11.2% on the dialogues from 1,000 to 6,000 steps, with a rate that ends at 0.
- A learns the training set (loss 1.16) faster than it learns to read: more data, not more steps, is what it
  lacks. B and C were not trained longer: after the same steps they are behind A.
- What D gets wrong are readings of kanji words (忙しさ, 直射日光, 物件), not the timing: 189 of 301 turns start 3
  frames after their first token and 99 start 4 frames after it, as the lead says (spec 02).
- Turns with a number and a counter (12 of 301): D 12.5%, the other turns 17.1%; the records' own audio 1.1%.
- A job of A to C spends more seconds on its checkpoints (25 GB every 250 steps) than on its steps.

## Against the budgets next to the thinker (spec 05)

`talker_bench.frame_times`, 500 frames, the candidate alone on the H200 after training.

| Candidate | Step, ms: p50, p99 | Reserved by the talker, GB | Frame: at most 2.3 to 8.0 ms for the p95 of M6, 14.3 to 20.0 ms for 80 ms | Memory: D's 17.7 GB leave a persona of 575 tokens |
|---|---|---|---|---|
| D, LoRA merged | 14.5, 14.6 | 17.9 | misses the first; misses the second in the slowest session (R15 stays) | fits, as in M0-13 |
| A | 7.2, 7.3 | 7.1 | meets the first in the fastest sessions, the second always | fits, 10.8 GB below D |
| B | 7.3, 7.5 | as A (8 layers) | as A | as A |
| C | 9.7, 9.8 | not measured alone | misses the first, meets the second | between A and D |

B and C were read with their checkpoint still on the GPU; `evaluate` reads it on the CPU since then (D and A).

## Found in the kit, and not done

- The trainer of M1-13 updated the weights in bf16, the type of the checkpoint, in which an update of 1e-4 of a
  weight is lost: `train` holds the weights in float32 and runs the forward pass in bf16 (80 GB peak for D).
- The plan's main phase of 1,000 steps is 0.65 of one pass over the 53 hours; the default of `train` is 6,000.
- Kana-direct error rate: no recognizer that writes kana is confirmed (decision 0035, issue #74).
- Listening on dates, counters and names: no human listened; the row of numbers above stands in, and the samples
  of the six runs are in `M1-14/<run id>/listen/` and `samples/` (issue #51).
- `configs/talker/*.yaml`: the arguments of `train` are the configuration of a run; no code would read a file.

Billed under the tag `M1-14`: $27.74 of the planned $60 (the six training jobs 19.39 at list price).
