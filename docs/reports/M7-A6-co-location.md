# M7-A6 The head on the GPU of the mouth

Engine as served (pack `M4-03/20261208T112843Z`, `profile_ja_live.yaml`), one H200 (150.1 GB), job
`scripts/colocate.py`. The head (`saplex.serve.engines.head`) answers one user turn of 5 s or 15 s after another
(at most 40 tokens, Open JTalk dev questions) while the mouth holds its conversations. No human listened.

## The mouth while the head writes (run `M7-A6/20261209T132936Z`; 3 x 60 s paced = 2,250 steps a row; ms)

`done` = from the moment a frame is due to the end of its step.

| row | step p50 | p90 | p99 | done p99 (max) | steps >= 80 | head tokens/s | first token, s (5 s / 15 s turn) | 40 tokens, s |
|---|---|---|---|---|---|---|---|---|
| mouth alone, no head built | 49.5 | 51.4 | 52.8 | 53.5 (92.8) | 1 | | | |
| head built, idle | 49.3 | 52.6 | 54.8 | 55.4 (60.6) | 0 | | | |
| one slice between two steps | 48.8 | 49.3 | 51.6 | 52.1 (53.3) | 0 | 12.3 | 0.41 / 0.49 | 3.68 / 3.61 |
| the slices that fit (`fill`): 2 tokens a frame | 48.9 | 50.4 | 52.7 | 53.3 (54.0) | 0 | 24.4 | 0.39 / 0.48 | 2.03 / 2.07 |
| the same, a token without its CUDA graph | 48.9 | 50.5 | 52.6 | 53.2 (54.6) | 0 | 3.0 | 0.40 / 0.48 | 14.0 / 13.0 |
| no slices: head on its own thread and CUDA stream, no graph (750 steps) | 55.2 | 56.8 | 75.0 | 75.4 (79.9) | 0 | 12.1 | 0.09 / 0.12 | 3.40 / 3.20 |

- In slices the mouth's p99 stays under 56 ms and no step starts 3 ms late: measured, not a bound of the rule (a
  slice over its budget delays the next step by the excess; `over` in `result.json` counts them, not read
  here). Three tokens a frame do not fit (49.5 + 3 x 11.4 ms). On a slower container (run `20261209T130501Z`:
  mouth alone 53.8 / 55.0 / 57.1, a token 12.9 ms) one token a frame fits: 12.0 tokens/s, 40 tokens after 3.7 s,
  mouth p99 56.0, no step of 80 ms.
- On its own thread the head takes the mouth's p99 to 75 ms (2 of 750 steps of 80 ms or more in run `130501Z`).
- The mouth's outputs: the first row gives what M7-A5 stored (`M7-A5/20261209T043428Z`), and every row gives what
  the first gives (fed tokens, kinds, sampled tokens, codes, words, PCM hash), in all three runs. The one step of
  80 ms or more of the first row (one in each run) comes before a head exists.
- The head writes the same ids between steps as alone, in every row; without its graph, the ids of the library's
  `generate` on the same tree (5 s turn); with it, 2 of 4 answers leave those after a few tokens (bf16 rounding).

## Memory (GB)

| | allocated | peak allocated | reserved | free on the device |
|---|---|---|---|---|
| mouth alone | 82.31 | 104.85 (the persona prefill at a conversation's start) | 111.2 | 38.09 |
| with the head, every row in slices | 82.44 | 105.02 | 111.2 | 38.08 |

The two rows are read at the end of different rows of the run, not before and after the head is built: allocated
is 0.13 GB higher with the head. Its cache alone is 0.20 GB by its shape (48 layers, keys and values, 4 heads x
2,048 slots x 128, bf16), so the head adds about 0.2 GB and its graph, 48 to 51 s to `open` (the compilation) and
no weights: the mouth's LoRA is not merged, and the head's tree has the frozen layers in the place of the wrappers.
A second copy of the text model would be 60.47 GB (the whole thinker 63.47; the wrapped projections alone 1.92):
with the 22.5 GB of the persona prefill it does not fit beside the mouth.

## The slices of an answer (ms; run `132936Z`)

| slice | what | alone, p50 | between steps, p50 (p99) | budget |
|---|---|---|---|---|
| `mel` | features of the turn, on the host: 5 s / 15 s | 1.8 / 2.9 | 2.0 (2.7) | 3.6 |
| `hear` | one 8 s window of the ear (a 15 s turn has 2) | 13.6 | 14.3 (15.8) | 21.0 |
| `read` | 12 layers over the turn's tokens (75 or 205: the same time); 4 a turn | 14.9 | 14.5 (16.6) | 21.0 |
| `step` | one token, CUDA graph, its 8 experts alone | 11.3 | 11.4 (12.7) | 15.8 |
| (not cut) | the turn through 48 layers at once / one token without the graph | 54.0 / 51.1 | | never fits |

## Layout, cost, what is left

- Stage D experiments: one H200, the head in slices on the mouth's thread (`fill`), a token by its graph
  (`docs/decisions/0100-the-head-in-slices-on-the-mouths-thread.md`).
- Demo (the owner's choice; p99 does not reach 80 ms, so nothing forces a second GPU): (a) one H200 as today,
  $6.39/h at list, cold start about 50 s longer; (b) a second H200 container for the head, +$6.39/h while a
  visit runs, not measured; (c) opening hours (`SAPLEX_HOURS`) limit when either is paid, not how much.
- Cost at list price: pilot $0.87, run `130501Z` $2.31 (budgets from the slowest slice: the head without its
  graph never wrote), run `132936Z` $2.28; $5.46 in all.
- Left: the relay does not call `fill` (stage D1; one step blocks its event loop today); a turn is heard only
  once it has ended (the features are scaled over the whole turn); the head's cache holds one turn; speeds follow
  the container (a token 11.4 to 12.9 ms, the mouth 49.5 to 53.8 ms); the `mel` budget holds up to 15 s (about
  0.11 ms more a second of turn): stage D1 caps the turn it hands to `answer` and times `mel` at that cap.
