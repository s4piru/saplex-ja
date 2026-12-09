# M7-A5 The step of the mouth: profile and speed-up

Engine as served (pack `M4-03/20261208T112843Z`, `profile_ja_live.yaml`), one H200, 6 conversations of 60 s
(Open JTalk questions, fixed seeds). Job `scripts/profile_step.py`; no human listened (nothing here is by ear).

## Profile of the engine as it was (run `M7-A5/20261209T034525Z`, 6 x 20 s, ms per step, mean)

| part | ms | note |
|---|---|---|
| Mimi decode | 12.5 (GPU) | 26.0 with host marks: eager, many small kernels |
| Mimi encode | 13.8 | the same |
| thinker backbone (CUDA graph) | 30.7 (GPU) | the largest real GPU part |
| talker | 15.1 (GPU) | the graph; the host sees 1.5 ms of it |
| thinker state machine | 23.7 on the host | about 15 waits for the GPU per step (`count` mode), repetition rule loops in Python |

Host syncs per step: 13 lines of the authors' code (`codec.py`, `engine.py`, `session.py`, `state_machine.py`,
`trainer_line_loader.py`). The GPU is idle 33 to 40% of an unpaced step. Paced is slower than unpaced because after a
`sleep` the GPU clocks and caches are cold (paced p50 +0 to +4 ms with `sleep`, +5 ms with a host spin).

## Result (run `M7-A5/20261209T043428Z`, 4500 steps unpaced, 2250 paced; ms)

| variant | mode | p50 | p90 | p99 | outputs = first |
|---|---|---|---|---|---|
| theirs (as served) | unpaced | 74.3 | 77.6 | 86.1 | (first) |
| theirs | paced (sleep) | 76.8 | 79.1 | 85.7 | yes |
| + Mimi CUDA graphs | unpaced | 55.7 | 57.0 | 59.2 | yes |
| + Mimi CUDA graphs | paced | 56.5 | 57.7 | 61.0 | yes |
| + gc off in the loop | unpaced | 55.7 | 56.9 | 59.9 | yes |
| + gc off in the loop | paced | 56.2 | 57.3 | 60.1 | yes |
| + own tick, step, machine | unpaced | 54.6 | 55.9 | 58.1 | yes |
| + own tick, step, machine | paced | 55.1 | 56.6 | 59.0 | yes |

"Match" = fed tokens, kinds, sampled tokens, user codes, agent codes, words and PCM hash identical on all
conversations. An earlier 6 x 20 s run gave the same picture (ours p99 55.6 unpaced, 57.2 paced). Cost of the
step: Mimi graphs give -19 ms (almost all of it); gc off is within noise (kept, it removes tail spikes only
by design); the own step gives -1 ms p50, fewer host syncs (15 down to 4 per step) and tighter p99.

## Not done

The 64 ms target is met (p99 59.0 ms paced, max 64.5), so the top-8 MoE kernel and CUDA streams were not tried.
Remaining: host marks show the state machine still waits for the GPU (it needs the sampled token), about 1 ms.

## Per-session LoRA swap (`start(seed, deltas)`, decision 0080)

First swap 0.37 s (reads the file), later swaps 0.02 s; a `start` is 1.4 to 1.8 s with or without a swap.
A swap and a swap back give the same tokens (`same`), and the conversation without the LoRA differs (`other`).

## Cost (list price)

| run | what | $ |
|---|---|---|
| `20261209T034525Z` | profile, 4 variants, swap | 1.07 |
| `20261209T043428Z` | 4 variants x 6 x 60 s | about 3.9 (estimate from 34 min; not read from the bill) |
