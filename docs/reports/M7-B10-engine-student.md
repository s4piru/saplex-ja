# M7-B10 The engine runs the student

Engine as served (`profile_ja_live.yaml`) with the thinker of pack `M7-B10/20261209T192344Z`: the step-0 student
`M7-B6/20261209T163937Z`, folded by `run_paper.py::pack`. Its thinker LoRA is zero, so times and vectors are
measured, not what it says. One H200 a job, bf16, CUDA graphs. No human listened (nothing here is by ear).

## The step (ms; 3 conversations of 60 s, 2,250 steps a row; bar: p99 under 80, target 64)

| engine | job and run, pace | p50 | p90 | p99 | max | steps >= 80 ms |
|---|---|---|---|---|---|---|
| student | `profile_step` `192458Z`, unpaced | 49.4 | 50.1 | 51.2 | 55.8 | 0 |
| student | the same, paced | 49.4 | 50.0 | 51.5 | 52.2 | 0 |
| student, mouth alone | `colocate` `193626Z`, paced | 51.0 | 54.7 | 58.4 | 92.1 | 1 |
| student, head built, never asked | the same | 50.7 | 52.7 | 56.3 | 65.0 | 0 |
| student, head in slices (`fit`) | the same | 50.4 | 52.3 | 53.4 | 54.4 | 0 |
| Mimi, mouth alone, this code | `delegate` `195120Z`, paced | 50.0 | 53.4 | 59.4 | 63.2 | 0 |
| Mimi, M7-A5 (own step) | unpaced / paced | 54.6 / 55.1 | 55.9 / 56.6 | 58.1 / 59.0 | | |
| Mimi, M7-A6 alone / with slices | paced | 49.5 / 48.9 | 51.4 / 50.4 | 52.8 / 52.7 | | 1 / 0 |

The ear is 3.2 ms of the step (alone 3.05), the thinker 29.1, the talker 14.6, the decoder 2.2. The rows differ
by their container more than by the ear (M7-D1 saw the same). In slices the head wrote 22.9 tokens/s, the ids it
writes alone; it hears through the thinker's offline encoder, not the student (not shared now). The Mimi pack on
this code leaves what M7-A5 stored, to the bit (the `delegate` run; its other rows are in `M7-D1-head.md`).

## What serving hears against what training hears

| check | result |
|---|---|
| CPU, float32, tiny encoder (`tests/serve`): the engine's vectors against `thinker_loss.user` on the whole wave | within 1e-6 absolute (rounding 3e-7 at a mean value of 0.18; a stream one sample late: 2e-5) |
| GPU, a conversation of 180 s (2,250 frames, the cap) on clips of `e11-common-voice-dev`, no room tone | mean difference 0.99% of the mean value, worst frame 5.1%, least cosine 0.9976 |
| the same wave: training's bf16 against training in float32 | 1.03%, 2.7%, 0.9996 |
| tolerance (`within`): the mean and the worst frame at most 2 x training's own | **pass**, the worst frame narrowly (0.99% <= 2.06%; 5.11% <= 5.30%, held here on the stored numbers: the run gated the mean alone) |
| 10 minutes, the ear alone (7,500 steps, no reset): first / last minute | 0.97%, 2.1%, 0.9998 / 1.03%, 6.6%, 0.9980 |
| the same against training's own rounding in each minute (run `M7-B10/20261209T211450Z`, the code after review) | **pass** both: first 0.97% <= 2.02%, worst 2.1% <= 4.5%; last 1.03% <= 2.10%, worst 6.6% <= 9.2% (training's own worst there is 4.6%, at the same frame 356) |
| the same: step of the ear, ms p50 / p99 | 3.05 / 3.07 and 3.04 / 3.06 |
| the same: allocated on the device before / after, bytes | 83,611,870,208 / 83,611,870,208 |

Reference: the trainer's ear from its files, unfolded (`scripts/train_thinker.py::loaded`), on the audio as a
build stores it (FLAC, 16 bit), through `duplex_data.user_wave` and `thinker_loss.user`. The tolerance is that
of rounding because two things differ by design: the LoRA is folded into bf16 weights, and the frames come one
at a time through a CUDA graph. The GPU rows are as coarse as bf16: an error under 1% shows in the CPU row alone.
The CPU row is of the eager float32 path; the CUDA graph with its state in place is held by the GPU rows alone,
and their mean cannot see a few wrong frames (2.06% leaves 1.07 points: about one frame in 100 wholly wrong can pass).
The worst frame is further than training's own worst (5.1% against 2.7% in the conversation; 6.6% against 4.6% in
the last of 10 minutes, where both name the same frame): single frames that bf16 rounds badly, within the tolerance;
which audio they are was not looked at. Run `211450Z` repeated the conversation row (the same numbers, pass with the
worst frame gated) and was the first GPU run of the repaired reset.

Memory: 83.6 GB allocated with the student (82.3 with Mimi), 83.8 with the head, 112.6 GB reserved at the peak,
36.7 of 150.1 GB free. `open` 147 to 154 s.

For M7-C1: a student engine is a profile whose `thinker.ckpt` is the `model.pt` of a pack (`paper.profile` makes
one from the live profile); `start(seed, deltas)` takes the `model.pt` of another pack, not a trainer's
checkpoint; `user_codes` of a record are zeros; `report()["ear"]` says which ear ran.

Cost: $6.86 billed under the tag, of $12 (`211450Z` 0.71; at list price `192458Z` 1.11, `193626Z` 1.47, `195120Z` 3.45; the pack on a CPU).
