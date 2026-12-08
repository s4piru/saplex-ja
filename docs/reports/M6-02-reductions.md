# M6-02 Cost reductions: what is known, and what was not tried

Nothing was run for this task ($0 of the planned $40). The serving configuration is decided in
`docs/decisions/0066-serving-configuration.md`: one H200, 8 cores, 128 GiB, bf16, on demand.

## What bounds every reduction

| Fact | Number | Source |
|---|---|---|
| Step of the engine on the H200, p50 / p95 | 67.1 to 68.8 ms / 71.8 to 76.0 ms of 80 ms | `docs/reports/M2-07-paper-engine.md`; the same behind the worker (M6-01, pull request #132) |
| GPU memory, peak allocated / largest sample of the device | 105.2 GB / 112.3 GB | M2-07 |
| Of that, the prefill of the persona (302 tokens) | 22.9 GB (0.0755 GB a token) | spec 05; M2-07 |
| Between sessions [Inferred: reserved 111.5 less cached 29.2] | 82.3 GB | M2-07, `arm.mem_gb` |
| Until the worker listens, weights on the volume | 153 to 158 s | M6-01 |

## The three reductions of design-plan 9.4

| Reduction | Price ($/h) | Needs | Why not now | If it held |
|---|---|---|---|---|
| 1. RTX PRO 6000, 96 GB (8 cores, 64 GiB) | 4.28 | the prefill of the persona a few tokens at a time, inside the authors' prefill (new code, with the test "chunked equals one-shot"), so that the peak stays near 84 GB; then the frame time on that GPU | the step has 11 ms of room on the H200, and nobody has measured it on the smaller GPU; one to two days and about $20 of GPU | a third less for every GPU second: an isolated visit of 535 s costs $0.64 and not $0.95 |
| 2. L40S, 48 GB, thinker quantized to 4 to 8 bits | 2.44 | quantization and its evaluation (decision distributions, SS/SE shifts, E1/E3/E4) | a slower GPU with quantized layers cannot hold the 80 ms that the H200 holds by 11 ms | not expected to hold |
| 3. GPU memory snapshot | 6.39 | a deployed app (the owner's), and a snapshot of a container whose engine is a child process with 105 GB on the device: support unknown | cannot be tried with `modal run` | the 153 to 158 s of loading, about 30% of the GPU time of an isolated visit |

An isolated visit of 535 s is 155 s of start, a session of 180 s, the idle 180 s and 20 s for the end, at list price.
