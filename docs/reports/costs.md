# Spending ledger

Tranches (plan v1.2): 1 = about $460 (M0 to M2 and the baseline demo), 2 = about $790, 3 = about $580.
A tranche opens only after the human approves the previous gate review.

| Date | Task | Resource | Planned USD | Billed USD | Note |
|---|---|---|---|---|---|
| 2026-12-03 | M0-09 | Modal, CPU only (4 cores, 8 GiB): smoke runs, then the download of about 110 GB to the model volume | 5 | 0.14 | six smoke runs 0.002; download and `verify` 0.135 (CPU 0.042, memory 0.009, network egress 0.084) |
| 2026-12-03 | M0-10 | Modal: checks without a GPU (image build, offline cache, wrapper with stand-ins), then one H200 with 8 cores: a smoke run (one cold start, one short session through each entry point) and the full run (three cold starts, each with one paced server session and one offline session) | 25 | 2.49 | H200 1.870, CPU 0.157, memory 0.399, network egress 0.001 (2.43); the four starts are 2.36 at list price for their seconds in the job. On 2026-12-04, for issue #46, two runs without a GPU of a recognizer over the kept sessions: 0.06 more (CPU 0.042, memory 0.021), read at 02:22 UTC before the provider's hour had closed |
| 2026-12-03 | M0-12 | Modal: one H200 with 8 cores and 96 GiB (smoke run, then the full probe); CPU containers for the environment checks and the Common Voice download | 15 | 0.75 | H200 0.591, CPU 0.063, memory 0.096, network egress 0.001; the two probes took 162 s and 248 s in the job |
| 2026-12-03 | M0-13 | Modal, one H200 with 8 cores and 64 GiB ($5.88 an hour): a smoke run of 100 frames, then the frame time and memory of talker candidate D; CPU-only runs for the key tables | 5 | 0.48 | H200 0.383, CPU 0.042, memory 0.050; the two GPU runs took 52 s and 208 s in the job |
| 2026-12-03 | M1b-02 | Modal, L4 and A10 (4 cores, 16 GiB each): smoke run on the L4, then one replay of a Japanese clip on each GPU; CPU-only checks of the image before them | 5 | 0.20 | the measurement 0.17: L4 0.036, A10 0.046 (the bill calls it `A10G`), CPU 0.050, memory 0.042, network egress 0.001; the two CPU-only checks are 0.062 of it. On 2026-12-04 one recognizer check of the two replies without a GPU (8 cores, 24 GiB): 0.027 |
