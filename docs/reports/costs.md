# Spending ledger

Tranches (plan v1.2): 1 = about $460 (M0 to M2 and the baseline demo), 2 = about $790, 3 = about $580.
A tranche opens only after the human approves the previous gate review.

| Date | Task | Resource | Planned USD | Billed USD | Note |
|---|---|---|---|---|---|
| 2026-12-03 | M0-09 | Modal, CPU only (4 cores, 8 GiB): smoke runs, then the download of about 110 GB to the model volume | 5 | 0.14 | six smoke runs 0.002; download and `verify` 0.135 (CPU 0.042, memory 0.009, network egress 0.084) |
| 2026-12-03 | M0-12 | Modal: one H200 with 8 cores and 96 GiB (smoke run, then the full probe); CPU containers for the environment checks and the Common Voice download | 15 | 0.75 | H200 0.591, CPU 0.063, memory 0.096, network egress 0.001; the two probes took 162 s and 248 s in the job |
