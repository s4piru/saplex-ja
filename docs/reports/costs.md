# Spending ledger

Tranches (plan v1.2): 1 = about $460 (M0 to M2 and the baseline demo), 2 = about $790, 3 = about $580.
A tranche opens only after the human approves the previous gate review.

| Date | Task | Resource | Planned USD | Billed USD | Note |
|---|---|---|---|---|---|
| 2026-12-03 | M0-09 | Modal, CPU only (4 cores, 8 GiB): smoke runs, then the download of about 110 GB to the model volume | 5 | 0.14 | six smoke runs 0.002; download and `verify` 0.135 (CPU 0.042, memory 0.009, network egress 0.084) |
| 2026-12-03 | M0-13 | Modal, one H200 with 8 cores and 64 GiB ($5.88 an hour): a smoke run of 100 frames, then the frame time and memory of talker candidate D; CPU-only runs for the key tables | 5 | 0.48 | H200 0.383, CPU 0.042, memory 0.050; the two GPU runs took 52 s and 208 s in the job |
