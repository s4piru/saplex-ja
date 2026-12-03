# Spending ledger

Tranches (plan v1.2): 1 = about $460 (M0 to M2 and the baseline demo), 2 = about $790, 3 = about $580.
A tranche opens only after the human approves the previous gate review.

| Date | Task | Resource | Planned USD | Billed USD | Note |
|---|---|---|---|---|---|
| 2026-12-03 | M0-09 | Modal, CPU only (4 cores, 8 GiB): smoke runs, then the download of about 110 GB to the model volume | 5 | 0.14 | six smoke runs 0.002; download and `verify` 0.135 (CPU 0.042, memory 0.009, network egress 0.084) |
| 2026-12-03 | M0-10 | Modal: checks without a GPU (image build, offline cache, wrapper with stand-ins), then one H200 with 8 cores: a smoke run (one cold start, one short session through each entry point) and the full run (three cold starts, each with one paced server session and one offline session) | 25 | | |
