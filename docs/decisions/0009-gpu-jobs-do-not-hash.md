# 0009 A GPU job that loads most of the model volume may leave the hashing to its caller, who verifies it on a CPU first

## Context

- Spec 01 asked every cloud job that loads a model to call `saplex.locks.verify` before it loads anything. One pass
  over the volume (95 files, 110.2 GB) took 2 min 34 s in a function with one core (`docs/reports/M0-09-models.md`).
  In an H200 container that is about $0.25 at every start (154 s at $5.88 an hour), and it would be a part of every
  cold start: of the three that M0-10 measures, and later of the one a visitor of the demo waits for.
- Only the fetch job mounts the model volume with write access. Every other job mounts it read-only, so between two
  fetch runs its files do not change.
- The authors' loader checks the md5 of its seven pinned files at every load (13.9 s for 6.66 GB in a CPU-only run
  of M0-10). It checks neither the 70.5 GB of the base model nor the codec.
- The alternatives were: hash inside the GPU job; hash nothing and trust the loader's seven pins; hash in the
  existing CPU function right before the GPU job.

## Decision

A job with a GPU whose files are most of the volume may leave `verify` to its caller. The caller then runs
`modal run scripts/fetch_models.py::verify` right before it starts the job and starts the job only if that command
ends with status 0. `scripts/run_upstream.py`, which loads 78.8 GB of the 110.2 GB, is the first such job. A job
that does not leave it to its caller gives `verify` the records of its files inside the job, with or without a
GPU. `scripts/measure_talker.py` (20.4 GB) and `scripts/measure_baseline.py` (15.8 GB) read few files.
`scripts/probe_japanese.py` hashed the 25 files of the thinker (70.5 GB of the 110.2 GB) inside its H200 job: 87.7
and 108.9 s together with the decoding of its clips, $0.15 and $0.19 at the price of its request
(`docs/reports/M0-12-japanese.md`).

## Consequences

- A cold start of a job that leaves the hashing to its caller holds no hashing of ours. The md5 pass of the
  authors' loader stays in it: it is part of their load.
- The check costs less than a cent and about two and a half minutes of waiting, outside the GPU container.
- The rule holds by procedure and not by code: a caller that leaves `verify` out loads files nobody compared with
  the lock. The commands of every report with a GPU run therefore start with it, and the report names the run.
- A fetch that runs between `verify` and the job is not noticed. No fetch is started while GPU jobs are planned.

## Status

Accepted on 2026-12-03 (M0-10), before the first GPU run. Narrowed on the same day from every job with a GPU to
those that load most of the volume, when the jobs of M0-13 and M1b-02 came to `main`. Reworded from "does not"
to "may" when the probe of M0-12 came to `main`: it ran before this record was merged and hashed inside the job.
