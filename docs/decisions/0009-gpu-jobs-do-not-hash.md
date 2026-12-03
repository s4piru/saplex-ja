# 0009 A job with a GPU does not hash the model volume; its caller verifies it on a CPU first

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

A job with a GPU does not call `verify`. Its caller runs `modal run scripts/fetch_models.py::verify` right before
it starts the job and starts the job only if that command ends with status 0. `scripts/run_upstream.py` is the
first such job.

## Consequences

- A cold start holds no hashing of ours. The md5 pass of the authors' loader stays in it: it is part of their load.
- The check costs less than a cent and about two and a half minutes of waiting, outside the GPU container.
- The rule holds by procedure and not by code: a caller that leaves `verify` out loads files nobody compared with
  the lock. The commands of every report with a GPU run therefore start with it, and the report names the run.
- A fetch that runs between `verify` and the job is not noticed. No fetch is started while GPU jobs are planned.

## Status

Accepted on 2026-12-03 (M0-10), before the first GPU run.
