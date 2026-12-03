# 0004 The model volume is a Modal Volume of version 1 that holds a Hugging Face cache

Numbers 0001 to 0003 are assigned to M1-03, M1-14 and M1b-05.

## Context

- Modal has two versions of Volumes. Its guide recommends version 2 for new Volumes, but a Volume created without
  a version is version 1, and the reference and the command line call the `version` argument experimental. There
  is no automated upgrade from version 1 to version 2.
- The authors' code loads its base models by repository name and asks for the branch `main`. A Hugging Face cache
  answers that offline: its snapshot files are relative symbolic links to blobs and `refs/main` names the commit. A
  plain directory per model (`local_dir`) does not, unless every loader is changed.
- The guide mentions symbolic links only for version 1 (they count as inodes). Smoke runs 2, 5 and 6 of
  `docs/reports/M0-09-models.md` read the links of this Volume in new containers with a read-only mount. Links on
  version 2 were not tested.

## Decision

`saplex-models` is created without `version` and is therefore version 1. It holds one Hugging Face cache, filled at
the pinned commits, in which `refs/main` of every repository holds its pinned commit.

## Consequences

- A job that loads a model sets `HF_HOME` and `HF_HUB_OFFLINE=1` and runs the libraries and the authors' code
  unchanged (spec 01, "Model volume and cloud jobs").
- The limits of version 1 apply: 500,000 inodes, and no more than about 5 commits at the same time. The download is
  95 links and at most as many blobs, written by one job.
- No job passes `version=2` for this Volume: Modal refuses a version that differs from the existing one.
- A move to version 2 means a new Volume and a second download of about 110 GB.

## Status

Accepted on 2026-12-03 (M0-09), before the download.
