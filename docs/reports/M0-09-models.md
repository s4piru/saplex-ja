# M0-09 Models on the volume

## Purpose

Put every model that M0 to M1b need on one cloud volume at a pinned revision, and record what is there: one record
per file in `locks/models.json` (spec 01, Locks) and one row per repository in the table below, with the license
lines of its model card at that revision.

## Environment

- Provider: Modal, client 1.7.0 (`pip install -e ".[cloud]"`). There is one workspace, the owner's personal one, and
  every job of M0 runs in it. The demo workspace of step 1 does not exist yet; nothing in M0 waits for it.
- Secret `huggingface` with the key `HF_TOKEN` (a read token). Only `huggingface_hub` reads it, inside the fetch job.
- Volume `saplex-models`, version 1 (the default), mounted at `/models`:

```
/models/huggingface/hub/models--<org>--<name>/blobs/<hash>            the content
                                             /snapshots/<commit>/...  relative links to the blobs
                                             /refs/main               the pinned commit
/models/runs/<run id>                                                 attempt marker of a fetch run
/models/smoke/...                                                     the same tree, written by smoke runs
```

A job that loads a model sets `HF_HOME=/models/huggingface` and `HF_HUB_OFFLINE=1` and mounts the volume read-only.

## Method

- The pinned list is `MODELS` in `src/saplex/cloud/volume.py`: the commit of the branch `main` of each repository as
  the public Hugging Face API gave it on 2026-12-02. The owner confirmed the terms of every model on it.
- Of `kyutai/moshiko-pytorch-bf16` only the Mimi codec (`tokenizer-e351c8d8-checkpoint125.safetensors`) and the card
  are taken. The Moshiko language model in that repository is not confirmed and is not downloaded.
- `openmartdev/AwakenFullDuplex-Qwen3Omni` is the authors' English release. The license of its weights is undecided
  (see its license line below). It is on the volume for private verification in M0 only: never an initialization,
  never redistributed.
- The job (`saplex.cloud.volume.fetch`, in a container with 4 cores, 8 GiB and no GPU) does this for each repository:
  ask the hub for the pinned commit and stop unless it answers with exactly that commit; `snapshot_download` of
  that commit into the cache (`huggingface_hub` 1.14.0, the version the authors' code pins); write `refs/main`;
  commit the volume; hash every file through its snapshot path, in threads; stop unless the size of every file,
  and the SHA-256 of every file kept in LFS, are the ones the hub states.
- A fetch is attempted once per run: the job first writes and commits `runs/<run id>` and does not start when that
  file exists, because Modal starts a preempted or crashed input again by itself. It ends at the deadline given by
  `--minutes`, counted from the start of the command; the same number is the timeout of the function. No retries,
  no region, nothing non-preemptible.
- The script writes `locks/models.json` and the rows of the table from what the job returns. No number is typed.
- `saplex.locks.verify` runs in a second function (1 core, no GPU) that mounts the volume read-only and compares it
  with the `locks/models.json` of the checkout that starts it.

## Commands

```
modal run scripts/fetch_models.py::fetch                                 # smoke run: files up to 20 MB, below smoke/
modal run --detach scripts/fetch_models.py::fetch --full --minutes 120   # the download
modal run scripts/fetch_models.py::verify                                # exit status 1 and one line per problem
```

## Models on the volume

Bytes is the sum over the files fetched; Checked is the day of the run that wrote the row.

| Repository | Revision | Files | Bytes | License lines of the model card | Checked |
|---|---|---|---|---|---|

## What remains unknown

- Whether every loader works with the cache on a read-only mount (some write `.no_exist` entries). M0-10 finds out
  with its smoke run.
