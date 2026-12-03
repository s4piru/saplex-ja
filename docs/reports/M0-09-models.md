# M0-09 Models on the volume

## Purpose

Put every model that M0 to M1b need on one cloud volume at a pinned revision, and record what is there: one record
per file in `locks/models.json` (spec 01, Locks) and one row per repository in the table below, with the license
lines of its model card at that revision.

## Environment

- Provider: Modal, client 1.7.0 (`pip install -e ".[cloud]"`, Python 3.11 or newer). There is one workspace, the
  owner's personal one, and every job of M0 runs in it. The demo workspace of step 1 does not exist yet; nothing in
  M0 waits for it.
- Secret `huggingface` with the key `HF_TOKEN` (a read token). Only `huggingface_hub` reads it, inside the fetch job.
- Volume `saplex-models`, created without a version (version 1, says the documentation; the reason is in
  `docs/decisions/0004-model-volume.md`), mounted at `/models`:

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
modal run scripts/fetch_models.py::verify --minutes 30                   # exit status 1 and one line per problem
```

After the download: commit `locks/models.json` and this report, and write the billed amount to `costs.md`. It is the
sum of `cost` over the rows that `modal billing report --for today --resolution h --show-resources --tag-names task
--json` gives for the tag `{"task": "M0-09"}` (the day of the report is the UTC day).

If the local command dies during a detached run, the job goes on but nothing writes the lock. Until a fetch has
written it, `verify` refuses to start: a lock without a record would compare nothing and report no problem. Wait
until `modal app list` shows the app as stopped, then start the same command again: the new run finds the files in
the cache, hashes them again and writes the lock and the table. Never start a second fetch while one is running;
both would write the same files.

## Models on the volume

Bytes is the sum over the files fetched; Checked is the day of the run that wrote the row.

| Repository | Revision | Files | Bytes | License lines of the model card | Checked |
|---|---|---|---|---|---|

## Smoke runs (2026-12-03)

Six runs, all without a GPU, with a timeout of 600 s (the probe: 300 s) and all on `/models/smoke`. The time is that
of the whole command on the local machine.

| Run | Command | Result | Time |
|---|---|---|---|
| 1 | `modal run scripts/fetch_models.py::fetch` | 67 files with 27,322,524 bytes from the eight repositories, 1.6 to 3.4 s per repository, 20 s for the job; the image was built in 3.6 s; lock and table written | 34.0 s |
| 2 | `...::verify`, with one SHA-256 of that lock changed by hand | a new container hashed the files through their links on a read-only mount: one line, for the changed record, and exit status 1 | 11.2 s |
| 3 | `...::fetch_job --run-id 20261203T104959Z --deadline <10 minutes ahead> --smoke`, the run ID of run 1 | `RuntimeError: /models/smoke/runs/20261203T104959Z exists: this run was attempted before and is not started again`, exit status 1 | 8.0 s |
| 4 | `...::fetch`, its container stopped with `modal container stop` after the first repository | Modal started the same input in a second container 6 s later; the marker refused it; there was no third start; exit status 1 and the lock of the checkout untouched | 18.5 s |
| 5 | `...::verify` with the lock of run 1 | no line, exit status 0 | 6.3 s |
| 6 | the probe below | all eight repositories resolve the branch `main` offline to the pinned snapshot | 9.0 s |

What the runs show about the service:

- **Links survive.** `modal volume ls` lists the entries of a snapshot with the type `link`; runs 2 and 5 hashed all
  67 files through them in a container that had not written them; `os.readlink` in run 6 gave
  `../../blobs/0b45b5f519005a76234eca19f7b08ce3ac6322d3`.
- **`refs/main`** holds the 40 characters of the commit and no line end, which is what `huggingface_hub` reads back.
- **Offline readers.** Run 6 ran this in a function with `HF_HOME=/models/smoke/huggingface`, `HF_HUB_OFFLINE=1` and
  the volume mounted read-only; every path was the one below `snapshots/<pinned commit>`, and writing to the mount
  failed with `OSError(30, 'Read-only file system')`:

  ```python
  {repo: [hf_hub_download(repo, "README.md"), snapshot_download(repo)] for repo in volume.MODELS}
  ```

- **LFS.** Five of the 67 files are kept in LFS; for each the SHA-256 that the job computed is the one the hub states.
- **The secret.** Modal checks `required_keys=["HF_TOKEN"]` when the function is created. The job never reads the
  value; `huggingface_hub` takes it from the environment. An error of the hub client holds its request, whose
  headers hold the token, and Modal sends the pickled error of a failed input back to the caller; `fetch` therefore
  raises such an error again as a `RuntimeError` that has only its text (checked offline with a made-up token, not
  in a smoke run).
- **A restart is not a retry.** Run 4 had `retries=0` and Modal still ran the input a second time after its container
  was stopped. The exception of the refused attempt was final.
- **Settings as Modal reports them** (`modal function info`, `modal function variants`): 4.0 cores, 8192 MiB, no
  GPU, `timeout` 600, `max_retries` 0, `nonpreemptible` false, no region, no cloud; the `with_options` call of the
  entry point is a variant with `timeout: 600`. A timeout longer than the 600 s of the decorator is first used by
  the download. If it did not apply, that run would end after 10 minutes with its finished files kept.
- **Billing.** `modal billing report` answers in this workspace and shows the tag `task`. Run 1 cost $0.00172: CPU
  $0.00127 (96.75 core-seconds) and memory $0.00043 (194.9 GiB-seconds), which is 24 s of the requested 4 cores and
  8 GiB, and network egress $0.00002. Run 4, which found every file in the cache, has no egress row.

The license lines that run 1 read from the eight cards agree with the table of spec 08.

## Estimate for the download

The download is 95 files with 110,191,414,721 bytes; the largest file has 15,375,500,136 bytes (public API, the
pinned revisions, 2026-12-03). The fetch container costs $0.2532 an hour at its request (`locks/prices.json`: 4 cores
and 8 GiB). Modal bills the larger of request and use, and a container may use 16 cores more than it requests, so
with 8 GiB this container costs at most $1.01 an hour. Memory above the request would be billed as used.

A smoke run may not take a file above 20 MB, so it measured the cost per request and not the bandwidth: 0.3 s per
file (19.9 s for 67 files) and 1.0 to 1.2 s per repository when nothing is left to download (run 4). Hashing took
less than 0.05 s per repository in run 1 and 0.2 s for 7.3 MB in a new container (run 4); that is no rate for large
files either. Read as a rate, run 1 gives 1.37 MB/s, and 110.19 GB at 1.37 MB/s would be 22.3 hours and $5.64. That
figure is the latency of 67 small requests and is not the estimate.

| If the download averages | It takes | At the request price |
|---|---|---|
| 200 MB/s | 9 min | $0.04 |
| 50 MB/s | 37 min | $0.16 |
| 15.3 MB/s | 120 min, the deadline | $0.51 |

Whatever the rate, `--minutes 120` ends the run after two hours: at most $0.51 at the request price and $2.02 at the
price of 20 cores, against 5 USD planned. Below 15.3 MB/s the run ends unfinished. Every finished repository is
committed and a second run skips its files; whether the files of the repository that was being downloaded survive
the timeout is not verified. `verify` with 1 core and 1 GiB costs $0.055 an hour.

The table and both caps leave out network egress, the third resource in the billing rows of a run that downloads:
$0.0000167 for the 27,322,524 bytes of run 1. If it grows with the bytes fetched, the download adds about $0.07.
Like the 1.37 MB/s, that figure comes from 67 small requests and is no measured share for large files. The billing
report shows it before the egress allowance of the plan. The comparison with 5 USD planned does not change.

The progress bars of `snapshot_download` in the log of the run show the real rate within the first minute.

## What this changes

- Spec 01: the package `saplex.cloud` and the section "Model volume and cloud jobs" (names, `refs/main`, the two
  rules for a job). Spec 08 is unchanged: the license lines agree with its table.
- `WORKFLOW.md` section 7 asks for "no automatic retries"; on Modal `retries=0` does not give that (run 4). Every
  job that costs money when it runs twice needs `claim`; the section now says so.

## What remains unknown

- The download rate and the hashing rate for large files, and how network egress grows with the bytes fetched
  (see the estimate).
- Whether every loader works with the cache on a read-only mount (some write `.no_exist` entries). `huggingface_hub`
  itself does (run 6); M0-10 finds out for the authors' code with its smoke run.
- The Image Builder Version of the workspace: `modal environment list --json` shows `null`.
