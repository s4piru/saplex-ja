# M0-09 Models on the volume

## Purpose

Put every model that M0 to M1b need on one cloud volume at a pinned revision, and record what is there: one record
per file in `locks/models.json` (spec 01, Locks) and one row per repository in the table below, with the license
lines of its model card at that revision.

## Environment

- Provider: Modal, client 1.7.0 (`pip install -e ".[cloud]"`, Python 3.11 or newer). There is one workspace, the
  owner's personal one, and every job of M0 runs in it. The demo workspace of step 1 does not exist yet; nothing in
  M0 waits for it. The owner states a workspace budget of $100 a month (in the prompt that started this run). The
  client does not show it: `cycle_budget_dollars` is unset for the one environment, `main`
  (`modal.environments.list_environments()`), and `modal workspace settings list` has no such setting. Whether a
  budget set in the dashboard would show there is not known.
- The Image Builder Version of the workspace is 2026.10 (`modal workspace settings list`, 2026-12-03). The
  environment `main` sets no other: `modal environment list --json` shows `null` for it.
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
- `google/gemma-4-31B-it` (Apache-2.0, not gated; the user simulator of M1-02) joined the list on 2026-12-03 at
  the commit that the API gave on that day. It was no part of the download that this report describes: a later
  full fetch (the same command) adds it to the volume, to `locks/models.json` and to the table below, and the
  Checked date of a row is the day of the fetch that wrote it.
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
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `26291f793822fb6be9555850f06dfe95f2d7e695` | 25 | 70,530,595,574 | `license: other`<br>`license_name: apache-2.0` | 2026-12-04 |
| `kyutai/moshiko-pytorch-bf16` | `2bfc9ae6e89079a5cc7ed2a68436010d91a3d289` | 2 | 384,650,559 | `license: cc-by-4.0` | 2026-12-04 |
| `llm-jp/llm-jp-moshi-v1` | `1b5ccfae9cb4f9e981af7538c55671175236af40` | 7 | 15,760,962,950 | `license: apache-2.0` | 2026-12-04 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 13 | 4,544,229,700 | `license: apache-2.0` | 2026-12-04 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 13 | 4,520,163,832 | `license: apache-2.0` | 2026-12-04 |
| `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` | 12 | 4,703,114,308 | `license: apache-2.0` | 2026-12-04 |
| `Qwen/Qwen3-ForcedAligner-0.6B` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7` | 10 | 1,840,072,459 | `license: apache-2.0` | 2026-12-04 |
| `openmartdev/AwakenFullDuplex-Qwen3Omni` | `d4f5f5295fe483e6437148a3663b86b51fcc96fc` | 13 | 7,907,625,339 | `license: other  # TBD: the license of the weights is not decided yet (see "License")` | 2026-12-04 |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | 12 | 62,578,686,256 | `license: apache-2.0`<br>`license_link: https://ai.google.dev/gemma/docs/gemma_4_license` | 2026-12-04 |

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

## The download (2026-12-03)

`modal run --detach scripts/fetch_models.py::fetch --full --minutes 120` at commit `1c58329`, run ID
`20261203T113037Z`. The command took 8 min 38 s (11:30:35 to 11:39:13 UTC) and ended with status 0. The job printed
one line per repository; "fetched" is the download, `refs/main` and the commit of the volume, "hashed" is the pass
over the files in threads.

| Repository | Bytes | Fetched in | Hashed in |
|---|---|---|---|
| `Qwen/Qwen3-Omni-30B-A3B-Instruct` | 70,530,595,574 | 261.7 s | 8.6 s |
| `kyutai/moshiko-pytorch-bf16` | 384,650,559 | 5.4 s | 0.7 s |
| `llm-jp/llm-jp-moshi-v1` | 15,760,962,950 | 77.6 s | 15.4 s |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 4,544,229,700 | 19.9 s | 3.8 s |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 4,520,163,832 | 21.7 s | 3.8 s |
| `Qwen/Qwen3-ASR-1.7B` | 4,703,114,308 | 22.6 s | 4.3 s |
| `Qwen/Qwen3-ForcedAligner-0.6B` | 1,840,072,459 | 8.9 s | 1.9 s |
| `openmartdev/AwakenFullDuplex-Qwen3Omni` | 7,907,625,339 | 35.5 s | 7.0 s |
| All eight | 110,191,414,721 | 453.3 s | 45.5 s |

- **Rates.** 243 MB/s for the download with its commits (110,191,414,721 bytes in 453.3 s) and 2.4 GB/s for the
  hashing in threads, of files the same container had just written.
- **What the job checked.** The size of each of the 95 files and the SHA-256 of each file kept in LFS are the ones
  the hub states for the pinned commit; the job would have stopped otherwise. `locks/models.json` has 95 records.
- **`verify` afterwards.** `modal run scripts/fetch_models.py::verify --minutes 30` with that lock: a new container
  with the volume mounted read-only hashed the 95 files one after the other, printed no line and ended with status
  0. The command took 2 min 34 s (11:39:26 to 11:42:00 UTC) with the start of the container, so one pass over the
  volume reads and hashes at 0.7 GB/s or more. On an H200 the same pass would cost about $0.25 at each start
  (154 s at the $5.88 an hour of spec 08); in this function with one core it costs less than a cent.
- **The timeout.** The job ended after about 500 s, below the 600 s of the decorator, so this run does not show
  whether the timeout of 7,200 s that `with_options` set would have applied.
- **Billed.** $0.137 for the whole task (`modal billing report`, tag `task: M0-09`, read at 12:04 UTC): $0.002 for
  the six smoke runs and $0.135 for the download with its `verify`, of which CPU $0.042, memory $0.009 and network
  egress $0.084. The estimate gave $0.04 at 200 MB/s plus about $0.07 of egress; 5 USD were planned.

## What this changes

- Spec 01: the package `saplex.cloud` and the section "Model volume and cloud jobs" (names, `refs/main`, the two
  rules for a job). Spec 08 is unchanged: the license lines agree with its table.
- `WORKFLOW.md` section 7 asks for "no automatic retries"; on Modal `retries=0` does not give that (run 4). Every
  job that costs money when it runs twice needs `claim`; the section now says so.
- One pass of `verify` over the whole volume takes about two and a half minutes. Spec 01 asks a job that loads a
  model to call `verify` before it loads anything; inside an H200 container that is about $0.25 at each start and
  it is part of every cold start. M0-10 decides where its job hashes.
- Plan section 10.3 (`design-plan.md`) expected about 90 GB of models on Modal Volumes. The eight repositories are
  110.2 GB (102.6 GiB), and the plan now says about 110 GB. With its about 150 GB of data that is about 260 GB,
  inside the free 1 TiB a month the plan names, so its conclusion stands. The list price of storage is $0.09 per
  GiB-month (`modal billing rates --json`), $9.24 a month for 102.6 GiB; the billing report of the day, read at
  12:20 UTC, has no row for storage.

## What remains unknown

- Whether a timeout above the 600 s of the decorator, set with `with_options`, applies, and whether the files of a
  repository that is being downloaded survive a timeout: the download ended after about 500 s.
- Whether every loader works with the cache on a read-only mount (some write `.no_exist` entries). `huggingface_hub`
  itself does (run 6); M0-10 finds out for the authors' code with its smoke run.
