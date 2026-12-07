# 01 Architecture

Details and reasoning are in `design-plan.md` (the full plan, v1.2). This file fixes the structure.

## Runtime: one frame

```mermaid
sequenceDiagram
    participant B as Browser
    participant R as Relay (CPU)
    participant E as Mimi encoder
    participant T as Thinker
    participant K as Talker
    participant D as Mimi decoder
    B->>R: 20 ms PCM packets
    R->>E: 1,920 samples (frame k)
    E->>T: 8 user codes q[k]
    Note over T: input = fuse(q[k], embed(fed[k-1]))<br/>mask by state, sample y[k]
    T->>K: fed[k] (pause becomes PAD)
    Note over K: returns audio codes of logical frame k-1
    K->>D: 8 agent codes
    D->>R: 1,920 samples
    R->>B: PCM + token for display
    T-->>T: fed[k] is the input of frame k+1
```

Facts from the authors' code [Code]: `fed[k]` enters the talker in the same tick; the talker returns
logical frame `k-1`; nothing waits for the text lead at run time; after the input stops, `LEAD + 1` PAD frames
are flushed; frame 0 is a forced SS but still consumes the user's first frame.

## Training curriculum

```mermaid
flowchart TB
    S1a[1a Read-out<br/>audio adapter, transcription NLL] --> S1b[1b Distillation<br/>audio adapter, KL to original ear]
    S1b --> S2[2 Pauses<br/>LoRA + 15 rows, single stream]
    S2 --> S3a[3a Format transfer<br/>two channels, KL beta 0.8]
    S3a --> S3b[3b Multi-turn<br/>+ fusion, + adapter, noise]
    S3b --> S4a[4a Barge-in]
    S4a --> S4b[4b Backchannel]
    TV0[Talker v0<br/>pilot data] --> TV1[Talker v1<br/>full data]
    S4b --> SYS[Coupled system]
    TV1 --> SYS
```

Each stage runs as: 32-example overfit test, 5% pilot, production run.
The thinker and the talker share only token IDs, their meaning and the frame contract, so they train in parallel.

## Data pipeline

```mermaid
flowchart LR
    TXT[Text generation<br/>user simulator + frozen thinker<br/>token IDs saved] --> TTS[TTS<br/>designed voices]
    TTS --> ALN[Alignment<br/>word level + phone level]
    ALN --> PLAN[Group planning<br/>and stream building]
    PLAN --> TL[Timeline composer<br/>two channels, pauses,<br/>barge-ins, noise]
    TL --> QC[Quality gates<br/>replay, CER, splits]
    QC --> ENC[Mimi encoding]
    ENC --> SH[Shards + manifest]
```

## Package map

| Package | Responsibility | May import |
|---|---|---|
| `saplex.stream` | Token spec, grammar replay, group planner, stream builder, barge-in cut | standard library only |
| `saplex.text` | Character classes and the statistics of replies, the content mask over token bytes, the character error rate, kana and mora, bunsetsu and morpheme boundaries | `fugashi` |
| `saplex.align` | Aligner wrapper, spelling-reading-token mapping, token onsets, agreement of two timings | `saplex.text`, `saplex.datagen` (readings, records) |
| `saplex.datagen` | The records of the pipeline and their JSON form (`schema`); the manifest, its split check and the rights register (`manifest`); the reply filter (`filters`); the Japanese texts shown to the user simulator (`prompts`); the readings that the generator fixes (`readings`); the text generation job (`textgen`); the calls into Qwen3-TTS with the arguments that the bake-off found necessary (`tts`); the registry of the designed voices, their descriptions and the backchannels of the bank (`voices`); the stream of one agent turn from the real times of its tokens (`streams`); the two channels and the stream of a stage-3 dialogue (`timeline`); the Mimi codes of the two channels (`encode`); the shards of records and their tone test (`shards`); the quality gates of a clip, a record and a set (`quality`); the coverage sentences, their targets and what they cover (`coverage`); quality gates, shards | `stream`, `text`, `align`; `schema` and `manifest` import the standard library only; `textgen` and `coverage` import `cloud` (the model volume, the thinker, batches), and `torch` and `transformers` only inside the functions that run in its job; `torch` and `qwen_tts` (the extra `tts`) only inside `tts.load`, `tts.seed` and `tts.environment` |
| `saplex.model` | Thinker wrapper (adapters, LoRA, rows), talker build and transplant | `torch`, `transformers`, `moshi`, `safetensors` |
| `saplex.train` | Datasets, losses, trainer, per-stage configs: the examples of the talker (`talker_data`, numpy only), its loss (`talker_loss`) and the resumable loop of every model (`loop`) | `model`, `stream` |
| `saplex.eval` | JA-FDB-mini tasks, scoring, reports | `stream`, `text` |
| `saplex.serve` | Engine interface and adapters, wire protocol, relay, the worker around an engine, admission, ledger, the store adapter, the gateway, the Modal app of the demo | `locks`, `cloud`; `model` only inside engine adapters; `torch`, `moshi` and `sentencepiece` (the extra `moshi`) only inside the methods of `engines.llm_jp_moshi`; `websockets`, `psycopg` and `uvicorn` (the extra `serve`) only inside the functions that connect or serve; `modal` only in `cloud_app` |
| `saplex.locks` | Pinned revisions, hashes and prices; `make doctor` | standard library only |
| `saplex.cloud` | The model volume (name, mount point, pinned model repositories, the fetch job, the check of one model against the lock) and the volume of the runs; one attempt per run and the deadline of a cloud job; the Common Voice clips (pinned archive, download job, choice of the clips, manifest); `japanese`: the probe of the frozen thinker's Japanese (its three steps and the tables of its report); `upstream`: the authors' English demo, run as child processes and measured from outside; `format_diag`: the format diagnosis on the sessions of the authors' model (the tabulations of a recorded stream, the round trip through the stream builder, the tables of its report); `tts_bakeoff`: the TTS bake-off (its sentences, voices and matrix, the synthesis job and the recognition job, the numbers of a clip and the tables of its report); `voice_bank`: the run that makes the voices and the backchannel bank with the jobs of `tts_bakeoff` (its plan, and what it keeps of the clips); `onsets`: the second hearing of the replies by the aligner and the comparison of the two timings; `records`: whole dialogues spoken by the voices of the registry (a clip that fails its gates up to three times), composed, encoded, checked and packed | `locks`, `text`, `stream`, `align`; `datagen.tts` in `tts_bakeoff`; `huggingface_hub` only inside the fetch job; `torch`, `transformers`, `soundfile` and `soxr` only inside the functions of `japanese` that run in a job (the probe, and the text generation of `datagen.textgen`, which uses its loader, its batches and `generate`); `torch`, `transformers` and `qwen_asr` only inside `format_diag.load` and `tts_bakeoff.load_ears` |

Rules: `stream` and `locks` never import heavy dependencies, so their tests run anywhere.
Nothing imports from `serve` or `eval`. Scripts in `scripts/` are thin command-line wrappers.
`cloud` never imports the provider's client: a script that defines a cloud job does (`pip install -e ".[cloud]"`,
which needs Python 3.11 or newer because the Modal client 1.7 does not install on 3.10), so the tests of `cloud`
need neither the client nor an account. What the image of a job installs is an extra of `pyproject.toml` that
`make setup` leaves out (`fetch`, `thinker`, `align`); a test that needs such a package is skipped where it is absent.
In `serve` one module imports the client, `cloud_app`, which nothing else imports; its tests put a stand-in in
the place of the client.
In `model`, the modules that only handle names, shapes and report text (`talker_keys`, `talker_report`) import
nothing heavy and CI tests them. The modules that build or run a model (`talker_build`, `talker_bench`, `talker`,
`text_emb`) import `torch`, `moshi` and `safetensors` (`pip install -e ".[moshi]"`); their tests carry the marker
`moshi`, which the default run deselects (`docs/decisions/0005-torch-tests.md`).

## Repository layout

```
src/saplex/{stream,text,align,datagen,model,train,eval,serve,cloud}/
src/saplex/locks.py           compares the locks with the disk (make doctor)
tests/<same tree>/            unit tests, deterministic, no GPU
configs/                      persona_ja.txt (the system message); yaml: timeline, stages, talker, serving
scripts/                      command-line entry points and issue tooling
locks/                        code.json, models.json, prices.json
third_party/awaken/           the authors' repository, pinned (git submodule), read-only
reference/                    reference code from the design phase (ported by M0 tasks, then removed)
docs/{spec,guide,logs,reports,decisions}/
web/                          static demo site (M1b); viewer/: the listening viewer of records (scripts/export_viewer.py)
```

## Locks

`locks/code.json` and `locks/models.json` map a path to the record made when that path was pinned.

| Lock | Each path is | Record | Compared with the disk |
|---|---|---|---|
| `code.json` | a git checkout in the repository (`third_party/awaken`) | `{"revision": "<commit>"}` | `revision` and the commit checked out |
| `models.json` | a file below the root of the model volume | `{"revision": "<revision of the model repository>", "size": <bytes>, "sha256": "<hex digest>"}` | `sha256` and the digest of the file |

`saplex.locks.verify(paths)` takes `{lock file: directory that its paths are relative to}` and returns one line for
every path that is missing or differs; an empty list means no drift. The digest alone pins the content of a model
file; its `revision` and `size` are kept for the download and the report and are not compared.

- `make doctor` runs `python -m saplex.locks` in the checkout: `verify` with `code.json` and the repository
  root. The command prints the lines to stderr and exits with status 1 if there are any, so `make doctor` fails.
  `code.json` pins `third_party/awaken`, so a fresh clone needs `git submodule update --init` first: a submodule
  that was not fetched is reported as missing.
- A cloud job that loads a model calls `verify` with `models.json` and the mounted volume before it loads
  anything, and stops if a line comes back. A job that reads only some of the pinned files may give `verify` a lock
  that holds only their records (a pass over the whole volume reads about 110 GB):
  `saplex.cloud.volume.drift(lock, directory, subset)` writes the records of the files in one directory of the
  volume to the lock file `subset` and verifies those, and a directory without a record is a problem too.
  `scripts/measure_baseline.py` and the worker of the demo hash the 15.8 GB of LLM-jp-Moshi-v1 with it, in 18 to
  54 s. The fetch job does not call `verify`: it writes the files that
  `models.json` records. A job with a GPU whose files are most of the volume may leave the hashing to its caller,
  as `scripts/run_upstream.py` does (it loads 78.8 GB) and `scripts/generate_text.py` (the thinker and Gemma 4 31B,
  which brings 62.6 GB more to the volume): one pass over the 110 GB of the first eight repositories takes about two and a half
  minutes, which on an H200 is about $0.27 at every start and would add its 154 s to a cold start of 159 to 210 s
  (`docs/reports/M0-10-english-baseline.md`). The caller then runs `modal run scripts/fetch_models.py::verify` (one
  core, less than a cent) right before it starts the job, and starts the job only if that command ends with status
  0 (`docs/decisions/0009-gpu-jobs-do-not-hash.md`). `scripts/probe_japanese.py` did not: it hashed the 70.5 GB of
  the thinker inside its H200 job, 87.7 and 108.9 s together with the decoding of its clips
  (`docs/reports/M0-12-japanese.md`).
- `scripts/fetch_models.py` writes `models.json` from what its fetch job hashed on the volume. Its second command
  runs `verify` in a function that mounts the volume: `modal run scripts/fetch_models.py::verify`.

`locks/prices.json` holds the unit prices of the provider with the date and the source of the price list: one
GPU of each kind, one physical CPU core and one GiB of memory, in USD per second. The list shows prices per hour
and bills per second, so a price is written as the exact quotient `"4.99/3600"` (the H200), never as a rounded
decimal. An hourly price of `08-costs-licenses-risks.md` is 3600 times the sum over its host: one GPU, its cores
and its GiB of memory (`tests/test_locks.py` checks each one).

## Model volume and cloud jobs

`saplex.cloud.volume` is the one place that names the two volumes and what is on the model volume.

| Name | Value |
|---|---|
| `NAME` | `saplex-models`, a Modal Volume of version 1 (the default; `docs/decisions/0004-model-volume.md`) |
| `MOUNT` | `/models` |
| `HF_HOME` | `/models/huggingface`: a Hugging Face cache, so a path of `models.json` is `huggingface/hub/models--<org>--<name>/snapshots/<commit>/<file>` |
| `MODELS` | model repository -> pinned commit; `ONLY` names the files of a repository that is not taken whole |
| `snapshot(repo)` | the directory of that cache with the files of a repository at its pinned commit, for a job that loads a model by path |
| `verify(lock, keep)` | `saplex.locks.verify` for the records of a lock file that a job reads; raises if a file differs, or if the lock holds no record of something the job reads (Locks) |
| `RUNS`, `RUNS_MOUNT` | `saplex-runs`, mounted at `/runs`: the volume a job writes to, below `/runs/<TASK-ID>/<run id>/` (attempt markers, outputs larger than a return value) |

`saplex.cloud.commonvoice` names the third volume, `saplex-data` at `/data`: below `/data/common-voice-27.0-ja/` it
holds the 200 chosen clips of Common Voice (`clips/<name>`) and their sentences (`references.json`). Only the
download job writes it, and its command writes the manifest of the clips into the repository
(`docs/reports/M0-12-clips.json`): names, ids, hashes and durations, no sentence and no speaker.

`refs/main` of every repository in the cache holds its pinned commit. A job that loads a model mounts the volume
read-only and sets `HF_HOME` to the value above and `HF_HUB_OFFLINE=1`; a library that asks for the branch `main`
then gets the pinned snapshot and nothing is downloaded.

Rules for every cloud job (`docs/guide/WORKFLOW.md`, section 7):

- The caller sets an absolute deadline once (seconds since the epoch) and passes it as an argument; the job calls
  `check_deadline(deadline)` when it starts and between its steps. The timeout of the provider counts each attempt
  separately, so it is only the backstop.
- A job that costs money when it runs twice calls `claim(marker, commit)` first, with a marker path that contains
  its run ID on a volume it may write, and with the commit of that volume. Modal starts a preempted or crashed
  input again by itself whatever `retries` says; the second start finds the marker and raises. A job that mounts
  the model volume read-only puts its marker on the volume of the runs.
  The commands of `scripts/tts_bakeoff.py` then go on by themselves (since M2-04): the caller reads the clips that
  a synthesis kept, and spawns each of the other jobs again as another attempt with a marker of its own and the
  same deadline, four starts in all (`patient`).
- `retries=0`, an explicit `timeout`, no region, nothing non-preemptible.
- At its start a job calls, in this order, `claim` (if it costs money when it runs twice), `check_deadline`, and
  `verify` (if it loads a model, unless its caller verified the volume, see Locks).

## Deployment view

```mermaid
flowchart TB
    U[Visitor] -->|HTTPS| P[Static site + Turnstile]
    P -->|POST /api/session| A[Admission, CPU]
    A --- L[(Ledger<br/>transactions, unique keys)]
    U -->|WSS with ticket| RL[Relay, CPU]
    RL -->|WSS + proxy auth token| G[GPU worker<br/>max 1 container<br/>not public]
    G --- V[(Model volume)]
    A -. start only after the reservation commits .-> G
```

The GPU entry point is never public. See `07-serving.md`.
