# M1-02 Text generation with saved token IDs

## Purpose

Write the scripts of the Japanese dialogues: a simulated user (Gemma 4 31B) and the frozen thinker, which answers
under the Japanese persona and whose token IDs are saved as they were written. The task is done when a dry run of
50 dialogues has passed the filters and its acceptance rate is recorded here.

**State of this report: the code and its checks without a GPU. No GPU run was made; "Smoke run" and "Results"
are empty.** Gemma 4 31B is pinned but not on the model volume yet. The commands below say what is left, in
their order.

## Environment

- Thinker: `Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`, loaded as in M0-12
  (`saplex.cloud.japanese.load`), with the persona `configs/persona_ja.txt`.
- User simulator: `google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475` (Apache-2.0, not gated; 12
  files, 62,578,686,256 bytes by the public API), loaded in bf16 with `Gemma4ForConditionalGeneration` of plain
  `transformers`. The job stops unless every weight of the class came from the checkpoint (the load report may
  name only the tied `lm_head.weight` as absent, and nothing as unused or mismatched).
- Image of `scripts/generate_text.py`: Python 3.12 with the pins of the extras `thinker` (torch 2.8.0, transformers
  5.12.1, tokenizers 0.22.2, ...) and `textgen` (fugashi 1.5.2, unidic-lite 1.0.8: the dictionary behind the
  readings). A test compares the pins of the script with `pyproject.toml`.
- Host of the job: one H200, 8 cores, 128 GiB, limits equal to the request: $6.39 an hour by `locks/prices.json`.
  One GPU holds both models, 59.1 GiB (measured, M0-12) and 58.3 GiB (the bytes of the weight files) of 139.8 GiB.
  That leaves 22.4 GiB for the caches of whichever model writes; the size of a batch follows from the memory that
  the first 8 rows of a step needed (`japanese.batched`). 128 GiB because the load of the thinker alone peaked
  at 119.9 GiB of host memory in M0-12.
- No retries, no region, nothing non-preemptible, one attempt per run (marker `/runs/M1-02/<run id>/attempt`), an
  absolute deadline that is also the timeout of the function. The app has the tag `{"task": "M1-02"}`.

## Method

`docs/spec/03-data-pipeline.md` ("Text generation", "Scripts") is the contract; the reasons are in
`docs/decisions/0028-text-generation-job.md`. In short:

- A run draws its scripts first: for each a role (10), a topic (30, five for each of the six kinds of the plan), a
  register (3), 4 to 8 exchanges and the kind of each user utterance (45/25/15/15). All Japanese texts are in
  `src/saplex/datagen/prompts.py`.
- Then all scripts advance together, exchange by exchange: Gemma writes the user utterances of all scripts in
  batches, then the thinker writes the replies. An utterance that is not kept is written again, 5 times in all;
  a script without one ends unfinished and is not written.
- A user utterance is kept unless it is `cut` (no end of turn within 96 tokens), `empty` or has a character
  outside the allowed set (`characters`).
- A reply is sampled at temperature 0.7 and top-p 0.9 with no top-k, under the content mask, with at most 61 new
  tokens. Its saved IDs are the row before `<|im_end|>`. `accept_reply` (the eight reasons of spec 03) decides;
  the job stops if the tokenizer of the thinker decodes the saved IDs to another text than the saved one.
- For every utterance that is kept so far, the dictionary finds the numbers with their counters and the names;
  Gemma is asked without sampling how each is read, and the answer is checked by its form. An utterance whose
  answer cannot be used is not kept (`reading`).
- The acceptance rate of a role is kept / written, over every utterance that the model wrote for it, with those
  written again.
- Every call of `generate` has its own seed, `1000000 * seed + number of the call`, in `record.json`.

## Commands

In this order. The first two need no GPU. Every run is started from the checkout whose `locks/models.json` it
compares.

```
# 1. Gemma to the model volume (no GPU, 4 cores, 8 GiB; needs the secret `huggingface`)
modal run --detach scripts/fetch_models.py::fetch --full --minutes 120
# 2. the job with stand-ins for both models, on the real volume and lock (no GPU)
modal run scripts/generate_text.py::check
# 3. the volume against the lock, right before each GPU run (no GPU; decision 0009)
modal run scripts/fetch_models.py::verify --minutes 30
# 4. smoke run: 8 dialogues on the H200, deadline 15 minutes
modal run --detach scripts/generate_text.py::generate
# 5. the dry run: 50 dialogues, deadline 30 minutes (after 3 again)
modal run --detach scripts/generate_text.py::generate --full --minutes 30
```

| Step | Expected time | Expected cost | Upper bound | It worked if |
|---|---|---|---|---|
| 1 | 6 to 10 minutes: 62.6 GB at the 243 MB/s of the first download, and the eight repositories that are there are hashed again | $0.04 | $0.51 at the request price, $2.02 if the container uses 20 cores (M0-09) | status 0; the lock has 12 more records and none changed (below) |
| 2 | about 2 minutes (the same job took 73 s in the check below) | under $0.01 | $0.04 (10 minutes) | status 0 and three tables; every user utterance is `cut`, since a random model does not end its turn |
| 3 | about 4 minutes (154 s for 110 GB in M0-09, now 173 GB) | under $0.01 | $0.03 (30 minutes, 1 core) | status 0 and no line |
| 4 | 4 to 7 minutes | $0.45 to $0.75 | **$1.60** | status 0; the section "Smoke run" is written; see below |
| 5 | 8 to 15 minutes | $0.85 to $1.60 | **$3.20** | status 0; the section "Results" is written |

The expected times of 4 and 5 are estimates without a measurement of Gemma in plain `transformers`: two loads of
about 35 to 60 s each (the thinker took 33 to 34 s in M0-12), then about 10 calls of `generate` per exchange (two
models, readings, utterances written again) at 2 to 4 s each, for 8 exchanges. The time grows with the number of
calls more than with the number of dialogues, so the smoke run is not much shorter than the dry run. The upper
bounds are exact: the deadline is the timeout of the function, and the limits of cores and memory are the
request. The smoke run prints its own extrapolation for 50 dialogues (seconds per started dialogue, which
overstates a run with larger batches).

**The lock after step 1.** `locks/models.json` must gain exactly the 12 records of
`huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475/` and change
none of the 95 that are there (as text, the diff also puts a comma behind the record that was the last one). This
prints `95 kept, 12 added, 62578686256 bytes` or fails:

```
python - <<'EOF'
import json, subprocess
old = json.loads(subprocess.run(["git", "show", "HEAD:locks/models.json"], capture_output=True, text=True, check=True).stdout)
new = json.load(open("locks/models.json"))
added = sorted(set(new) - set(old))
gemma = "huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475/"
assert all(new.get(name) == found for name, found in old.items()) and all(name.startswith(gemma) for name in added)
assert len(added) == 12, added
print(len(old), "kept,", len(added), "added,", sum(new[name]["size"] for name in added), "bytes")
EOF
```

The fetch also rewrites the table of `docs/reports/M0-09-models.md` (nine rows, each with the day of this fetch as
its Checked date). Its app carries the tag of M0-09, so its cost is booked to M1-02 by its time, not by its tag.
`make check` must stay green with the new lock and table.

**What the smoke run has to show** before the dry run is started:

- the two lines `the thinker is loaded` and `the simulator is loaded` (both load reports were checked) and a
  simulator that holds about 58 GiB of GPU memory;
- finished dialogues, and two of them printed as the models wrote them, then the first 20 utterances that were not
  kept with their reasons;
- in the tables: tokens a second of each step, the largest GPU peak (below 139.8 GiB with room), the host memory
  (below 128 GiB), the acceptance rates, the share of `reading` (if Gemma does not answer in the asked form,
  nearly every utterance with a number or a name is lost there);
- the extrapolation for 50 dialogues below the $3.20 of the dry run's deadline.

After a GPU run: the billed amount goes to `costs.md` (`modal billing report --for today --resolution h
--show-resources --tag-names task --json`, tag `{"task": "M1-02"}`).

## Checks without a GPU

- `make check`: the filter on 30 fixed replies; the readings on fixed sentences with typed answers; the prompts
  (no text shows a character that an utterance may not have); the dialogue loop with typed model output and two
  small tokenizers, where the saved IDs of every reply spell its text and an earlier reply enters the next prompt
  as its IDs; the files of a run; the tables of this report.
- On the machine of the coding agent (macOS, Python 3.12.8, torch 2.8.0, transformers 5.12.1, no GPU), with the
  real tokenizer files of both models at the pinned revisions and small random models: the job ran three times,
  (a) as it is, (b) with typed texts in place of what the random Gemma wrote, (c) with typed texts for both
  models. (c) finished 4 of 4 dialogues and wrote their files; the prompt of Gemma's real chat template ends with
  the empty thought block and has one `<bos>`; the prompt of the thinker built from IDs equals the tokenization
  of the whole prompt (the job checks both at every start).
- On Modal, one run of a scratch script without a GPU (4 cores, 8 GiB, timeout 600 s, 2026-12-04 05:24 UTC):
  the same three variants with 12 dialogues in the image of `scripts/generate_text.py`. The files of the thinker
  came from the model volume and were compared with the committed lock. Gemma's five small files (tokenizer,
  configuration, chat template) came from the machine of the coding agent, because Gemma is not on the volume.
  The command took 126 s; the three jobs took 73 s, 42 s and 4 s; the host memory peaked at 6.6 GiB.

  | Variant | User utterances written, kept | Replies written, kept | Dialogues finished | Calls of `generate` |
  |---|---|---|---|---|
  | (a) random models | 60, 0 (all `cut`) | 0, 0 | 0 of 12 | 10 |
  | (b) typed user texts, random thinker | 16, 12 | 60, 0 (all `tokens`) | 0 of 12 | 16 |
  | (c) typed texts for both | 100, 72 | 74, 72 | 12 of 12 | 71 |

  (a) is what step 2 runs. (b) shows the sampling of the thinker under the mask with prompts of IDs: 60 rows of
  61 tokens, none of them a special token. (c) shows the readings (208 spans), the filter and the files
  with the real tokenizers. The scripts of (b) and (c) are not in the repository: they replace `generate` by
  typed texts.

- On Modal, the committed `modal run scripts/generate_text.py::check` once before step 1 (2026-12-04 05:35 UTC,
  15 s for the command, status 1). Modal accepted the app with its H200 function, which was not started. The job
  compared the small files of the thinker with the lock and then stopped as it has to while Gemma is not there:
  `RuntimeError: /root/locks/models.json has no record below
  huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475`. Step 2 ends
  like this if it is run before step 1.
- `modal app list` after the two runs: every app stopped, no task.

These checks could not show: the load of Gemma's weights and its report; both models on one GPU and the memory of
the host during the second load; the speed of either model in this job; anything about what the real models
write.

## Smoke run

Not run yet.

## Results

Not run yet.

## Nobody read the Japanese

No native speaker read the prompts, and no model output exists yet. What a program checks: the characters of
every utterance, the eight rules of the reply filter, the form of a reading (kana only, a plausible length, one
for every number with its counter and every name that the dictionary finds). What no program checks, and what
the reading backlog is:

| What to read | Where | Why |
|---|---|---|
| The texts shown to Gemma: 30 topics, 10 roles, 3 registers, the four kinds, the system message, the request for readings | `src/saplex/datagen/prompts.py` | written by the coding agent; unnatural or unclear Japanese here shapes every user utterance |
| The dialogues of a run: do the users speak like people, does an utterance have the kind it was asked for (does `trailing` trail off), are the replies natural and in the persona | `modal volume get saplex-runs M1-02/<run id> <dir>`, then the command below | the filters count characters and sentences, not sense or naturalness |
| The readings of numbers, dates and names, first the rows with `"agree": false` | `<dir>/<run id>/readings.jsonl` | a wrong reading passes if it is kana of a plausible length; the dictionary is wrong on many of these, so a disagreement is no error by itself |
| The readings outside the spans (the dictionary's, for example 何か as ナンカ) | the second line of each utterance in the command below | nothing compares them with anything |
| The utterances that were not kept, with their reasons | `"rejects"` in `<dir>/<run id>/record.json` | to see whether a rule throws good utterances away |

```
python - <<'EOF'
import json, pathlib
for path in sorted(pathlib.Path("<dir>/<run id>/scripts").glob("*.jsonl")):
    print("---", path.stem)
    for line in path.read_text(encoding="utf-8").splitlines():
        turn = json.loads(line)
        print(f"{turn['role']} [{turn['kind']}]: {turn['display']}\n    {turn['reading']}")
EOF
```

## What this changes in the specs

- Spec 03 has the section "Scripts": the script family id, the fields of an `Utterance` before the synthesis, the
  sampling of both models, the readings, the seeds and the files of a run; and the table of the filter's reasons.
- Spec 01: the modules `prompts`, `readings` and `textgen` of `saplex.datagen`, and that `textgen` imports
  `saplex.cloud`. `saplex.cloud.japanese` lets its loader, `generate` and `batched` serve a second model.
- `design-plan.md` section 5.2 names what was decided for this job.
- Gemma 4 31B is on the pinned list of the model volume.

## What remains unknown

- Everything a GPU run measures: the acceptance rates, the speed, the memory. In particular whether the second
  load fits into 128 GiB of host memory with limits equal to the request, and whether 22.4 GiB are enough for the
  caches with batches of up to 32 rows (the batch size follows from the first 8 rows, at 80% of what is free).
- Whether Gemma answers the request for readings in the asked form, and how often its readings are right.
- Whether Gemma follows the system message (kanji numerals, no letters) often enough, and whether it writes the
  kind that it is asked for. `kind` records the request.
- How strict `duplicate` is in practice: a short reply such as どういたしまして。 can be kept once per run.
- A run that passes its deadline keeps nothing: the files are written once, at the end.
- No row of the rights register is written for a script. A dry run is no asset of the corpus; the first run
  whose scripts are synthesized needs one.
- The 500 topics of the plan and the second LLM for 30% of the user side are not written.
