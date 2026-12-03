# M0-13 Talker weight transplant: key audit, speed and memory of candidate D

## Purpose

Load LLM-jp-Moshi-v1 into each of the four talker candidates of spec 05 and account for every key of the model
and of the checkpoint. Then measure the frame time and the GPU memory of the untrained candidate D on an H200,
alone and next to a stand-in for the thinker, before any training money goes into it.

State of this report: the key tables are final. The table under "Speed and memory" is empty until the two GPU
runs under "Commands" have been made.

## Environment

- Checkpoint: `llm-jp/llm-jp-moshi-v1` at `1b5ccfae9cb4f9e981af7538c55671175236af40`, file `model.safetensors`,
  15,375,500,136 bytes: 355 tensors, all bf16, 7,687,729,152 values.
- Qwen table: `thinker.model.embed_tokens.weight` in `model-00001-of-00015.safetensors` (4,997,899,632 bytes) of
  `Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`. Only this tensor is read.
- Both files lie on the volume `saplex-models` and are pinned by their SHA-256 in `locks/models.json`. A job
  mounts the volume read-only with `HF_HOME=/models/huggingface` and `HF_HUB_OFFLINE=1`.
- Image of `scripts/measure_talker.py`: Debian slim, Python 3.12, `torch==2.8.0`, `moshi==0.2.13` (the extra
  `moshi` of `pyproject.toml`). A container of it reports Python 3.12.16, torch `2.8.0+cu128` (built for CUDA
  12.8), moshi 0.2.13 and safetensors 0.7.0. Modal client 1.7.0.
- Key audit: a container with 2 cores, 8 GiB and no GPU.
- Measurement: one H200 with 8 cores and 64 GiB of host memory, $5.88 an hour (`locks/prices.json`). No region,
  no retries, nothing non-preemptible.
- Volume `saplex-runs`, mounted at `/runs`: the attempt marker `/runs/M0-13/<run id>/attempt` and the result
  `/runs/M0-13/<run id>/result.json` of a measurement.

## Method

### Key audit

- `saplex.model.talker_keys.classify` turns the names and shapes of the checkpoint into a `KeyReport`: one entry
  for every key of the candidate and for every key of the checkpoint, each with one of four classes. It is plain
  Python, has one rule for each kind of key and raises for a key that no rule explains.

  | Class | Meaning |
  |---|---|
  | copied | The key of the model holds the values of the named key of the checkpoint, or of the named rows of it |
  | new | The model has the key and the checkpoint has nothing for it |
  | zero | The model has the key and holds zeros in the place of the values of the checkpoint; it is frozen |
  | discarded | The key of the checkpoint goes to no key of the model |

- `saplex.model.talker_build.build_talker(candidate, cfg)` builds moshi's `LMModel` with the temporal layers the
  candidate keeps, puts `TextEmb` in the place of both text embeddings, wraps the attention projections of the
  temporal layers in moshi's LoRA layers for candidate D and sets every `lora_B` to zero (moshi leaves it
  random), then loads with `load_state_dict(strict=False, assign=True)`. It raises unless the keys reported as
  missing are exactly the keys of the class "new" and no key is unexpected; torch itself raises on a shape
  mismatch, and the shapes of the new keys are compared with the report. Last, only the keys the report calls
  trained keep `requires_grad`.
- No loader of moshi is used: `loaders.get_moshi_lm` loads strictly and so fails for a model with fewer layers.
  The file has the attention weights of the depth transformer as one tensor for all 8 codebooks, and moshi
  0.2.13 has one layer for each codebook, so those two tensors are cut into 8 blocks of rows.
- The model is built with moshi's default settings (`loaders._lm_kwargs`). The settings file of the checkpoint,
  `moshi_lm_kwargs.json`, holds the same keys and values and one more key, `depformer_causal`, which moshi's
  loader drops (compared on a downloaded copy of 980 bytes that has the SHA-256 `locks/models.json` records for
  the file).
- The tests marked `moshi` build all four candidates from a tiny random checkpoint in the layout of the file.
  One of them compares candidate D, fed no text and no user audio, with the model that moshi's own loader builds
  from the same file: the hidden states, the text logits and the logits of the 8 codebooks agree.
- The tables below were written by `modal run scripts/measure_talker.py::keys`. Its job checks the two files
  against `locks/models.json` and builds all four candidates from them on the device `meta`, so the names and
  shapes of the real file meet the classes of moshi 0.2.13 and no weight stays in memory. The same command
  writes `tests/fixtures/llm_jp_moshi_v1_keys.json`, on which the tests of the classification run in CI.
- In a table, keys that differ only in their indices share a row: `{0..7}` is 0 to 7, `{0,4..28}` is 0, 4, 8
  and so on to 28. "Values" counts the values of all keys of the row.

What the tables show and the specs did not say (now in spec 05):

- `text_linear.weight` is copied and frozen. `LMModel` always creates and evaluates this text head; the loss of
  the talker does not use it. The model keeps `text_card` 32,000, so moshi's text start token 32,000 reads row
  32,000 of the Qwen table.
- The Qwen table is in the model under two keys, `text_emb.table` and `depformer_text_emb.table`, which are one
  tensor in memory (0.62 GB in bf16). It is a buffer, so no optimizer that is given the parameters holds it. The
  tables count its values under both keys.
- The rows of the 17 control tokens (ids 151,676 to 151,692) are a parameter of their own in each text input,
  `control`, which starts as a copy of those rows of the table.
- The two original text embeddings are discarded from the model. The initialization of the projections in M1
  (spec 05, "Projection init") reads them from the file.
- Candidate B keeps the layers 0, 4, ..., 28 of the checkpoint as its layers 0 to 7.
- Candidate D has LoRA of rank 16 with moshi's scaling 2.0 on the two attention projections of each of the 32
  temporal layers: 64 wrapped layers, 12,582,912 trained values. The depth transformer and the feed-forward
  layers have none.
- `emb.8` to `emb.15`, the embeddings of the user's audio, are zero and frozen in every candidate. A token id
  of -1 would be enough to give a zero vector, but in its first frames moshi feeds the start token 2048 to every
  audio stream, and that row must be zero as well.

### Values on the real files

The tables come from names and shapes. One CPU run (8 cores, 48 GiB, no GPU, 67 s in the function) checked the
values. In the image above it built candidate D on the CPU from the real files (16.6 s after 26.3 s of `verify`),
loaded the same checkpoint with moshi's own strict loader and compared the two. The script below was run once and
is kept in this report only (here in the line breaks of `ruff format`). Saved as a file outside the repository, it
ran from the repository root, with the extra `cloud` installed, as

```
modal run <folder of the file>/probe_real_cpu.py
```

and printed the numbers of the table that follows it (84 s for the command, 67.3 s in the function).

```python
"""One-off probe outside the repository, no GPU, one function run of at most 10 minutes.

In the image of scripts/measure_talker.py: which torch build is installed; candidate D built from the real files on the
CPU; every copied tensor compared with the model that moshi's own strict loader builds from the same file; if the CPU
is fast enough, one frame through both models with no text and no user audio.
"""

import json
import tempfile
import time
from pathlib import Path

import modal

from saplex import locks
from saplex.cloud import volume

ROOT = Path.cwd()
LOCK = ROOT / "locks" / "models.json"
MOSHI = ("llm-jp/llm-jp-moshi-v1", "model.safetensors")
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")
CONTROL = range(151676, 151693)

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "moshi==0.2.13")
    .env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("saplex")
    .add_local_file(LOCK, "/root/locks/models.json")
)
app = modal.App("saplex-probe-m0-13", image=image, tags={"task": "M0-13"})


@app.function(cpu=8, memory=49152, retries=0, timeout=600, volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs})
def probe(run_id: str, deadline: float) -> dict:
    import os
    import platform

    import moshi
    import safetensors
    import torch
    from moshi.models import loaders

    from saplex.model.talker_build import build_talker

    started = time.time()
    out = {}

    def say(key, value):
        out[key] = value
        print(f"[{time.time() - started:6.1f} s] {key}: {value}", flush=True)

    volume.claim(Path(volume.RUNS_MOUNT, "M0-13", "probe", run_id, "attempt"), runs.commit)  # no second start
    volume.check_deadline(deadline)
    say("python", platform.python_version())
    say("torch", torch.__version__)
    say("torch.version.cuda", torch.version.cuda)
    say("torch.backends.cuda.is_built", torch.backends.cuda.is_built())
    say("torch.cuda.is_available", torch.cuda.is_available())
    say("moshi", moshi.__version__)
    say("safetensors", safetensors.__version__)
    say("cpu_count / torch threads", (os.cpu_count(), torch.get_num_threads()))
    flags = next((line for line in open("/proc/cpuinfo") if line.startswith("flags")), "")
    say("avx512_bf16", "avx512_bf16" in flags)

    files = [
        Path(volume.HF_HOME, "hub", "models--" + repo.replace("/", "--"), "snapshots", volume.MODELS[repo], name)
        for repo, name in (MOSHI, QWEN)
    ]
    lock = json.loads(Path("/root/locks/models.json").read_text(encoding="utf-8"))
    mine = Path(tempfile.mkdtemp(), "models.json")
    mine.write_text(json.dumps({key: lock[key] for key in (str(f.relative_to(volume.MOUNT)) for f in files)}))
    begun = time.time()
    say("verify problems", locks.verify({mine: volume.MOUNT}))
    say("verify seconds", round(time.time() - begun, 1))

    cfg = {"moshi": files[0], "qwen": files[1], "lm": {}, "control": CONTROL, "device": "cpu"}
    begun = time.time()
    lm, report = build_talker("D", cfg)
    say("build D on cpu seconds", round(time.time() - begun, 1))
    say("dtype / device", (str(lm.dtype), str(lm.device)))
    say("keys of the model", len(lm.state_dict()))
    parameters = dict(lm.named_parameters())
    say("parameters / values", (len(parameters), sum(p.numel() for p in parameters.values())))
    trained = {name for name, p in parameters.items() if p.requires_grad}
    say("trained tensors / values", (len(trained), sum(parameters[name].numel() for name in trained)))
    say("trained are what the report says", trained == {key.name for key in report if key.trained})
    say("table is one tensor", lm.text_emb.table is lm.depformer_text_emb.table)
    say("table shape / dtype", (tuple(lm.text_emb.table.shape), str(lm.text_emb.table.dtype)))
    say("user embeddings zero", all(not lm.emb[i].weight.any() for i in range(8, 16)))
    say("lora_B zero", all(not p.any() for name, p in parameters.items() if "lora_B" in name))
    say("control rows equal the rows of the table", torch.equal(lm.text_emb.control, lm.text_emb.table[151676:151693]))
    say("control rows abs mean", lm.text_emb.control.float().abs().mean().item())
    say("table abs mean", lm.text_emb.table[:1000].float().abs().mean().item())

    volume.check_deadline(deadline)
    begun = time.time()
    reference = loaders.get_moshi_lm(files[0], device="cpu")
    say("moshi's own loader seconds", round(time.time() - begun, 1))
    theirs, ours = reference.state_dict(), lm.state_dict()
    say("keys of moshi's model", len(theirs))
    begun = time.time()
    copied = [key for key in report if key.kind == "copied"]
    differ = [key.name for key in copied if not torch.equal(ours[key.name], theirs[key.name.replace("frozen_W.", "")])]
    say("copied keys compared / differing", (len(copied), differ[:5]))
    say("values compared", sum(ours[key.name].numel() for key in copied))
    say("compare seconds", round(time.time() - begun, 1))
    say("user embeddings of the file are not zero", all(theirs[f"emb.{i}.weight"].any().item() for i in range(8, 16)))

    # One frame, if the CPU does bf16 fast enough: 92 M products of the kind a frame has about 7.2 G of.
    lm.eval()
    weight = parameters["transformer.layers.0.gating.linear_in.weight"]
    x = torch.randn(1, 4096, dtype=weight.dtype)
    begun = time.time()
    with torch.no_grad():
        torch.nn.functional.linear(x, weight)
    unit = time.time() - begun
    estimate = unit * 7.2e9 / weight.numel()
    say("one linear of 92 M values, seconds", round(unit, 3))
    say("estimated seconds per frame per model", round(estimate, 1))
    left = deadline - time.time()
    if 2 * estimate < left - 120:
        codes = torch.randint(2048, (1, 17, 1), generator=torch.Generator().manual_seed(0))
        codes[:, 0] = -1
        codes[:, 9:] = -1
        found = []
        with torch.no_grad():
            for name, model in (("candidate D", lm), ("moshi's loader", reference)):
                begun = time.time()
                hidden, text = model.forward_text(codes)
                audio = model.forward_depformer_training(codes, hidden)
                say(f"one frame of {name}, seconds", round(time.time() - begun, 1))
                found.append((hidden.float(), text.float(), audio.float()))
        for what, a, b in zip(("hidden", "text logits", "audio logits"), *found, strict=True):
            say(
                f"{what}: finite / abs mean / max abs difference",
                (torch.isfinite(a).all().item(), a.abs().mean().item(), (a - b).abs().max().item()),
            )
        codes[:, 0] = 151676
        with torch.no_grad():
            hidden, _ = lm.forward_text(codes)
        say(
            "frame with PAD as text: finite / abs mean",
            (torch.isfinite(hidden.float()).all().item(), hidden.float().abs().mean().item()),
        )
    else:
        say("frames skipped, seconds left", round(left))
    say("job seconds", round(time.time() - started, 1))
    return out


@app.local_entrypoint()
def main():
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    result = probe.remote(run_id, time.time() + 540)
    print(json.dumps(result, indent=1, default=str))
```

| Checked | Found |
|---|---|
| Keys | 571 in D, 439 in moshi's model |
| Copied keys of D against moshi's model | 429 keys with 7,456,742,400 values, none differs |
| `emb.8` to `emb.15` | zero in D; not zero in the file |
| Parameters of D | 569 tensors with 7,547,022,336 values in bf16; 132 of them with 23,138,304 values take a gradient, and they are the ones the table calls trained |
| Qwen table | `[152064, 2048]` in bf16, one tensor under both keys; the control rows equal its rows 151,676 to 151,692 (mean absolute value 0.0057) |
| `lora_B` | zero in all 64 wrapped layers |
| One frame with no text, no user audio and random agent codes, through `forward_text` and `forward_depformer_training` of both models | hidden states, text logits and the logits of the 8 codebooks are finite and equal in every value |
| One frame of D with PAD (151,676) as text | finite |

The first frame of the process took 18.5 s on the CPU and the next two 0.5 s and 0.3 s. moshi wraps three
functions of a frame (`apply_rope`, `gating_forward_kernel`, `_rms_norm`) in `torch.compile`, which runs at their
first call (a tiny model on a laptop: 1.3 s for the first frame, 0.01 s with `NO_TORCH_COMPILE=1`). Inside its
transformer layers moshi compiles only on a GPU, so the GPU job compiles more than this run did; that time falls
into the warm-up frames of the first row and into the time of the job.

### Speed and memory

- The job builds candidate D on the GPU in bf16, as untrained as `build_talker` returns it, and steps it with
  moshi's `LMGen` (CUDA graphs, as in moshi's server): one conversation, batch 1. In every frame the text token is
  forced to PAD (151,676), the user codes are 0, and the 8 audio codes are sampled with moshi's defaults
  (temperature 0.8, top-k 250, the values of spec 05).
- The frame time is the wall time of one `LMGen.step`, read after `torch.cuda.synchronize()` on both sides. The
  first 4 frames of a row are not counted (the warm-up of moshi's server; moshi captures its CUDA graphs in the
  second). The table gives nearest-rank quantiles, as spec 06 asks, and the maximum.
- Memory is read at the end of a row after `torch.cuda.reset_peak_memory_stats()` at its start: the peak of the
  tensors PyTorch allocated, the peak it reserved, and what is in use on the device (`torch.cuda.mem_get_info`),
  which also counts the CUDA context and the graphs.
- Three rows: D with the LoRA layers as they are trained (two more small products in each wrapped layer); D with
  LoRA merged into the frozen weights (`replace_lora_with_linear`), as it would be served; the merged D next to
  the stand-in for the thinker.
- The Mimi codec is not loaded and not part of any number.

The stand-in for the thinker. The task asks for D "next to the thinker stub", and neither spec 05 nor the design
plan defines one; M0-10, which runs the authors' engine, has no numbers yet. The stand-in is
`saplex.model.talker_bench.ThinkerStub`, and it is no model:

- It holds tensors of zeros in bf16 with the shapes of the thinker's text decoder as the `config.json` of the
  pinned revision states them: 48 layers of width 2048, each with the attention projections (32 heads of 128, 4
  key and value heads), the router and 128 experts of inner width 768; and the LM head of 152,064 rows. That is
  60.4 GB. It has a ring of 3,000 keys and values per layer (0.3 GB). One more block fills it up to 112 GiB.
- 112 GiB is the larger reading of the peak of 112 GB that the authors measured for their whole demo on an H200
  (spec 00, "Reference serving"); the design plan adds the 16 GB of D to that number (section 4.5, point 6). If
  the third row runs, D fits next to a thinker of that size.
- Once per frame, before the talker's step, it takes one vector through all 48 layers: attention over the whole
  ring, the router, 8 experts drawn at random, then the LM head. It has no norms, no positions, no audio encoder
  and no sampling. Its step time is reported, and it says little about the thinker's; the row shows what a
  talker step takes when the GPU is nearly full and has just done other work.
- If the stand-in does not fit, the row holds the error text and the first two rows stand.

## Commands

All three run from the repository root with the extra `cloud` installed and a Modal token of the workspace.
`--minutes` is both the absolute deadline, counted from the start of the command, and the timeout of the function:
`with_options(timeout=...)` replaces the 600 s of the decorator in both directions (a probe with a function that
sleeps 70 s: with 30 s in the decorator and 120 s in `with_options` it succeeded after 70.5 s, with 120 s and 30 s
it ended as `timeout` after 30.0 s). M0-09 had left that open.

```
modal run scripts/measure_talker.py::keys                                          # no GPU: fixture and key tables
modal run --detach scripts/measure_talker.py::measure                              # smoke run: 100 frames, 10 minutes
modal run --detach scripts/measure_talker.py::measure --frames 3000 --minutes 25   # the measurement
```

| Run | Expected | Cost at $5.88 an hour | Upper bound at the timeout |
|---|---|---|---|
| Smoke run, 100 frames in each row | 3 to 5 minutes | $0.30 to $0.50 | 10 minutes, $0.98 |
| Measurement, 3,000 frames in each row | 9 to 19 minutes | $0.90 to $1.90 | 25 minutes, $2.45 |

- The estimates are sums of what is known and what is guessed: `verify` 26 s and the read of the checkpoint 17 s
  (both measured on a CPU); then, guessed, up to 2 minutes for the copy to the GPU, the `torch.compile` of moshi's
  functions and the CUDA graphs, and 40 to 100 ms for a frame with its stand-in. The smoke run replaces the guesses.
- The bounds leave out the start of the container before the function runs, which is billed as well. Both
  bounds together are $3.43 of the 5 USD planned in `costs.md`.
- A run succeeded if the command ends with status 0 and prints the table with three rows of numbers, followed by
  one line such as `132 s in the job, $0.21 at $5.88 an hour: ... A run of N frames takes about 121 + 0.111 N
  seconds in the job.` The same table is then in this file under "Speed and memory". A row that shows an error
  text in the place of its numbers ran out of GPU memory.
- The last line of the smoke run gives the duration of the measurement: put 3000 for N. If that is more than 20
  minutes, lower `--frames`; `--minutes` stays at 25.
- A run is attempted once: the job writes `/runs/M0-13/<run id>/attempt` first and does not start a second time.
  It writes `result.json` next to it after each row, so a run that was cut off keeps the rows it finished:
  `modal volume get saplex-runs M0-13/<run id>/result.json -`.
- The key audit costs under $0.01: about one minute of 2 cores and 8 GiB (three runs: 79 s, 57 s and 51 s for
  the command, 63 s in the function of the first, $0.003). It succeeded if it ends with status 0 and
  `git status --short` shows no change: the fixture and the tables below are what the volume gives.

## Key tables

The Qwen table `thinker.model.embed_tokens.weight` has the shape `[152064, 2048]`. The SHA-256 of its bytes in the file is
`501726bb5f2d2764e003e7ee676f22532ce910a122b0fe8c42ef83ca6651c7dd`.

### Candidate A

The model has 299 keys: 285 copied, 6 new, 8 zero. 146 keys of the checkpoint are discarded.

| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |
|---|---|---|---|---|---|---|
| `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | `[5632, 1024]` | 276,824,064 |
| `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | `[1024, 2816]` | 138,412,032 |
| `depformer.layers.{0..5}.norm1.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm1.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.norm2.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm2.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.self_attn.in_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.in_proj_weight`, 3072 rows each | `[3072, 1024]` | 150,994,944 |
| `depformer.layers.{0..5}.self_attn.out_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.out_proj.weight`, 1024 rows each | `[1024, 1024]` | 50,331,648 |
| `depformer_emb.{0..6}.weight` | 7 | copied | yes | `depformer_emb.{0..6}.weight` | `[2049, 1024]` | 14,687,232 |
| `depformer_in.{0..7}.weight` | 8 | copied | yes | `depformer_in.{0..7}.weight` | `[1024, 4096]` | 33,554,432 |
| - | 1 | discarded | no | `depformer_text_emb.weight` | `[32001, 1024]` | 32,769,024 |
| `depformer_text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `depformer_text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `depformer_text_emb.proj.weight` | 1 | new | yes | - | `[1024, 2048]` | 2,097,152 |
| `emb.{0..7}.weight` | 8 | copied | yes | `emb.{0..7}.weight` | `[2049, 4096]` | 67,141,632 |
| `emb.{8..15}.weight` | 8 | zero | no | `emb.{8..15}.weight` | `[2049, 4096]` | 67,141,632 |
| `linears.{0..7}.weight` | 8 | copied | yes | `linears.{0..7}.weight` | `[2048, 1024]` | 16,777,216 |
| `out_norm.alpha` | 1 | copied | yes | `out_norm.alpha` | `[1, 1, 4096]` | 4,096 |
| - | 1 | discarded | no | `text_emb.weight` | `[32001, 4096]` | 131,076,096 |
| `text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `text_emb.proj.weight` | 1 | new | yes | - | `[4096, 2048]` | 8,388,608 |
| `text_linear.weight` | 1 | copied | no | `text_linear.weight` | `[32000, 4096]` | 131,072,000 |
| `transformer.layers.{0..7}.gating.linear_in.weight` | 8 | copied | yes | `transformer.layers.{0..7}.gating.linear_in.weight` | `[22528, 4096]` | 738,197,504 |
| `transformer.layers.{0..7}.gating.linear_out.weight` | 8 | copied | yes | `transformer.layers.{0..7}.gating.linear_out.weight` | `[4096, 11264]` | 369,098,752 |
| `transformer.layers.{0..7}.norm1.alpha` | 8 | copied | yes | `transformer.layers.{0..7}.norm1.alpha` | `[1, 1, 4096]` | 32,768 |
| `transformer.layers.{0..7}.norm2.alpha` | 8 | copied | yes | `transformer.layers.{0..7}.norm2.alpha` | `[1, 1, 4096]` | 32,768 |
| `transformer.layers.{0..7}.self_attn.in_projs.0.weight` | 8 | copied | yes | `transformer.layers.{0..7}.self_attn.in_proj_weight` | `[12288, 4096]` | 402,653,184 |
| `transformer.layers.{0..7}.self_attn.out_projs.0.weight` | 8 | copied | yes | `transformer.layers.{0..7}.self_attn.out_proj.weight` | `[4096, 4096]` | 134,217,728 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.gating.linear_in.weight` | `[22528, 4096]` | 2,214,592,512 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.gating.linear_out.weight` | `[4096, 11264]` | 1,107,296,256 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.norm1.alpha` | `[1, 1, 4096]` | 98,304 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.norm2.alpha` | `[1, 1, 4096]` | 98,304 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.self_attn.in_proj_weight` | `[12288, 4096]` | 1,207,959,552 |
| - | 24 | discarded | no | `transformer.layers.{8..31}.self_attn.out_proj.weight` | `[4096, 4096]` | 402,653,184 |

### Candidate B

The model has 299 keys: 285 copied, 6 new, 8 zero. 146 keys of the checkpoint are discarded.

| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |
|---|---|---|---|---|---|---|
| `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | `[5632, 1024]` | 276,824,064 |
| `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | `[1024, 2816]` | 138,412,032 |
| `depformer.layers.{0..5}.norm1.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm1.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.norm2.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm2.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.self_attn.in_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.in_proj_weight`, 3072 rows each | `[3072, 1024]` | 150,994,944 |
| `depformer.layers.{0..5}.self_attn.out_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.out_proj.weight`, 1024 rows each | `[1024, 1024]` | 50,331,648 |
| `depformer_emb.{0..6}.weight` | 7 | copied | yes | `depformer_emb.{0..6}.weight` | `[2049, 1024]` | 14,687,232 |
| `depformer_in.{0..7}.weight` | 8 | copied | yes | `depformer_in.{0..7}.weight` | `[1024, 4096]` | 33,554,432 |
| - | 1 | discarded | no | `depformer_text_emb.weight` | `[32001, 1024]` | 32,769,024 |
| `depformer_text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `depformer_text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `depformer_text_emb.proj.weight` | 1 | new | yes | - | `[1024, 2048]` | 2,097,152 |
| `emb.{0..7}.weight` | 8 | copied | yes | `emb.{0..7}.weight` | `[2049, 4096]` | 67,141,632 |
| `emb.{8..15}.weight` | 8 | zero | no | `emb.{8..15}.weight` | `[2049, 4096]` | 67,141,632 |
| `linears.{0..7}.weight` | 8 | copied | yes | `linears.{0..7}.weight` | `[2048, 1024]` | 16,777,216 |
| `out_norm.alpha` | 1 | copied | yes | `out_norm.alpha` | `[1, 1, 4096]` | 4,096 |
| - | 1 | discarded | no | `text_emb.weight` | `[32001, 4096]` | 131,076,096 |
| `text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `text_emb.proj.weight` | 1 | new | yes | - | `[4096, 2048]` | 8,388,608 |
| `text_linear.weight` | 1 | copied | no | `text_linear.weight` | `[32000, 4096]` | 131,072,000 |
| `transformer.layers.{0..7}.gating.linear_in.weight` | 8 | copied | yes | `transformer.layers.{0,4..28}.gating.linear_in.weight` | `[22528, 4096]` | 738,197,504 |
| `transformer.layers.{0..7}.gating.linear_out.weight` | 8 | copied | yes | `transformer.layers.{0,4..28}.gating.linear_out.weight` | `[4096, 11264]` | 369,098,752 |
| `transformer.layers.{0..7}.norm1.alpha` | 8 | copied | yes | `transformer.layers.{0,4..28}.norm1.alpha` | `[1, 1, 4096]` | 32,768 |
| `transformer.layers.{0..7}.norm2.alpha` | 8 | copied | yes | `transformer.layers.{0,4..28}.norm2.alpha` | `[1, 1, 4096]` | 32,768 |
| `transformer.layers.{0..7}.self_attn.in_projs.0.weight` | 8 | copied | yes | `transformer.layers.{0,4..28}.self_attn.in_proj_weight` | `[12288, 4096]` | 402,653,184 |
| `transformer.layers.{0..7}.self_attn.out_projs.0.weight` | 8 | copied | yes | `transformer.layers.{0,4..28}.self_attn.out_proj.weight` | `[4096, 4096]` | 134,217,728 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.gating.linear_in.weight` | `[22528, 4096]` | 2,214,592,512 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.gating.linear_out.weight` | `[4096, 11264]` | 1,107,296,256 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.norm1.alpha` | `[1, 1, 4096]` | 98,304 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.norm2.alpha` | `[1, 1, 4096]` | 98,304 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.self_attn.in_proj_weight` | `[12288, 4096]` | 1,207,959,552 |
| - | 24 | discarded | no | `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.self_attn.out_proj.weight` | `[4096, 4096]` | 402,653,184 |

### Candidate C

The model has 347 keys: 333 copied, 6 new, 8 zero. 98 keys of the checkpoint are discarded.

| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |
|---|---|---|---|---|---|---|
| `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | `[5632, 1024]` | 276,824,064 |
| `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | 48 | copied | yes | `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | `[1024, 2816]` | 138,412,032 |
| `depformer.layers.{0..5}.norm1.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm1.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.norm2.alpha` | 6 | copied | yes | `depformer.layers.{0..5}.norm2.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.self_attn.in_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.in_proj_weight`, 3072 rows each | `[3072, 1024]` | 150,994,944 |
| `depformer.layers.{0..5}.self_attn.out_projs.{0..7}.weight` | 48 | copied | yes | `depformer.layers.{0..5}.self_attn.out_proj.weight`, 1024 rows each | `[1024, 1024]` | 50,331,648 |
| `depformer_emb.{0..6}.weight` | 7 | copied | yes | `depformer_emb.{0..6}.weight` | `[2049, 1024]` | 14,687,232 |
| `depformer_in.{0..7}.weight` | 8 | copied | yes | `depformer_in.{0..7}.weight` | `[1024, 4096]` | 33,554,432 |
| - | 1 | discarded | no | `depformer_text_emb.weight` | `[32001, 1024]` | 32,769,024 |
| `depformer_text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `depformer_text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `depformer_text_emb.proj.weight` | 1 | new | yes | - | `[1024, 2048]` | 2,097,152 |
| `emb.{0..7}.weight` | 8 | copied | yes | `emb.{0..7}.weight` | `[2049, 4096]` | 67,141,632 |
| `emb.{8..15}.weight` | 8 | zero | no | `emb.{8..15}.weight` | `[2049, 4096]` | 67,141,632 |
| `linears.{0..7}.weight` | 8 | copied | yes | `linears.{0..7}.weight` | `[2048, 1024]` | 16,777,216 |
| `out_norm.alpha` | 1 | copied | yes | `out_norm.alpha` | `[1, 1, 4096]` | 4,096 |
| - | 1 | discarded | no | `text_emb.weight` | `[32001, 4096]` | 131,076,096 |
| `text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `text_emb.proj.weight` | 1 | new | yes | - | `[4096, 2048]` | 8,388,608 |
| `text_linear.weight` | 1 | copied | no | `text_linear.weight` | `[32000, 4096]` | 131,072,000 |
| `transformer.layers.{0..15}.gating.linear_in.weight` | 16 | copied | yes | `transformer.layers.{0..15}.gating.linear_in.weight` | `[22528, 4096]` | 1,476,395,008 |
| `transformer.layers.{0..15}.gating.linear_out.weight` | 16 | copied | yes | `transformer.layers.{0..15}.gating.linear_out.weight` | `[4096, 11264]` | 738,197,504 |
| `transformer.layers.{0..15}.norm1.alpha` | 16 | copied | yes | `transformer.layers.{0..15}.norm1.alpha` | `[1, 1, 4096]` | 65,536 |
| `transformer.layers.{0..15}.norm2.alpha` | 16 | copied | yes | `transformer.layers.{0..15}.norm2.alpha` | `[1, 1, 4096]` | 65,536 |
| `transformer.layers.{0..15}.self_attn.in_projs.0.weight` | 16 | copied | yes | `transformer.layers.{0..15}.self_attn.in_proj_weight` | `[12288, 4096]` | 805,306,368 |
| `transformer.layers.{0..15}.self_attn.out_projs.0.weight` | 16 | copied | yes | `transformer.layers.{0..15}.self_attn.out_proj.weight` | `[4096, 4096]` | 268,435,456 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.gating.linear_in.weight` | `[22528, 4096]` | 1,476,395,008 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.gating.linear_out.weight` | `[4096, 11264]` | 738,197,504 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.norm1.alpha` | `[1, 1, 4096]` | 65,536 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.norm2.alpha` | `[1, 1, 4096]` | 65,536 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.self_attn.in_proj_weight` | `[12288, 4096]` | 805,306,368 |
| - | 16 | discarded | no | `transformer.layers.{16..31}.self_attn.out_proj.weight` | `[4096, 4096]` | 268,435,456 |

### Candidate D

The model has 571 keys: 429 copied, 134 new, 8 zero. 2 keys of the checkpoint are discarded.

| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |
|---|---|---|---|---|---|---|
| `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | 48 | copied | no | `depformer.layers.{0..5}.gating.{0..7}.linear_in.weight` | `[5632, 1024]` | 276,824,064 |
| `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | 48 | copied | no | `depformer.layers.{0..5}.gating.{0..7}.linear_out.weight` | `[1024, 2816]` | 138,412,032 |
| `depformer.layers.{0..5}.norm1.alpha` | 6 | copied | no | `depformer.layers.{0..5}.norm1.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.norm2.alpha` | 6 | copied | no | `depformer.layers.{0..5}.norm2.alpha` | `[1, 1, 1024]` | 6,144 |
| `depformer.layers.{0..5}.self_attn.in_projs.{0..7}.weight` | 48 | copied | no | `depformer.layers.{0..5}.self_attn.in_proj_weight`, 3072 rows each | `[3072, 1024]` | 150,994,944 |
| `depformer.layers.{0..5}.self_attn.out_projs.{0..7}.weight` | 48 | copied | no | `depformer.layers.{0..5}.self_attn.out_proj.weight`, 1024 rows each | `[1024, 1024]` | 50,331,648 |
| `depformer_emb.{0..6}.weight` | 7 | copied | no | `depformer_emb.{0..6}.weight` | `[2049, 1024]` | 14,687,232 |
| `depformer_in.{0..7}.weight` | 8 | copied | no | `depformer_in.{0..7}.weight` | `[1024, 4096]` | 33,554,432 |
| - | 1 | discarded | no | `depformer_text_emb.weight` | `[32001, 1024]` | 32,769,024 |
| `depformer_text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `depformer_text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `depformer_text_emb.proj.weight` | 1 | new | yes | - | `[1024, 2048]` | 2,097,152 |
| `emb.{0..7}.weight` | 8 | copied | no | `emb.{0..7}.weight` | `[2049, 4096]` | 67,141,632 |
| `emb.{8..15}.weight` | 8 | zero | no | `emb.{8..15}.weight` | `[2049, 4096]` | 67,141,632 |
| `linears.{0..7}.weight` | 8 | copied | no | `linears.{0..7}.weight` | `[2048, 1024]` | 16,777,216 |
| `out_norm.alpha` | 1 | copied | no | `out_norm.alpha` | `[1, 1, 4096]` | 4,096 |
| - | 1 | discarded | no | `text_emb.weight` | `[32001, 4096]` | 131,076,096 |
| `text_emb.table` | 1 | new | no | - | `[152064, 2048]` | 311,427,072 |
| `text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |
| `text_emb.proj.weight` | 1 | new | yes | - | `[4096, 2048]` | 8,388,608 |
| `text_linear.weight` | 1 | copied | no | `text_linear.weight` | `[32000, 4096]` | 131,072,000 |
| `transformer.layers.{0..31}.gating.linear_in.weight` | 32 | copied | no | `transformer.layers.{0..31}.gating.linear_in.weight` | `[22528, 4096]` | 2,952,790,016 |
| `transformer.layers.{0..31}.gating.linear_out.weight` | 32 | copied | no | `transformer.layers.{0..31}.gating.linear_out.weight` | `[4096, 11264]` | 1,476,395,008 |
| `transformer.layers.{0..31}.norm1.alpha` | 32 | copied | no | `transformer.layers.{0..31}.norm1.alpha` | `[1, 1, 4096]` | 131,072 |
| `transformer.layers.{0..31}.norm2.alpha` | 32 | copied | no | `transformer.layers.{0..31}.norm2.alpha` | `[1, 1, 4096]` | 131,072 |
| `transformer.layers.{0..31}.self_attn.in_projs.0.frozen_W.weight` | 32 | copied | no | `transformer.layers.{0..31}.self_attn.in_proj_weight` | `[12288, 4096]` | 1,610,612,736 |
| `transformer.layers.{0..31}.self_attn.in_projs.0.lora_A.weight` | 32 | new | yes | - | `[16, 4096]` | 2,097,152 |
| `transformer.layers.{0..31}.self_attn.in_projs.0.lora_B.weight` | 32 | new | yes | - | `[12288, 16]` | 6,291,456 |
| `transformer.layers.{0..31}.self_attn.out_projs.0.frozen_W.weight` | 32 | copied | no | `transformer.layers.{0..31}.self_attn.out_proj.weight` | `[4096, 4096]` | 536,870,912 |
| `transformer.layers.{0..31}.self_attn.out_projs.0.lora_A.weight` | 32 | new | yes | - | `[16, 4096]` | 2,097,152 |
| `transformer.layers.{0..31}.self_attn.out_projs.0.lora_B.weight` | 32 | new | yes | - | `[4096, 16]` | 2,097,152 |

## Speed and memory

No GPU run has been made yet.

| Measured | Talker step, ms (p50 / p90 / p99 / max) | Stand-in step, ms (p50 / p90 / p99 / max) | Peak allocated, GiB | Peak reserved, GiB | In use on the device, GiB |
|---|---|---|---|---|---|
| D alone, LoRA not merged | | | | | |
| D alone, LoRA merged | | | | | |
| D with LoRA merged, next to the stand-in for the thinker | | | | | |

## What this changes in the specs

- `docs/spec/05-talker.md` has the new section "Build and key audit" with what the audit had to decide: the
  layers of each candidate, the place and the size of the LoRA of D, the three keys of a text input, the text
  head, the zero embeddings, and what training may change.
- `docs/spec/04-thinker-training.md`: the token embedding has 152,064 rows, not 151,936. Lines 219, 584 and 1550
  of the design plan still carry the old number; its logit memory of 7.47 GB does not change.
- `docs/spec/01-architecture.md`: which modules of `saplex.model` import torch and moshi; the volume
  `saplex-runs`; a job may give `verify` the lock records of the files it reads.
- `docs/decisions/0005-torch-tests.md`: which tests of the talker run in CI and which need torch and moshi.

## What remains unknown

- The speed and the memory of D, until the GPU runs are made. No part of the measurement has run on a GPU: that
  `TextEmb` and the stand-in work there, inside moshi's CUDA graphs and with the functions that moshi compiles
  only on a GPU, is first seen in the smoke run.
- What the real thinker costs next to D: its memory with a filled cache and its step time (M0-10, M1).
- Whether a talker with these weights speaks after training. The audit shows that every weight is where the
  design wants it, not that the design works.
- Mimi's share of time and memory (M1b-02 measures the codec with the unmodified model).
