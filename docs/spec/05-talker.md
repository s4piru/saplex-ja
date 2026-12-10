# 05 Talker

A Moshi-style model that voices the thinker's fed stream. It never sees the user's audio (user stream
embeddings fixed at zero) [Paper].

| Item | Design |
|---|---|
| Base | LLM-jp-Moshi-v1 (Apache-2.0): temporal 32 layers x 4096, depth 6 layers x 1024, 8 codebooks |
| Candidates | D: all 32 layers frozen + rank-16 LoRA + text projections (tried first). A: first 8 layers, full fine-tune (the paper's shape). B: every 4th layer (0, 4, ..., 28). C: first 16 layers |
| Text input | Frozen copy of the Qwen embedding table (152,064 x 2048, hash pinned) + trained linear projections, one for temporal (2048 -> 4096) and one for depth (2048 -> 1024) ("Text input" below) |
| Control rows | The talker owns and trains its own rows for the 17 control tokens. It never depends on the thinker's `pin` (which does not exist when talker v0 is trained) |
| Projection init | Ridge least squares over tokens whose surface form matches exactly between the Qwen and LLM-jp-Moshi tokenizers; below 1,000 pairs use random init with matched output RMS; always run a projection-only warm-up [Ext] (`ridge_init` in "Text input", the phase `warmup` in "Training phases") |
| Input stream | The thinker's fed stream with pause -> PAD, after the Japanese canonicalizer (the hook `canon` in "Model") |
| Lead | `fed[t]` pairs with `codes[t]`. The lead is already in the stream (see 02). `text_lead_frames` is used only for the end flush of LEAD + 1 frames |
| Voice | 60-frame voice prompt + transcript, then 12 silent frames. Designed (synthetic) voices only |
| Sampling | coarse codebook temperature 0.8, top-k 250 |

Rules:

- **Key audit.** Classify every key of the modified model as copied, new, explicitly discarded or fixed at
  zero. Unexplained missing keys and shape mismatches must be zero (the upstream loader uses `strict=False`
  and does not check missing keys).
- **Optimizer audit.** The big embedding table must not be registered with the optimizer (upstream leaves it
  trainable by default). An optimizer is given the parameters that `trainable_parameters` names and no other
  ("Training phases").
- **Pulse test.** One word at tick 22 produces sound starting at logical frame 25, offline and streaming.
- **Canonicalizer.** Map tokens unseen in talker training to seen equivalents (punctuation variants, brackets
  to PAD). The token with which the mouth delegates (151657, `07-serving.md`, "The head") is PAD: its row is
  kept in the data file by hand, and the engine adds it to the table of a pack that was written before it.
  Refuse a mapping that changes the word or its pronunciation. `saplex.text.canon.build(tokens, counts,
  pad)` makes the table `data/talker_canon_ja.json` in the format of the authors' engine (mode `c1`) from how
  often the talker read each token in its training data (`train_talker.py::prepare`): a token never read becomes
  PAD if it is brackets or quotation marks alone, or the most read token with the same `fold` (the widths, a
  compatibility ideograph, the wave dashes, the ways to write an ellipsis); `checked` refuses any other mapping.
- **Coverage.** Dialogue agent audio plus 15,000 coverage sentences; keep a manifest of word, reading and
  context, and report measured coverage. The targets are tokens of the thinker
  (`docs/decisions/0037-coverage-targets.md`): every kanji of the first level of JIS X 0208 that is a token alone,
  and every token of several characters with a kanji that the dictionary knows as one word.
  `saplex.datagen.coverage` asks Gemma 4 31B for a sentence with two targets, in rounds that ask first for what the
  kept sentences hold least; a sentence passes the filter of a reply and holds one of its targets as a token.
  `manifest.jsonl` has a row for every target in a sentence (token, word and reading of the dictionary, the
  sentence); `coverage.render` counts the tokens that the sentences in the records hold once and three times.
- **Evaluation.** Kana CER via ASR round trip, plus recognition that outputs kana directly (kanji transcripts
  converted to kana can hide misreadings), plus listening for dates, counters and names. Also the frames from the
  first token of a turn to its first sound: the lead says 3, and the released English talker takes 6 (spec 02,
  "What the released model's streams show").
- **Order of experiments.** D first (isolates the text-input replacement), then A to C on the same data,
  vocabulary, voice and test set. Measure speed and peak memory of D next to the thinker before training it
  for long (M0-13 measured D alone and next to a stand-in of the thinker's size: "Speed and memory of
  candidate D" below). D was trained first without a measurement next to the real engine
  (`docs/decisions/0019-talker-d-memory.md`); M2-07 measured the pair ("Budgets next to the thinker").

Training (starting values): batch 4, cosine, 5% warm-up, 96 s crops; D: projections and control rows only for
500 to 1,000 steps at 2e-4, then LoRA 2e-5 and projections 1e-4; A to C: 1e-4. Talker v0 is D after 500 and
6,000 steps (`docs/decisions/0002-talker-candidate.md`). Listen to free-running
samples every 250 steps (teacher-forced loss misses collapse into silence). Loss: mean cross-entropy over the
8 codebooks, excluding the voice prompt, the spacer and audio before the first word.

## Build and key audit

`saplex.model.talker_build.build_talker(candidate, cfg) -> (model, KeyReport)` builds the `LMModel` of moshi 0.2.13
with the weights of LLM-jp-Moshi-v1 (`model.safetensors`: 355 tensors in bf16). `cfg` names the checkpoint, the
shard that holds the Qwen table, the ids of the control tokens and the device (see the docstring). `KeyReport` is a
list with one `Key` for every key of the model and for every key of the checkpoint: its class (copied, new,
discarded or zero), its shape, the key of the checkpoint it comes from with the rows it takes, and whether the main
phase of training changes it ("Training phases"). The classes come from `saplex.model.talker_keys.classify`, plain
Python over names and shapes that raises for a key no rule explains. `build_talker` loads with
`load_state_dict(strict=False, assign=True)` and raises unless the keys reported as missing are exactly the new ones
and no key is unexpected; a shape that differs raises as well. The tables for the real checkpoint are in
`docs/reports/M0-13-talker-keys.md`.

| Part | What a candidate holds |
|---|---|
| Temporal layers | A: layers 0 to 7 of the checkpoint. B: layers 0, 4, ..., 28 as its layers 0 to 7. C: layers 0 to 15. D: all 32. The other layers are discarded |
| Depth transformer, `emb.0` to `emb.7` (the agent's audio), output heads | Copied. The checkpoint has the attention weights of the depth transformer as one tensor for the 8 codebooks and moshi 0.2.13 has one layer per codebook, so each layer takes its block of rows |
| `emb.8` to `emb.15` (the user's audio) | Zero and frozen. The weights are zero, not only the input: in its first frames moshi feeds the start token 2048 to every audio stream |
| `text_emb`, `depformer_text_emb` | The two embeddings of the checkpoint are discarded (the projection init reads them from the file). Each text input (`TextEmb`, "Text input" below) has three keys instead: `table`, the Qwen table; `control`, the talker's own rows for the 17 control tokens, which start as a copy of those rows of the table; `proj.weight`, the projection |
| Qwen table | `thinker.model.embed_tokens.weight`, read alone from shard 1 of the pinned Qwen3-Omni revision; the shard is pinned in `locks/models.json` and the SHA-256 of the tensor is in the report. It is a buffer and no parameter, so no optimizer holds it. Its two keys (the plan's two copies) are one tensor in memory, because both are frozen |
| `text_linear` | Copied and frozen: the `LMModel` always evaluates this text head, and the talker's loss does not use it. `text_card` stays 32,000 as in the authors' config, so moshi's text start token reads row 32,000 of the Qwen table |
| LoRA (D only) | moshi's `LoRALinear` with rank 16 and scaling 2.0 (it adds `2.0 * B(A(x))` and does not divide by the rank) on the two attention projections of each temporal layer (the plan's "temporal attention layers", section 6.3): 64 wrapped layers, 12,582,912 values. `lora_B` starts at zero, so a wrapped layer computes what the layer of the checkpoint computes until it is trained |
| Trained (in the phase `main`) | A to C: everything except the Qwen table, `text_linear` and the user's audio embeddings. D: the LoRA matrices, the two projections and the control rows |

## Text input

`saplex.model.text_emb.TextEmb` is the module that `build_talker` puts in the place of both text embeddings. It reads
the row of a token in the frozen Qwen table, or the talker's own row if the token is one of the 17 control tokens, and
takes it through its projection. Moshi's id -1 ("no input") gives the zero vector.

`ridge_init(pairs)` in the same module gives the first weight of a projection. `pairs = (x, y)`: row i of `x` is the
row of a token in the Qwen table and row i of `y` the row of the same token in the embedding of LLM-jp-Moshi-v1 that
the projection replaces.

| Pairs | Weight `W` |
|---|---|
| 1,000 or more (`MIN_PAIRS`) | The ridge least-squares solution: the `W` with the smallest `|x W^T - y|^2 + k |W|^2`, where `k` is `RIDGE` = 1e-3 times the mean diagonal entry of `x^T x` (a starting value, untested). It is solved in float64 |
| 1 to 999 | Drawn from torch's default normal generator, then scaled so that the RMS of `x W^T` over the pairs is the RMS of `y` |
| None | `ValueError`: there is no RMS to match |

`saplex.model.talker.talker(candidate, cfg, pairs)` builds a candidate with `build_talker` and sets both projections
this way. Here `pairs` lists `(Qwen id, LLM-jp-Moshi id)` for the tokens whose surface form is the same in both
tokenizers; `x` holds their rows of the Qwen table and `y` their rows of `text_emb.weight` (for the temporal
transformer) or of `depformer_text_emb.weight` (for the depth transformer) in the checkpoint. The caller makes the
list from the two tokenizers; nothing in `saplex.model` reads a tokenizer.

## Model

`saplex.model.talker.forward(lm, fed, codes, canon=None) -> (logits, mask)` is the talker under teacher forcing, for
the loss of training. `fed` [B, T] is the thinker's fed stream and `codes` [B, 8, T] are the codes of the agent's
audio in the same frames, with no shift between them. It calls moshi's `LMModel` with 17 streams: the fed stream as
the text, the agent's codes, and zeros for the 8 streams of the user, whose embeddings are zero, so that no code there
changes anything. The delays between the codebooks are moshi's and stay inside the call: `logits` [B, 8, T, card] at
`[b, k, t]` predict `codes[b, k, t]`. The first codebook of frame t is predicted from the fed stream up to `fed[t]`;
moshi predicts the codebooks 1 to 7 of frame t one step later, so they read `fed[t + 1]` as well. `mask` [B, 8, T] is
False where there is nothing to predict: where a code is -1, and in the last frame of the codebooks 1 to 7, whose
logits are NaN there.

**Canonicalizer hook.** `canon` is a tensor of token ids with one entry for each row of the Qwen table: the talker
reads token `canon[i]` wherever the fed stream has token `i`. Without it the talker reads the fed stream as it is,
which is what talker v0 does; `evaluate` and the pack of the engine give talker v1 the table of M4-05. The hook only
applies a table; building one and refusing a mapping that changes the word or its pronunciation belong to its
builder. It acts on the fed stream and not inside `TextEmb`, which also reads moshi's own start token. A path that
feeds the talker frame by frame applies the same table to a fed token before it forces it. The fed stream has PAD
and EPAD in the place of the pause labels already (spec 02), so nothing here maps a pause.

**Free run.** `saplex.model.talker.speak(lm, fed, forced, canon=None, sample=True)` is the talker frame by frame,
as at run time: step t forces the text to `fed[t]` and returns the codes of frame t - 1, so it gives [8, T - 1] for
a stream of T frames. The first frames are not its own: their codes are `forced` [8, P], the voice prompt and the
silence after it. The rest is sampled as moshi samples (temperature 0.8, top-k 250), or the likeliest code is taken.
The pulse test trains a tiny model on single words and reads both paths: with one word at tick 22, `forward` and
`speak` put the first sound in frame 25.

## Training data

`saplex.train.talker_data` (numpy only) makes the examples. `example(record, prefix, start, spec)` gives `fed`
[T], `codes` [8, T] and `keep` [T] for the frames of a record from `start` on, 1,200 at most (96 s), behind the
prefix of the agent's voice: `{"fed": [72], "codes": [72, 8]}`, the 60 frames of the voice prompt with the stream
of its transcript and the 12 silent frames, encoded in one stream of the codec. `keep` is False where the loss does
not count: in the prefix and before the first word piece of the crop. A crop starts at the first frame of a record
or at the SE of a turn (`starts`), where the agent is silent and every word of the turn is still to come.
`batch(records, prefixes, size, seed, step, spec, shaken, extra)` draws the records and the starts of a batch from
the seed and the step alone and fills a shorter example up with PAD, codes of -1 and False. In the share `shaken`
of the examples (0.3 for talker v1) `jitter` moves every group of word pieces, with the EPAD before it, by one or
two frames, earlier or later, where frames of PAD give the room; the first group of a turn stays behind its SE,
the last one before its SS, and no gap grows beyond 12 frames of PAD, so the stream stays one of spec 02.
With `extra` the audio of an example is that many frames later: a talker with a lead of 3 + `extra` frames.
`saplex.train.talker_loss.loss(lm, batch)` is the mean cross-entropy over the codes of the 8 codebooks where
`forward` has something to predict and `keep` is True.

## Training loop

`saplex.train.loop.train(folder, named, optimizer, steps, batch, loss, seed, manifest, deadline)` is the one loop of
every model. The learning rate of a group is its starting value times `factor(step, steps)`: a linear warm-up over
5% of the steps, then half a cosine (`warm` gives another share, or a constant rate). `loss(batch)` back-propagates
and returns the value, or None for a batch with nothing to learn from: no update; `clip` cuts the norm of the
gradient. It writes `checkpoint.pt` (the step, the trained parameters by name, the
optimizer) every 250 steps, at the end and at the deadline, where it stops and returns the step it reached; called
again, it goes on from the checkpoint and makes the batch that it would have made, because a batch is a function of
the seed and the step. It refuses the checkpoint of another seed, number of steps or `manifest` (the hash of the
data). A hook is called at every checkpoint, and `log.jsonl` gets the mean loss and the mean seconds of a step since the
one before. A step that
fails is not tried again.

`scripts/train_talker.py::train` runs the two phases below with it on the records of a folder of shards: AdamW
over the parameters of `trainable_parameters` alone (`optimizer`), the starting rates of the table at the top, and
at every checkpoint a sample of `speak` for the first record, decoded to `samples/<phase>-<step>.wav`. It makes
the list of matched tokens for `talker` (`pairs`) from the thinker's vocabulary and the SentencePiece model of
LLM-jp-Moshi-v1. The weights are trained in float32 with the forward pass in bf16: the checkpoint is in bf16, in
which a weight does not take an update of a ten-thousandth of its size.

`::prepare` makes the folders that `train` and `evaluate` read, `train` and `dev`: the records of these splits in
the runs it is given, without their audio, and `prefixes.json`. A prefix is `talker_data.prompt` of the reference
clip of the agent's voice and the stream of its transcript (the aligner hears the clip for its reading, as for a
reply), encoded in one stream of the codec.

`::evaluate` lets the trained candidate of a run, in bf16 and D with its LoRA merged, say records of the folder
`dev` from their start (1,200 frames at most) and writes `evaluation.json`. `saplex.train.talker_eval` cuts the
fed stream at every SE into turns and gives each turn the kana CER of what Qwen3-ASR hears between its frames
(both sides read by the dictionary, digits as the number they write) and the frames from its first word piece to
the first frame above -40 dBFS; a turn without such a frame is silent. The same numbers of the record's own codes,
decoded, stand beside them: what the recognizer and the measure give the audio that the talker was trained on.
The step time and the memory of the candidate alone are those of `talker_bench.frame_times`.

## Training phases

`saplex.model.talker.trainable_parameters(model, phase) -> list[str]` is the one place that says what trains: the
names of the parameters that a phase changes. It applies `saplex.model.talker_keys.trained`, plain Python over names
that CI tests on the key names of the real checkpoint; the same rule fills the column "Trained" of the `KeyReport`,
from which `build_talker` sets `requires_grad`, so a model is built ready for the phase `main`.

| Phase | A to C | D |
|---|---|---|
| `warmup` | The control rows and the projections of the two text inputs | The same |
| `main` | Everything except the Qwen table, `text_linear` and the user's audio embeddings | The LoRA matrices, the two projections and the control rows |

- The plan gives the warm-up of D only (section 6.3: projections and control rows, 500 to 1,000 steps at 2e-4). A to
  C run the same warm-up with the same starting values before their fine-tuning at 1e-4.
- The plan's last resort for D (if speech stays unintelligible: unfreeze the last two blocks and the depth output
  heads at 1e-5) is no phase. It is added to the rule when a run needs it.
- A phase that does not exist raises `ValueError`.

## Speed and memory of candidate D

Measured in M0-13 on one H200, which gives CUDA 139.81 GiB: D untrained and in bf16, one conversation, stepped by
moshi's `LMGen` with CUDA graphs for 3,000 frames after 4 warm-up frames, without the codec
(`docs/reports/M0-13-talker-keys.md`).

| Case | Step, ms (p50 / p99) | Peak allocated, GiB | In use on the device, GiB |
|---|---|---|---|
| D alone, LoRA not merged (as it is trained) | 15.1 / 15.2 | 16.19 | 17.18 |
| D alone, LoRA merged | 14.4 / 14.5 | 16.14 | 17.17 |
| D with LoRA merged, next to 112 GiB that stand for the thinker | 14.5 / 14.6 | 128.19 | 129.22 |

- Serve D with its LoRA merged into the frozen weights (moshi's `replace_lora_with_linear`).
- Over the 3,000 frames of the context the step does not slow down, and the peak of the memory is the same after
  104 frames as after 3,004.
- The stand-in is no thinker. The step of the real thinker and the codec are in none of these numbers; the frame
  time of the whole system with D is in "Budgets next to the thinker".

### Budgets next to the thinker

What a talker may take next to the authors' engine on an H200, from the sessions of M0-10
(`docs/reports/M0-10-english-baseline.md`, "The kept files, read again for the open points"). M1-14 sets every
candidate against them, and M2-07 measures our engine against them.

- **Frame.** At real-time pace a frame without the talker's step takes 60.0 to 65.7 ms at p95 (55.4 to 61.3 ms at
  the median). A talker's step of at most 2.3 to 8.0 ms keeps the p95 of the gate of M6 (68 ms), and one of at most
  14.3 to 20.0 ms keeps the p95 below the frame of 80 ms. The authors' talker takes 7.4 to 7.6 ms and candidate D
  14.5 ms. The gate stays as it is (`docs/decisions/0018-frame-time-gate.md`).
- **Memory.** Of the 150.1 GB that the device gives CUDA (GB of 10^9 bytes, the unit of the authors' code) the
  authors' runtime needs `0.9 + 71.8 - T + R + 16.2 + 0.0755 x P`: 0.9 outside the allocator; 71.8 allocated when
  the engine is ready, with the authors' talker in it (`T`, not measured, at most about 6.45); `R` reserved by our
  talker alone; 16.2 of allocator cache, which the first prefill of a process did not use; and the transient of the
  prefill for a persona of `P` tokens. With D (`R` = 17.7) and `T` counted as 0, the persona of 287 tokens needs
  128.3 GB, and one of 634 tokens, the length of the authors' own, does not fit. The length of the persona is part
  of the budget: 100 tokens are 7.6 GB, and with D the persona may have about 575 tokens
  (`docs/decisions/0019-talker-d-memory.md`).
- **Measured (M2-07, `docs/reports/M2-07-paper-engine.md`).** Our engine with D and a persona of 302 tokens, three
  paced conversations of 48 s on an H200: D's step 14.4 ms; frame p95 71.8 to 76.0 ms (the gate of M6 is not met)
  and p99 76.3 to 80.5 ms; 112.3 GB on the device at most, 17.1 GB below the 129.4 GB of the formula. In a second
  container, 30 conversations of 32 s: p95 62.5 to 79.5 ms, median 66.3 (`docs/reports/M2-gate.md`).
