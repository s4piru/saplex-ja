# 04 Thinker and its training

## Components

| Part | Shape | Trained in | Init |
|---|---|---|---|
| Backbone | Qwen3-Omni-30B-A3B-Instruct thinker text decoder, 48 layers, hidden 2048 | never | public weights |
| Token embedding, LM head | 152,064 x 2048 | never | public weights |
| Audio adapter (`user_codebook_emb`, `user_in_proj`) | 8 x 2049 rows x 4096, summed; Linear 4096 -> 2048 with bias | stages 1, 3b+ | N(0, 0.02); default Linear [Inferred] |
| Fusion `proj` | Linear 4096 -> 2048, **no bias**, fp32 | 3b+ | `[I, I]` (equals user + previous token) [Paper] |
| `pin` | 17 x 2048 input rows, fp32 | 2+ | PAD row zero [Paper]; others mean of embeddings [Inferred] |
| `pout` | 17 x 2048 output rows, fp32 | 2+ | mean of LM head rows [Inferred] |
| LoRA | rank 16, alpha 32, dropout 0.05 on q/k/v/o of all 48 layers | 2+ | A kaiming, B zero [Code] |

Parameter check: 8 x 2049 x 4096 + (4096 x 2048 + 2048) = 75.53M; 4096 x 2048 = 8.39M; LoRA 13.37M.
Checkpoint keys match the authors' format so their inference engine loads our weights:
`pin, pout, proj.weight, user_codebook_emb.weight, user_in_proj.{weight,bias}, lora.*`.

The streaming ear (decision 0099, "Streaming ear" below) stands in the place of the audio adapter: a copy of the
thinker's own audio encoder beside the LLM (`model.ear`), the student of `saplex.train.ear_train.BASE` as its
frozen base, with the student's LoRA of the MLPs and LoRA of rank 32 (alpha 64, dropout 0.05) on its attention
projections too (`ear_train.adopt`). Its trained set is the convolutions with `conv_out` whole and every LoRA A
and B (`ear_train.trained`, 7 + 2 x (6 x 32 + 2) tensors), trained in stages 1a and 1b only. A pack of such a
thinker has `pin, pout, proj.weight, lora.*` and `ear.<name>` for that set, at every stage, and no key of the
audio adapter; the keys of a pack say which ear a thinker is built with, and a pack of the other ear is refused.

Input layout [Code]: `<|im_start|>system\n{persona}<|im_end|>\n` prefilled as token embeddings, then one position
per frame (the authors' engine prefills the persona file as it is; the framing is in the file, `design-plan.md`
section 4.3.4). Output: frozen LM head logits with the 17 rows replaced by `h @ pout.T`.

## Wrapper

`saplex.model.thinker.Thinker(lm, control, student, filters)` (the last two for the streaming ear: the encoder
that `ear_train.adopt` made and the mel filters of the extractor) holds the frozen LLM (`lm.model` with `embed_tokens`, `lm.lm_head`)
and the trained parts under the names of the checkpoint keys; `saplex.model.lora.inject` wraps q/k/v/o as the
authors' code does, so a LoRA weight is saved as `lora.model.layers.<n>.self_attn.<target>.<A|B>.weight`.

- `embed(ids)` reads `pin` for a control token; `hear(codes)` is the audio adapter for codes [..., 8], or with
  the streaming ear `ear.hear` of mel frames [B, 8 T, bins], one vector a frame;
  `fuse(user, tokens)` is `proj`; `model(embeds)` gives the hidden states; `logits(hidden)` splices `hidden @ pout.T`
  into the logits of the frozen head. A frame of the two-channel layout is `fuse(hear(codes[t]), embed(fed[t-1]))`.
- The trained parts are float32 whatever the type of the backbone (a bf16 weight does not take a small update,
  `docs/reports/M1-14-talker-v0.md`); on a GPU the forward pass runs under autocast.
- `trainable_parameters(model, stage)` names what a stage trains and `set_stage` applies it: only these ask for a
  gradient, and in stage 2 the rows of SS and SE in `pin` and `pout` get a gradient of zero (15 rows train).
  The groups of a stage are `stages(model)`: STAGES, or STUDENT with the streaming ear (1a the ear alone, 1b
  the ear and the LoRA, no ear from stage 2 on); the group `adapter` is then the ear's trained set, fixed by
  name when the model is built. The ear is always in evaluation mode; the dropout of its LoRA is on only while
  the model trains and the stage trains the ear (`Thinker.train`, which `set_stage` applies again).
- `save_trainable` and `load_trainable` write and read exactly the keys above; `parameter_counts` is the check
  of the table.

## Stages

| Run | Input format | Trains | Data | LR | Batch / steps | Loss |
|---|---|---|---|---|---|---|
| 1a read-out | transcription prompt + audio + transcript | audio adapter, LoRA (decision 0063; the plan: the adapter) | 858,463 windows, one an example: 266,508 clips of Common Voice, 22,469 turns of the user in our records, 569,486 utterances of ReazonSpeech `medium` (decision 0063; the plan: 18,000 windows) | 1e-4 | 16 in 4 micro-batches / 6,000, then 8,000, then 15,109, each run on more of the data | transcript NLL |
| 1b distill | spoken utterance -> Japanese answer; the teacher reads the utterance as text, without the LoRA, the student hears it (decision 0063; the plan: the teacher hears it through its own ear) | audio adapter, LoRA | 16,000 utterances with the teacher's answer (`teach`), each with a window of 1a for the read-out | 1e-4 | 16 in 4 micro-batches / 1,000 | tau^2 KL(teacher, student), tau 1.5, teacher answer positions; plus the transcript NLL of 1a |
| 2 pauses | single stream: system + user audio + assistant (fed in, label out) | LoRA, 15 rows | 3,000 single turns | LoRA 1e-4, rows 1e-3 | 8 / 1,125 | CE |
| 3a transfer | two channels; the user's channel as the records have it, with their room tone (decision 0048; the plan: digital silence outside the question) | LoRA, 17 rows; `proj` frozen at [I, I] | same 3,000 | same | 8 / 3,375 (decision 0049; the plan: 1,125) | Eq. 9, beta 0.8, ref = stage 2 |
| 3b multi-turn | two channels + room tone | + `proj`, + audio adapter | 12,000 dialogues | LoRA 1e-5, rows and `proj` 1e-4, adapter 5e-5, cosine, 3% warmup | 12 / 1,000, 2,048 frames | Eq. 9, beta 0.4, ref = 3a |
| 4a barge-in | same | same | the dialogues of 3b and the dialogues with barge-ins of M4-01, drawn about as often (`M4-03-stage4.md`; the plan: 36,000) | same | 12 / 1,000 (the plan: 3,000) | Eq. 9, beta 0.4, ref = 3b |
| 4b backchannel | same | same | the data of 4a and the monologues with backchannels of M4-02 (the plan: 42,000) | same | 12 / 1,000, 2,560 frames (the plan: 3,000) | Eq. 9, beta 0.4, ref = 4a |
| head (plan v2, D3) | two channels with the positions of text of a head record | LoRA alone | head records and the data of 4b ("The head LoRA") | LoRA 5e-5, cosine, 3% warmup | 12 / 1,000, 2,560 positions | Eq. 9 with a class for delegate, beta 1.0, ref = the 4b it starts from |

AdamW, betas (0.9, 0.95), no weight decay, gradient clip 1.0. Backbone bf16; `proj`, `pin`, `pout` fp32.

With the streaming ear (the table `[student]` of `configs/stages/1a.toml` and `1b.toml` replaces the settings of
the same name): 1a trains the ear alone at 5e-5, at most 1,000 updates, a pack every 250, on windows with their
audio; 1b the ear at 2e-5 and the LoRA at 1e-4 on the fresh questions, at most 2,000 updates, a pack every 250
("Guards of stage 1b" below); from stage 2 on the ear is frozen (3b, 4a and 4b train the LoRA, the rows and
`proj`).
GPU-hour figures in the plan are projections; measure seconds per step on the first 100 to 200 steps.

## Layouts of one stream (stages 1a, 1b and 2) [Inferred]

`saplex.train.thinker_data` makes an example as one sequence of positions, each a token or a frame of the user's
audio (`ids`, `codes`, `audio`, `targets`); `saplex.train.thinker_loss.inputs` reads a frame through the audio
adapter and a token through `embed`, with no `proj`. A position predicts its target from what stands before it.

With the streaming ear an example has `wave` too (`thinker_data.heard`): the audio at 16 kHz, mono, filled with
silence to whole frames of 1,280 samples, never cut (1,280 T + 1 samples are T + 1 frames); its codes are zeros.
`thinker_loss.user` gives the vectors of the audio positions: the waves of a batch filled to one length behind
240 samples of silence, `ear.mel` in float32 (autocast off, also inside the autocast of a loss) with the floor
of a stream, `model.hear` under autocast, and of each row its first T vectors. Frame t has heard the samples up
to 1,280 (t + 1) and none behind; they are the first T vectors that `ear.hear` gives for `ear.causal` of
`ear.stream(wave)`, the path that measured the ear.

| Stage | Sequence (`spoken`, `single_turn`) | Targets |
|---|---|---|
| 1a | head, the frames of the window, tail, the transcript | the transcript and the token that ends it |
| 1b, student | head, the frames of the utterance, tail, the teacher's answer | the answer and its end; the teacher reads the sentence of the utterance as text in the chat prompt, then the same answer |
| 2 | head (the system turn and the start of the user's), every frame before the SE, tail (the end of the user's turn and the start of the assistant's), the fed stream from the frame after the SE to the frame before the SS | the label stream of the same frames, shifted by one, then the token that ends a turn in the place of SS; SE and SS are no targets (their rows train from 3a on) |

The head and the tail are token ids that the job makes with the thinker's tokenizer. `thinker_loss`: `nll` and
`distill` (tau^2 KL at tau 1.5, no gradient to the teacher) give sums; `window` counts the targets of every
micro-batch of an accumulation window first, back-propagates each sum over that count, and returns None without
back-propagating if the window has no target, so the caller makes no update.

## Loss (stage 3 onward)

```
L = sum_t w[cls_t] s_t CE(z_t, label_t) / sum_t w[cls_t] s_t
  + beta * mean over word-piece positions of KL(p_ref || p_student)
w: PAD 0.3, SS and SE 1.5, word pieces 1.5 in 3a then 1.0, pause 1.0 [Inferred]
   a PAD inside a pause of the user's turn (the event's `pause`): the stage key `held` of 3b-4b (not the loss
   `held` of 1b), 0.3 [M7-C1]
s: at a word piece of an agent event with a `weight` (the real conversations, spec 03), that weight; 1 at every
   other position and in every other record [M7-A9]
KL vocabulary: renormalized after removing the 17 special rows [Inferred]
```

Rules (pseudo-code in `design-plan.md` Appendix C.2):

- Count denominators from the labels of the whole accumulation window first; each micro-batch back-propagates
  `ce_num / ce_den_total + beta * kl_sum / kl_cnt_total`. A window with no loss-carrying frame makes no update.
  A batch without word pieces (all PAD is a valid silence example) contributes zero KL, never NaN.
- The reference model runs in eval mode without gradients. Reference and student are matched by dialogue,
  turn and running word-piece index, never by a shared time mask (their layouts differ in 3a). Assert that the
  target tokens at matched positions are equal.
- Project to the vocabulary only at positions that need it (all-position logits at B 12, T 2,048 are 7.47 GB in
  bf16, per model).
- `s` is a float32 per frame (`duplex_data.word_scale`, `scale` of an example and a batch). It goes with the frames
  through the long gaps (1 in a gap), the cut, the padding of a batch (1) and the split of a window, and weighs
  numerator and denominator as `w` does: a turn weighted down is a word piece of a smaller class weight, and the
  loss of a window stays a weighted mean. The KL is not weighted: it holds every word piece to the reference. A
  record without a weight has `s` 1 everywhere, and its loss is the one before to the bit (x times 1.0 is x).

`saplex.train.duplex_data.two_channel(record, head, spec)` makes the example: the tokens `head` (the persona as
the engine primes it), then a position for every frame, which reads `fuse(hear(codes[t]), embed(fed[t-1]))` (SS
before frame 0) and has `label[t]` as its target and its class in `cls`. `one_stream` is the example of stage 2
with `cls`, for the reference of 3a, and `word_index(batch, reference)` gives the positions of the word pieces on
both sides, row by row in their order, and raises unless the tokens agree. `saplex.train.duplex_loss`:
`loss_terms` is Appendix C.2; `reference_logp` puts the trained parts of the reference into the one model for a
pass in evaluation mode and takes them out again (`as_reference`), so the LLM is held once; `window` is the
update over the sums of a whole accumulation window. The cache of the reference's top 128 probabilities is not
built: the reference pass runs at every step.

## The head LoRA (plan v2, D3)

`train --stage head --data <head records>,<4b data> --start <4b>` trains the mouth to delegate and to read the
head's script (`07-serving.md`, "The head"; the records: `03-data-pipeline.md`, "Head records"). Decision 0111.

- **What trains.** The LoRA alone (rank 16 on q, k, v, o), from the LoRA of the pack it starts from; the rows,
  `proj` and the ear stay as that pack has them, so the run's `model.pt` differs from its pack in `lora.*` alone,
  for either ear. The three tokens of the script have rows of the frozen LLM.
- **Positions of text.** `duplex_data.scripted(example, script, head)` puts each row `(frame, token)` of
  `script.npy` before the position of its frame: `embed_tokens(token)` alone, no audio, no target, the LoRA on,
  as `head.position` feeds it. The frames read what they read without them. An example is cut behind 2,560
  positions. The mouth reads from the first tokens of a script because a record has each word behind the
  positions it needs (D2) and the model is causal: nothing else is trained or masked for it.
- **Loss.** Eq. 9 with a seventh class, the target that delegates (weight 1.5; the others as in 4b), and
  `beta` 1.0 times the KL from the pack the run starts from, which reads the same batch: over every id, the
  control tokens too, at the positions `kl` of an example (`duplex_data.calm`): those with a target before the
  first target that delegates. A record in which the mouth never delegates (those of 4b, and the turns of a
  head record that the mouth handles) has them all: there the mouth is to behave as its pack does. The
  vocabulary is projected once, at the targets, for both terms (`duplex_loss.calm_terms`).
- **Mix.** The folders of `--data` are drawn as in 4a and 4b: a folder named twice is drawn twice as often.
- **Memory.** `longest("head", ...)`: the micro-batch of the examples with the most positions behind the cut, of
  those the fewest of text (a frame carries the audio, the logits and mostly the KL; a position of text none),
  goes forward and backward first (`fits`), on either ear. `every` 100: `model-<step>.pt`.
- **Provisional.** `result.json` has `"provisional": true` unless the run is started with `--final`, for the
  run on the mouth that is released. `timed` adds `delegate`: the targets that delegate, those given, and the
  other word pieces at which the model delegates.
- **Log.** `parts.jsonl` in the run folder has a line for every update: `loss`, and for each kind of target
  `[mean cross-entropy without weights, targets]`: `pad`, `piece` (a word piece where the pack is the
  reference), `pause`, `ss`, `se`, `delegate` and `read` (a word piece behind a delegation: a filler or a
  reading); and `kl`, `[mean KL, positions]`. The lines are written with each checkpoint, so that a run taken
  up from one has no update twice.

## Trainer

`saplex.train.thinker_train.run` trains a stage over the loop of spec 05 with the settings of
`configs/stages/<stage>.toml` (`steps`, `batch`, `accumulate`, a learning rate for each group of the stage, and
`warm` unless the rate is constant). An update is one accumulation window of `thinker_loss.window`; its examples
go through all examples in passes, each pass in an order drawn with the seed, and the dropout of a step is drawn
with the seed and the step, so a run that resumes is the run that never stopped. The loss function of the loop
back-propagates and returns None for a window without a target: then the step makes no update.

`scripts/train_thinker.py::train --stage <1a|1b|2|3a|3b>` runs it on Modal. `--start` gives the run whose `model.pt`
the stage starts from, `--overfit 32` the first run of a stage (from stage 2 on it reports the numbers of
`pauses` on its examples), `--steps` its pilot. The update of a stage is `thinker_train.one_stream` or, from 3a
on, `two_channels` (Eq. 9 with `weights` and `beta` of the settings). `check` runs every step of the script on a stand-in for the thinker on a CPU.

- 1a reads the windows that `windows` made from Common Voice (`saplex.cloud.commonvoice.windows`: validated
  clips heard one after the other, `--most` of them and 60 s at most, no clip of a speaker of the test or
  development set; their Mimi codes and sentences lie on the private data volume, the archive and the clips do
  not). The stream is `Transcribe the speech to text.`, `Speech:`, the frames, `Text:`, the sentences,
  `<|im_end|>`. It trains on single clips (`--most 1`, run `20261205T215042Z`): on windows of several clips the
  adapter does not start to hear (decision 0042). `turns` writes the user's turns of the records of audio runs in
  the same format, the line of the script as the sentence; `--data <task>/<run id>` reads them (decision 0055).
- 1a also reads J-CHAT (`jchat` in `--data`: every finished part under `/data/jchat/windows`, or `jchat:<part>+<part>`;
  windows of 5 to 30 s with the words of the corpus recognizer as sentence, decisions 0081 and 0086). A part of a
  held-out shard, named or with a held-out show, fails the run (`configs/eval/heldout.json`, `jchat`), and so does a
  part whose `meta.json` is without `sentences_rule` 2 (`jchat.check_sentences`; spec 03, `retext`). Windows longer
  than `--longest` frames and windows without a sentence are dropped when the folder is read; only what is kept is held
  in memory. `--shares jchat=0.75` sets the share of an entry among the windows drawn (the entries without a share
  divide the rest by their number of windows): in each 1,000 draws a fixed, seeded pattern gives every source its share
  and each source goes through its own windows in passes; the shares are part of the manifest, so a resume with other
  shares is refused (`--shares` is for stage 1a only and does not go with `--overfit`: ValueError). The run
  records the J-CHAT parts it reads in `parts.json` of its folder, a resume reads exactly those (a part added by the
  build since is not read), and `result.json` has their `count`, `sha256` and `sentences_rule`. `--every N` (all stages) saves `model-<step>.pt` every N updates in the run folder, and the loop's
  checkpoint with it; `--start <task>/<run>/model-<step>.pt` starts from one. `hear`, `answer` and `pauses` write their result in the run folder, for a file `model-<step>.pt` as `hear-<step>.json`;
  `hear --start <run or file> --sets a,b`
  prints the CER of both ears on stored sets of kind cer (decision 0087); `cer-jchat-dev` (`scripts/jchat.py::devset`)
  has the corpus transcript as reference, so its numbers are relative.
  `scripts/measure_ear.py::measure --models <file>,...` writes, beside each model file, `measure-<step>.json`: the clips of these sets by id with what the new ear writes, and its answers to the fact probe (it ends if the Mimi codes kept of a set are not of the set's clips and texts as they are now: `train_thinker.py::hear --sets` makes them again); `::table --models label=<file>,... --pairs a:b` gives the CER, the facts, and each pair's difference with a paired interval over the clips.
- 2 reads the records with one turn of the split `train`, 1b the utterances of `teach` or, for the 1b of plan v2, the folders of `scripts/fresh_questions.py` (spec 03, "Fresh questions for stage 1b"; the same three files, and `meta.json` with the details to weight). Their stream is
  `<|im_start|>system`, the persona, `<|im_start|>user`, `<|audio_start|>`, the frames before the SE (1b: of the
  utterance), `<|audio_end|>`, `<|im_start|>assistant`, then for 1b the answer that the teacher wrote and
  `<|im_end|>`, for 2 the turn with `<|im_end|>` in the place of SS [Inferred]. The teacher of 1b is the same LLM
  without the LoRA, reading the sentence as text (`saplex.cloud.japanese.written_logits` on `chat_prompt`),
  computed at every step.
- With the streaming ear (`--start` of a pack with `ear.` keys; `student` writes the pack of step 0, the base
  student with nothing trained): the windows are the samples of `audio.flac` in their folder (window i from
  1,280 x the end of window i - 1; the fresh questions keep it under `/data/fresh/<task>/<run>/<part>`),
  and a folder without audio of its windows' length fails the run. 1a also reads `read:<corpus>` in `--data`,
  the read-speech windows under `/data/read-windows/<corpus>` (`saplex.cloud.read_windows`), after
  `heldout.check_clips` on that root. The prompt of 1a is the model card's (`japanese.asr_prompt`), which the
  read-out of 1b uses too. The base of 1b's teacher has the B of every `lora.` key at zero and the ear as it is.
- Stream batches (the streaming ear, decision 0103): with `streams` in the table `[student]` of the stage, seconds
  (60 in 1a), every second micro-batch of an update is of streams. The example of a window is then a stream that
  starts with it (`chain`, drawn with the number of the window): 0 to 10 s of room tone at the level of the live
  profile, the window, and the windows that follow it in its source, each behind 0 to 10 s more of that tone; one to
  six windows: the first one always, each next one only while `streams` seconds hold it behind its tone. The target is their sentences joined,
  the decoder reads every frame of the stream, and the gradient reaches the ear through all of them. The read-out
  of 1b makes its stream batches the same way when its table has `streams`. `streams` is part of the manifest.
- The loss of 1b is back-propagated in two parts for each micro-batch, the answers and then the read-out
  (`distilled`, `thinker_loss.window`): one graph at a time. Its read-out reads the parts that the run recorded
  at its start (`parts.json`), as 1a does.
- `train --stage 1a --against <task>/<run>/clip` (a pack of the streaming ear) goes on in the same container when
  the last update is made: every `model-<step>.pt` of the run hears `cer-common-voice-dev` and `cer-jchat-dev`
  (the rows of `hear`, kept under `hear/<pack>/` of the run and not made again by `--run`), paired with the rows
  of step 0 in that folder. A kept row is scored again from its transcripts against the set as it is now (`scored`,
  through `saplex.cloud.ear.pairs` as `gap` does: the texts of the index, what was heard of an `unscored` window
  left out); a set with other items, or the same in another order, raises: the clip of an id is taken to be the
  one that was heard. `pick` names the pack that 1b starts from, `kept` in `result.json`: the lowest CER on the
  first set among the packs that are not worse than step 0 on the second, if that CER is lower than that of step
  0; else none, which is step 0. A pack is worse only if its paired interval on the second set and its capped one
  (the dialogues drawn together) both lie wholly above 0: text written on and on beyond a reference is no worse
  hearing. A pack with a row that failed on the GPU (`error`) is never the one. The kept pack also hears the rows
  of `hear --rows` on the first set.
  `hear --start <pack> --sets a,b` writes what the thinker hears of each clip alone (soxr to 16 kHz) as
  `clip/<set>.json`; `--against <task>/<run>/<folder>` pairs it clip by clip with rows kept there
  (`saplex.cloud.ear.gap`); `--rows a` adds for the set a the row `down` (the clip through `ear.down`) and the
  stream rows, each paired with `clip`: the clip at the end of a stream of 20 s or 120 s of room tone at the level
  of the live profile (`tone-20`, `tone-120`), or of the next clip of the set and then 10 s of that tone
  (`talk-20`, `talk-120`); the ear hears the whole stream from an empty state, the decoder reads the frames of
  the clip. A row is kept when it is done, `--run <run id>` makes only the missing ones (the run keeps its
  `--start` in the file `start`, and another pack under the same run id is refused before the load), and a row
  that fails on the GPU is noted and the others go on. `scripts/measure_ear.py` is for the audio adapter.
- The records of the stages 2 to 4b, `pauses` and `answer` on a pack of the streaming ear: a record has `wave`,
  the user's audio as the ear hears it (`duplex_data.user_wave`): channel 0 of its `audio.flac` (24 kHz) through
  `ear.down`, 1,280 samples for each frame of its codes; a record without audio, with less than its frames or at
  another rate stops the stage before its first example (`duplex_data.audio_checked` reads the header of every
  record). The wave is cut and made quiet where the codes are:
  stage 2 and its reference hear it up to the SE frame, `cropped` keeps the samples of the frames kept,
  `quiet_outside` puts zeros outside the question; `duplex_loss.inputs` reads it through `thinker_loss.user`.
  The ear is frozen from stage 2 on (the table `[student.rates]` of 3b, 4a and 4b leaves it out), and `train`
  first puts the micro-batch of the longest examples through the backward pass (`fits`): the records with the
  most frames, in stage 2 those with the latest SS. `hear --data` writes the new ear's text of each clip with
  the prompt of the model card (`listen`).
- `hear` and `answer` are the checks of 1a and 1b below: both ears on the same items in the same batches; the thinker's own ear is read with the LoRA switched
  off (`lora.without`), so it is the frozen thinker whatever `--start` is. In
  `answer` the thinker itself says whether two answers say the same thing, and the audio of the next question
  is the negative control.
- 3a reads the same records as two channels: `<|im_start|>system`, the persona, `<|im_end|>`, then every frame
  of the record (`duplex_data.two_channel`). Its reference is the model of `--start` as it is loaded, which
  reads the record as stage 2 does. `--quiet` puts digital silence outside the question, the input of the
  plan (`duplex_data.quiet_outside`); it is not used (`docs/reports/M3-02-3a.md`).
- 3b reads every record of the split `train`, dialogues too, as two channels, cut behind `frames` frames
  (`duplex_data.cropped`), 12 of them an update as 6 micro-batches of 2. Its reference is the model of `--start`
  and reads the same example.
- `pauses` is the check of stage 2 and, with `--stage 3a`, of two channels, on the single turns of the split
  `dev` with the turn of the record fed (`thinker_train.accuracies`): the pause tokens given exactly and within
  one step, by the steps of the target; the word pieces given; the CER of the text of these word pieces against
  the text of the record; and for two channels the PAD, SE and SS given and the F1 of SE and of SS within two
  frames (`thinker_train.f1`). With `--stage 3b` it reads all records of `dev`, whole, and writes
  `dialogues.json`.
- The frozen LLM stays in evaluation mode while its trained parts train (`Thinker.train`).

## Checks built into the trainer

- Freeze verification: optimizer parameter groups list exactly the trainable names of the stage, and frozen
  parameters have no gradient after a backward pass.
- Both of the above are `check_frozen`, after every backward pass, with the rows of SS and SE in stage 2.
- Causality: rewriting inputs after a random frame leaves earlier logits unchanged (`check_causal`, before the
  first step of a run); streaming equals teacher-forced replay. With the streaming ear the samples of every
  frame from that position on are drawn anew, loud, and the vectors of the ear before it may not change either:
  a mel frame around its centre, as the offline extractor has it, fails the check.
- Memory, with the streaming ear in 1a: the micro-batch of the longest windows (frames plus the characters of
  the sentence, which stand in for its tokens) goes forward and backward before the first update (`fits`), and
  with `streams` the micro-batch of the longest streams too; more than 0.8 of the GPU's memory with the
  optimizer's state fails the run. 1b tries the longest utterances (frames plus the ids of the answer) with the
  longest windows as their read-out, and with the longest streams: more than any micro-batch of the run holds. The
  stage `head` tries its longest micro-batch first on either ear. In every
  stage but 1b an update that runs out of memory later is made again from micro-batches of one example each (the
  same update: the sums are of the window; not in 1b, nor for an update of stage 1b among those of a later stage
  of plan v2, whose read-out is weighted by the micro-batch); if that fails too, or at once for such an update, it
  makes no update, and a
  line of `skipped.txt` in the run folder counts it (`skipped` in `result.json`; an update that fails again after
  a restart is counted again, so the number is at least the updates left out). The fifth such update in a row
  fails the run, which goes on from its last checkpoint when it is started again.
- State reset between examples: KV cache, codec state, grammar state. The trainer has none of them: a step is one
  teacher-forced pass without a cache. Streaming and its state are checked where the engine is (M2-07).
- `proj = [0, I]` makes the user-audio contribution vanish (the paper's failure case, kept as a test).
- 1a gate: character error rate through the new ear at most 5 points worse than the original ear. The reference
  set is the 200 Common Voice clips of `docs/reports/M0-12-clips.json` without the seven under `excluded`, whose
  recording is too short for its sentence (`docs/decisions/0017-clips-too-short-for-their-sentence.md`). The
  original ear has 15.89% on these 193 clips (613 of 3,858 characters; 20.52% on all 200; `saplex.text.cer`;
  `docs/reports/M0-12-japanese.md`). A transcript depends on the batch it is written in, so both ears are run on
  the same clips in the same batches.
- 1b negative control: swapping in another question's audio must sharply lower accuracy.
- M2-05 measured both: 78 to 83% CER through the new ear, and 54.3% of the answers with the same content (1.4%
  with the audio of another question). Neither gate is met; stage 2 starts from this ear (decision 0044,
  `docs/reports/M2-05-ear.md`).
- Stage 2: at least 85% of the pauses within one step. M2-06 measured 72.1% on the 138 single turns of `dev`
  (75.3% after three times the updates); later stages start from that model (decision 0045,
  `docs/reports/M2-06-pauses.md`).
- After 3b: the model answers facts stated only in the user's audio. The fact probe has 30 facts, 15 numbers
  and 15 names (`configs/eval/facts.json`): a voice of `dev` states one and asks for it in the same turn
  (`saplex.eval.tasks.fact_scripts`, made into records by `records --each 3 --stage 3b`), the engine answers
  (`run_paper.py::evaluate`), and a fact is right if the answer writes it in one of its ways
  (`saplex.eval.scoring.facts`). It passes with 0.85 of the facts that the thinker has right turn by turn through
  its own ear (`answer`), the rule of E7.

## Guards of stage 1b (task M7-B4)

Stage 1b of a pack of the streaming ear trains on the fresh questions (spec 03, "Fresh questions for stage 1b"):
`train --stage 1b --data <train folders> --dev <dev folders> --heard <windows of the read-out> --against
<task>/<run>/<rows of the start pack> --start <pack of 1a>`.

- **Leak checks** before the first update (`checked`): an utterance of another split than `train`, a designed
  voice that is held out, or a text that shares a name, a number set or a template with fact test v2 or a sentence
  with a stored set of real speech raises (`fresh.guard`, as the build); so does a volume without such a set.
  So does a dev question of another split than `dev`, or one that shares its text, its minimal pair or its
  recording with a training question (`apart`). The read-out leaves out every window that holds the recording of a
  dev question (`recordings`: the clips of a read-speech window by the label of a recorded turn, `user_side.label`,
  of ReazonSpeech; `unheard` in `result.json` counts them), and `apart` raises if one is left in.
- **One run, one call.** The first start keeps `--start`, `--data`, `--dev`, `--against`, `--heard` and `details`
  as `call.json` in the run; a start of the run with another of them raises before anything is read or measured
  (`recalled`): the key of a checkpoint has the questions and `streams` alone, a kept dev measure none. So does a
  start without `--dev` or `--v2` of a run that kept a `call.json`, and one with them of a run that has a
  checkpoint and kept none.
- **Weights.** An id of the teacher's answer that copies a detail of the question counts `details` times (2.5) in
  the distillation: `fresh.copied` marks, for each detail, every shortest run of ids that says it as the answer
  check reads it (`fresh.says`); the loss is still divided by the plain count of the ids.
- **Dev measure** of the start pack (step 0) and of every pack (`measured`, kept as `dev/<step>.json` in the run
  and never made twice; a run that is taken up makes what it lacks, and a measure whose hearing failed on the GPU
  is not kept: the job stops there): dev fact test v2 on `facts-dev-voices` and
  `facts-common-voice-dev` through the trainer's path (`facts_of`: the conversation is the layout of 1b turn
  after turn, every clip heard from an empty state, the reply behind the checked clip scored by `sets.right`);
  the replies to the dev questions, kept as text and read each time the run reads a measure (`guards.answered`:
  every detail repeated; the swap test, for a dev question whose frame is also that of training questions with
  details that it does not say: its reply repeats the details of one of these, the answer learned for the frame
  coming out for other audio; the minimal pairs with both members right);
  the loss of the answers per id on the dev questions and on as many training questions; and
  `cer-common-voice-dev` with the LoRA of the thinker off, paired with the rows of `--against`.
- **Early stopping** (`guards.stalled`): the run stops at the second checkpoint in a row without a gain in the
  facts right over both sets; the kept pack is the first with the most (`guards.best`). When the run has ended,
  the kept pack hears both sets of DEV with the LoRA on (with the stream rows of the first) and off; `result.json`
  has the numbers of every pack and what of it is worse than at step 0 (`guards.worse`: the hearing by the
  interval of its shift, the swap test and the gap of the dev and training loss by a paired bootstrap). The
  `model.pt` of a run that reached its last step is the pack of that step; the kept pack is `model-<kept>.pt`.
- `facts --start <pack> --against <task>/<run>/dev/<step>.json` measures dev fact test v2 through a pack of either
  ear (the audio adapter reads the codes of `set_codes_job`) and pairs the facts of that dev measure with it,
  item by item (`paired.table`). `facts --start <1b>,<2>,<3a> --probe <records of the fact probe>` loads the
  thinker once and measures the packs in turn (task M7-C1: where content is lost stage by stage): each also
  answers the 28 records of the fact probe turn by turn, as `answer` asks the new ear (`probed`), and `later` in
  `facts.json` has each later pack's facts and their difference to the first pack's, paired item by item.

## Stage C of plan v2 (task M7-C1)

Stages 2, 3a, 3b, 4a and 4b once more, for either ear, from a pack of 1b: `train --stage <stage> --data
configs/data/user_side_mix.json:<stage> --v2 --start <pack of the stage before> --anchor <pack of 1b> --asked
<folders of the fresh questions> --dev <their dev folders> --heard <windows of the read-out>`. `--v2` lays the table `[v2]` of the stage file
over its settings; without it nothing of the table reaches the job, and a stage is what it was.

| Key of `[v2]` | Stages | Meaning |
|---|---|---|
| `steps` | 2: 3,000; 3b: 3,188; 4a: 1,263 | the updates of a whole run are those of M4-03 (3a 3,375; 4b 1,000); 3b's and 4a's read C2's data as often as today's (3.176 and 1.188 reads a record; M7-C8) |
| `ear` 0.15 | 2, 3a, 3b | the share of the updates that are updates of stage 1b |
| `hold` 1.0 | 2, 3a, 3b | the weight of the KL that holds their answers to the pack of 1b |
| `gaps` 0.1, `gap_s` [2, 10] | 3b | the share of the user's gaps behind a turn of the agent made that long |
| `basis` 0.15 | 4b | the share of the records drawn that are real conversations, with `--basis <folders>` alone |

- **Updates of stage 1b** (`beside`). Of every 1,000 updates, `ear` are set aside, drawn with the seed
  (`thinker_train.turn`); the examples of the stage of such a step are not read. Such an update has as many
  micro-batches as the stage accumulates, each of `batch` of `1b.toml` (4) fresh questions with one read-out
  window each, so `ear` is also the share of the micro-batches; for the streaming ear every second one is a stream
  batch, in turn from one such update to the next. The questions are read in passes of their own, after the leak
  checks of stage 1b (`checked`, `apart`); a window of the read-out with a recording of a dev question of `--dev`
  is left out as there (`result.json`: `unheard`), and a pack of the streaming ear does not start without
  `--dev`; windows of codes cannot leave one out, and such a recording among them stops the job. Its loss is that
  of stage 1b (the distillation of the thinker that reads, with the weights of the details for the streaming ear,
  and the read-out), and it trains what the stage trains: the LoRA in 2 and 3a, with the audio adapter from 3b
  on, and the output rows `pout` of the control tokens (15 in stage 2, all 17 from 3a on), as the loss of 1b is
  over the whole vocabulary; never `pin`, as the layout of 1b reads no control token, never the streaming ear,
  which is frozen, and never `proj`, which one stream does not read.
- **The hold** (`held`, `drift`). To that loss `hold` times KL(1b model || model) is added, a mean over the ids of
  the answers of the questions, over the vocabulary without the 17 control tokens as in Eq. 9: both hear the same
  audio of the question through their own ear, in the one-stream layout of 1b. The 1b model is the pack of
  `--anchor`, put into the one model for a pass (`reference_logp`); it is a third part of the loss, with a graph
  of its own. Before the first update `strayed` is this KL an id without dropout on the longest questions
  (`result.json`); for a run that starts from the pack of `--anchor` more than 1e-4 raises.
- **Long gaps** (`duplex_data.long_gaps`). With the probability `gaps`, a gap between the SS of a turn of the
  agent and the user's next turn gets frames in its middle until it is `gap_s` seconds long (drawn evenly, with
  the id of the record: the same whenever the record is read). There the agent is fed and gives PAD, and the
  user's channel repeats its frames before, codes and samples of the same frames (1,280 samples a frame), from
  13 frames behind the user's last sound on (its tail is not repeated; with no such frame before the middle of
  the gap, the gap stays). A turn that the user speaks over has no gap, nor has one that another turn of the
  agent follows before the user's next turn. The records keep the 5% of gaps of 2 to 4 s of their build.
- **Data.** `--data <manifest>:<stage>` names the folders (spec 03, "User side"): from C2 on, 4a reads only the
  second compositions, which carry the barge-ins, and from 3b on no stage names a composition twice (decision
  0136). The real conversations of M7-A9 are read only with `--basis`: they are a pool of their own with the share
  `basis` of what is drawn (`thinker_train.pools`); `weighed` in `result.json` counts their word pieces, those that
  weigh below 1, and gives their mean weight. `weighed` is part of the manifest: a `--basis` run started without
  the weights, or with others, is not resumed with them (a run without `--basis` keeps its manifest).
- **A short run.** `--fraction f` runs `f` of the updates of the stage and writes a checkpoint, with a pack
  `model-<step>.pt`, every `250 f` updates; the warm-up (3%) and the cosine are shares of the run and need nothing.
- **Losses of work.** The longest micro-batch of every kind (the records, by their frames with the long gaps of
  the stage, at most its cut, `frames` in `result.json`; the questions with the longest windows;
  with the longest streams) goes through the backward pass before the first update, for both ears (`fits`:
  `worst`, `ear_worst`, `ear_worst_stream`); an update that the memory fails is left out and counted; the run keeps
  its arguments and settings as `call.json` and stops when it is taken up with others or without `--v2`, as a
  plain run does when it is taken up with `--v2` (the key of the checkpoint is the same in 3a and 4a);
  `result.json` counts the updates of each kind and their seconds (`drawn`): those of the start that wrote it,
  as `seconds`, not of a run that was taken up as a whole.
- Not built: the split of the LoRA into content and timing; the updates of 1b and the long gaps in 4a and 4b (a
  line in their tables turns them on).

## Streaming ear (task M7-B5)

A student of the thinker's own audio encoder that hears the stream frame by frame (D2, arXiv:2610.17124, Stage I
and appendix B.1). It is the ear of the thinker (decision 0099; "Components" and "Layouts of one stream" above):
the trainer puts 240 samples of silence in front of a wave, in the place of the 40 of `ear.stream` and of the
padding of `ear.causal`: the same mel frames.

- The offline encoder turns chunks of 100 mel frames into 13 positions each (13 vectors a second) and lets a
  position read its whole block of 104, later positions too. The student (`saplex.model.ear`) is the same layers,
  from the same weights: a chunk is k frames of the stream (k = 1: 80 ms, 8 mel frames); the convolutions run over
  the latest 8 k + 8 mel frames and their last k positions are kept, with the positions 13 - k to 12 added (the last
  k positions of the 104 mel frames that D2 convolves, which depend on no others); a layer reads its chunk and at
  most 104 - k positions before it. One vector per frame of the stream: 12.5 a second.
- `ear.hear` is all steps of a clip at once (training, offline measures); `ear.step` is one step on a state of a
  fixed size, changed in place (the engine, in a CUDA graph): the last mel frames and of every layer the keys and
  values of the last 104 - k positions. `ear.Tower` stands in the place of the thinker's `audio_tower`.
- The stream is the audio behind 40 samples of silence at 16 kHz (`ear.stream`), so that the last mel frame of a
  step ends with the last sample of the step: the frame of step t has heard the audio up to the end of step t and
  nothing behind it, as the frame of the Mimi ear has.
- Audio at 24 kHz (the engine's stream, records) reaches the student through `ear.down`: a causal polyphase FIR
  to 16 kHz (97 taps at 48 kHz, Kaiser-windowed sinc cut at 8 kHz; 1920 samples in, 1280 out per frame, its last
  48 input samples kept in front), the same whole-clip and frame by frame. It delays the audio by `ear.DELAY` = 16
  samples at 16 kHz (1 ms), which adds to the lag of the frame; 6.5 kHz passes within 0.01 dB, 10 kHz and above
  are at least 76 dB down, and 8 to 10 kHz aliases partly into 6 to 8 kHz (traded for the short delay).
- The student's mel frames are `ear.mel`: Whisper's log-mel with silence before the stream (the extractor mirrors
  the clip there) and its floor under the largest value so far less 8, kept from step to step; the extractor's
  floor is under the largest value of the whole clip, later audio too. `ear.causal` stands in the extractor's place
  for whole clips of a student (training, measures); the offline encoder keeps the extractor.
- Training (`saplex.train.ear_train`): the teacher is the offline encoder, frozen, on the same mel frames. The
  loss is D2's Eq. 4 on the output of the encoder (the vectors that the thinker reads): the mean absolute
  difference plus the mean negative log-sigmoid of the cosine. The frame t is taught the teacher's position at or
  just before its centre (`ear.target`: of every two seconds, 25 of the teacher's 26 positions). Trained: the
  convolutions and `conv_out` whole (5e-5), the attention projections whole (2e-6), LoRA of rank 32, scaled by 2
  as the thinker's (alpha 64), on the MLPs and the two projections into the thinker (1e-4); AdamW, weight decay
  0.01, constant rates, gradients cut to 1.
- `scripts/streaming_ear.py::train --parts <J-CHAT parts> --hours 400 --steps 30000` (one L40S): updates of 4
  windows; a held-out part or show ends the job (`saplex.cloud.jchat.parts`). The longest windows are the first
  batch, and their memory with the backward pass is checked before the first update; a batch that the memory does
  not hold is left out and noted; `checkpoint.pt` every `--every` updates, taken up by `--run <run id>` (the LoRA's
  start and the dropout of a step are drawn from the seed: the run that goes on is the run that never stopped);
  `dev.jsonl` has the distance on training windows and on windows of the held-out parts of `dev`.
- `scripts/streaming_ear.py::measure --model <task>/<run>/model.pt` (one H200): the frozen thinker, no LoRA, hears
  stored sets and the fact probe through its own encoder, through the student before training and through the
  trained one, with the runners of the native mode (`saplex.eval.native`). `scripts/streaming_ear.py::table --run
  <run id> --arm <measure file of measure_ear.py>` (a CPU) pairs the kept rows clip by clip (`saplex.cloud.ear.gap`,
  `paired.cer_shift`): every student less the offline encoder and less the arm of the Mimi ear, refused unless the
  clips are the same in the same order. The reference of a clip is its text in the index of the set as it is now,
  the bootstrap draws the clips of one `dialogue` of the index together (`cer-jchat-dev`; a clip without one is
  drawn alone), and what was heard of a window that the index lists as `unscored` is left out. Beside the gap,
  `capped` is the same gap with the errors of a clip counted up to the length of its reference: a gap that is in
  the first alone comes from text written beyond the references, not from what was heard of them. `::shift --rows
  <task>/<run id>/<row> --against <such a folder, or a measure file of an arm>` (a CPU) scores the kept transcripts
  of any two runs again in this way; `train_thinker.py::hear --against` pairs through the same `gap`.
  `scripts/profile_step.py` times the engine's step with the student in it
  (variants with `ear`): the offline encoder's weights in bf16, which is a student with its LoRA folded into the
  weights (the folding is not written).
- Tests (CPU, a tiny random encoder): the steps give what all steps at once give; one chunk over the whole input
  is the offline encoder (also against the encoder class of transformers, where it is installed); a later chunk
  changes no earlier frame; no later sample changes an earlier mel frame or vector, and the mel of the steps is
  that of the clip; a run goes on from its checkpoint with the optimizer's state.
