# saplex-ja: system design and implementation plan

A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774), with a public web demo

- Version: v1.2 (eight critical review rounds applied; round 7 compares this plan with one written by another agent, round 8 verifies a technical review of this plan. See section 13)
- Date: 2026-12-02. Prices, licenses and the state of public releases are as checked on this date
- Audience: the implementer. The aim is that implementation can start from this document alone
- Japanese version: `saplex-ja_design_plan_ja.md` (same content)

Tags used in the text:

| Tag | Meaning |
|---|---|
| [Paper] | A value or procedure stated in the paper or the authors' README |
| [Code] | A specification confirmed by reading the authors' public inference code (commit `a83ed75`, 2026-11-11) |
| [Inferred] | Not stated in the paper or the code; filled in by this plan. To be verified in M0: the gate review of M0 lists every such item with what was measured, with the task that settles it, or with the reason why no task can (`docs/reports/M0-gate.md`) |
| [JA] | Changed from the paper for Japanese |
| [Ext] | An addition not in the paper. The system works without it; added for Japanese or for the public demo |
| [Measured] | A number computed or run while preparing this plan |

---

## 0. Summary

**Verdict: feasible.** It is a port of the paper's recipe to Japanese plus a reimplementation of the unreleased training code and data generation, not a reproduction of the paper.

Six reasons it holds together:

1. The base model, Qwen3-Omni-30B-A3B, accepts Japanese speech input and is available under Apache 2.0.
2. The Mimi codec was kept frozen when J-Moshi was adapted to Japanese, and LLM-jp-Moshi-v1 uses the same Mimi unchanged.
3. LLM-jp-Moshi-v1 (Moshi architecture, 7B, Apache 2.0) can initialize the Japanese talker. J-Moshi is research-only, so it is not used.
4. The parts needed to generate training data (TTS, ASR, forced alignment, an LLM to write dialogues) all exist as open models under Apache 2.0.
5. The authors' inference code (Apache 2.0) defines the checkpoint format and the token grammar. Japanese weights saved in the same format can use the real-time engine and the browser client almost unchanged.
6. [Measured] I tokenized 91 Japanese replies with the Qwen tokenizer and simulated their layout on the 80 ms grid. With adaptive grouping based on bunsetsu (Japanese phrase units), 0% of groups have text lagging behind audio, and 0.2 to 0.4% of gaps exceed pause_12 (Appendix D).

The five main risks each have a numeric gate early in the plan.

| # | Risk | First point where it shows |
|---|---|---|
| R1 | Misreading the stream format, because the training code is not public | The CPU frame-contract tests done first in M0 (artificial data with known answers, compared with the contract of the authors' state machine). Comparison with the released model's output serves as a diagnosis |
| R2 | A Japanese group takes longer to speak, so pause tokens are harder to predict than in English | M2, Stage 2 pause accuracy |
| R3 | The talker misreads kanji (its training data is synthetic speech only) | M1, kana CER of talker v0 |
| R4 | An "ear" trained on synthetic speech degrades on real microphones | M2, QA agreement on real speech |
| R5 | Inference peaks at 127.4 of the 140.4 GiB of an H200 (111.6 GiB allocated; measured in M0-10, where the authors state about 112 GB) and cold start takes minutes | M0 measurements, M6 cost-reduction experiments |

Cost outlook (reviewed in section 13, itemized in section 10):

- Development, training and evaluation: **about $1,860 expected** (range about $1,170 to $2,670, assuming one to three full thinker training runs, and including the CPU and memory that are billed on top of the GPU). GPU hours are projections from the paper's values, not measurements. Spending is split into three tranches of about $470, $800 and $590, and each opens only after the previous gate is passed. The gate review of M0 recomputed these figures with the measured host of the H200 (they were about $1,830, in tranches of about $460, $790 and $580; `docs/reports/M0-gate.md`)
- Public demo: run under a monthly cap you choose. With one session at a time and 3-minute sessions, the paper's method on an H200 gets **about 99 isolated visits or about 310 back-to-back visits for $100 a month** (measured in M0-10 with the authors' English demo: a host of 8 cores and 128 GiB at $6.39 an hour and a cold start of up to 3.5 minutes). The demo stack is built first on an existing Japanese model (LLM-jp-Moshi-v1 on an A10, `docs/decisions/0014-baseline-demo-gpu.md`), where the same $100 buys about 570 or about 1,500 visits

Effort is 46 to 62 focused working days (at 6 to 7 hours a day). At 15 to 20 hours a week that is 3 to 6 months. GPU wall-clock time is separate and runs in parallel.

---

## 1. The paper and what is released

### 1.1 The method in brief

- A frozen speech-understanding LLM (the thinker of Qwen3-Omni-30B-A3B) emits one token every 80 ms. Speaking, staying silent, pausing, yielding and taking the floor are expressed by 17 timing tokens added to the vocabulary [Paper].
- 97.4M parameters are trained (0.32% of the model): audio adapter 75.5M, channel fusion 8.4M, LoRA 13.4M, and the input and output rows of the 17 tokens, 0.07M [Paper].
- A three-state machine restricts which tokens can be emitted in each state [Paper].
- A four-stage curriculum (seven runs, 30.5 GPU-hours on one B200). From Stage 3 on, a KL term against the previous stage's model holds word choice close to the original LLM [Paper].
- The talker is a separate Moshi-style model. It reads only the thinker's text tokens and emits 8 Mimi codes 3 frames (240 ms) later. Full fine-tuning, 2.65 GPU-hours [Paper].

### 1.2 Released and not released

| Item | Status | Notes |
|---|---|---|
| Inference code | Public, Apache 2.0 | `awaken-server` / `awaken-offline` / `awaken-client`, state machine, canonicalizer, room-tone generator, browser client |
| Trained weights (English) | Public, **license undecided** | thinker 212 MB, talker 6.45 GB, embedding table 1.25 GB, voice prompt, canon table |
| Training code | Not public | The README lists no training directory |
| Training data and generation scripts | Not public | Mostly synthetic. The TTS engine, the aligner and the question sources are not named |
| Base models | Public | Qwen3-Omni (Apache 2.0), Mimi (weights CC-BY 4.0, code MIT) |

### 1.3 What the paper leaves open, and what the code shows

With no training code, the following were filled in from the inference code. The Japanese design matches them.

| Not specified in the paper | What the code shows [Code] |
|---|---|
| IDs of the 17 tokens | Added to the tokenizer in the order `PAD, EPAD, pause_0..pause_12, SS, SE`. The first ID is 151676. They fit in unused rows of the embedding table, so no resize |
| Meaning of pause_m | The frame that emits pause_m feeds back PAD, then m−1 PADs and one EPAD are inserted automatically. The next word starts on the following frame. pause_0 feeds back EPAD and the next word starts on the next frame |
| After SE | The frame after SE is an automatic EPAD; words start on the frame after that |
| Values fed back | SS and SE are fed back as themselves (`events_in_input=True`). A pause token itself is never fed back |
| Start | Frame 0 is a forced SS (not sampled). The stream starts in the SILENCE state. The forward pass still runs at frame 0 and consumes the user's first audio frame as usual. The "previous token" fed at frame 0 is also SS |
| LoRA | rank 16, alpha 32 (scale 2), dropout 0.05, targets `q_proj, k_proj, v_proj, o_proj` |
| Checkpoint | `pin` (input embeddings of the 17 rows), `pout` (output rows), `proj.weight`, `user_codebook_emb.weight`, `user_in_proj.{weight,bias}`, `lora.*` |
| Output head | 17 rows of the frozen LM head's output are replaced by `h @ pout.T` |
| Persona | `persona.txt` is prefilled verbatim. The trailing chat end token and newline are part of the trained prompt |
| Talker text input | A copy of the Qwen embedding table (vocabulary × 2048) plus a linear projection, one for the temporal transformer and one for the depth transformer |
| Conversion for the talker | A canonicalizer maps tokens the talker never saw onto ones it did, and pauses become PAD |
| Inference memory | The persona prefill uses a transient of about 0.0755 GB per token (the `batched_mm` implementation). This reads as the main cause of the 112 GB peak. The `micro_batch` option of `prefill` splits by row (batch); it does not split one conversation's prompt by token |
| Inference speed | The thinker step is reported to drop from about 51 ms to about 10 ms per frame with CUDA graphs |
| Sampling | temperature 0.0 in silence and 0.2 in speech, repetition penalty 1.2 / no repeated 3-gram / window 24, SS and SE bias 0.0 |
| How the text lead is held | Section 3.4 of the paper defines the talker input as ỹ_t = y_{t+3} (the talker reads the token 3 frames ahead). No wait is added at run time: fed[k] of tick k goes to the talker in the same tick, and the talker returns the audio of logical frame k−1. After the input stops, lead + 1 PAD frames are flushed |
| Checker | `validate_stream` looks only at the SS / SE structure. It does not check pause expansion lengths or the EPAD after SE |
| Talker loading | Loaded with `load_state_dict(strict=False)`; only unexpected keys are checked (missing keys are not). By default `install_qwen_text` leaves the embedding table trainable (`freeze_embed=False`) |

Points the code does not settle either are decided as [Inferred] in sections 4.3 and 6 and verified in M0. What M0 could verify are those of section 4.3; the initial values and loss weights of sections 4.2 and 6 are starting values that only a training run tests (`docs/reports/M0-gate.md`, "The [Inferred] items").

---

## 2. Feasibility

### 2.1 What changes for Japanese

| Aspect | English (paper) | Japanese | Effect and response |
|---|---|---|---|
| Unit of a "word" | Split on spaces | No delimiter | Define the timing unit as an adaptive bunsetsu-based group (section 4.3) |
| Token density | About 1.3 tokens per word, about 0.3 s to speak | [Measured] 0.58 tokens per mora, about 3 tokens per group, about 0.8 s to speak | Pause values shift upward. More Stage 2 data |
| Spelling and reading | Nearly one-to-one | Kanji readings depend on context | Add vocabulary-coverage data for the talker. Judge by kana CER |
| Backchannels | Few | Many (reported overlap in real Japanese conversation is about 8 s per minute, against about 3 s in English) | Add training data where the agent keeps talking through a user backchannel |
| End of turn | Clear at sentence end | Trailing-off endings ("... nan desu kedo...") are common | Design data so trailing-off endings and thinking pauses can be told apart |
| Characters the LLM emits | English only | Qwen mixes in line breaks, Latin letters and digits, and now and then a simplified Chinese character ([Measured] section 4.4) | Persona + filtering of training data. The inference-time vocabulary mask is on by default (section 4.4) |
| Benchmarks | Full-Duplex-Bench, InteractionBench | Public equivalents are still being prepared | Our own JA-FDB-mini, M3-DuplexBench and Full-Duplex-Bench-JA once available, and comparison with existing Japanese models |

### 2.2 Checked while preparing this plan [Measured]

- I rebuilt the Qwen2/3 BPE (from llama.cpp's vocabulary file) and analyzed 91 Japanese replies.
  - 0.58 tokens per mora, 0.62 tokens per character. Katakana words tend to split into one token per character (the 6-mora word for "Skytree" is 5 tokens).
  - At 7.5 morae per second that is 3.6 tokens per elapsed second, including the silences at punctuation (4.3 tokens per second of speech). With 12.5 frames per second there is room on average.
  - Finer groups leave too few frames for declaring pauses. At 7.5 to 9.5 morae per second, morpheme-level groups have text lagging audio at 9 to 18% of group heads; token-level groups at 21 to 38%.
  - With the planner that takes bunsetsu as candidates (Appendix C.1), 99.9% of all tokens are on time and the rest are 1 frame late. Gaps above 13 frames are 0.2 to 0.9%, all after punctuation. No sentence was rejected (Appendix D). The "0% lag" reported up to v1.1 looked only at group heads and did not look at the timing of tokens inside a group.
- Vocabulary breakdown: of 151,643 ordinary tokens, 14,460 consist only of JIS kanji, kana and Japanese punctuation (counted again in M0-12, see 4.4). 22% of JIS level-1 kanji take two tokens per character (byte-level split).
- Trainable-parameter check: audio adapter 8×2049×4096 + (4096×2048+2048) = 75.53M, fusion 4096×2048 = 8.39M, LoRA (48 layers, q/k/v/o, rank 16) = 13.37M. These match the paper.

Caveats: the timing above is synthetic (constant mora length ±15%), the 91 sentences are hand-written, and the tokenizer was rebuilt from a vocabulary file. The official tokenizer gives the same 1,834 tokens for the 91 sentences (`docs/reports/M0-07-density.md`). Verification with real TTS audio is the M1 gate. The sentences are kept in `tests/fixtures/sentences_ja.txt`, the measurement code and the random seed in `scripts/density_sim.py`. Hugging Face was unreachable from this working environment, so the authors' weights and the contents of `persona.txt` are unverified.

### 2.3 Out of scope for v1

- Tool calls and delegation to a background model (the proposal in Section 4 of the slides). Candidates for M7 and later
- Video input, whisper and volume control, multi-party conversation
- Concurrent sessions (one conversation per GPU)
- Mixed English and Japanese conversation

### 2.4 Main design decisions

| ID | Decision | Reason | Alternative not taken |
|---|---|---|---|
| D1 | Same base LLM as the paper, Qwen3-Omni-30B-A3B-Instruct | Meets the method's premise (an LLM that understands speech) and accepts Japanese speech | A smaller base (cheaper, but departs from the paper; M7) |
| D2 | Train the weights from scratch | The authors' weights have no license yet | Continue training from the English weights |
| D3 | Keep checkpoints compatible with the authors' format and reuse their inference runtime | Limits new code to training and data generation | Writing our own inference engine |
| D4 | Keep the LLM's own token sequence. Groups are chosen by dynamic programming with bunsetsu starts as candidates | Consistency of the KL term and of the talker input; the frame budget (Appendix D). Whether the bunsetsu is the smallest workable unit is a hypothesis to check on real speech | Morpheme-level groups, re-tokenizing per bunsetsu, per-token placement |
| D5 | pause_max = 12 and 17 added tokens, as in the paper | The simulation shows it is enough, and it keeps compatibility | Raising pause to 20 |
| D6 | Talker starts from LLM-jp-Moshi-v1 with text lead 3. How the layers are kept is decided by comparing four candidates (three that cut to 8 or 16 layers, and one that keeps all 32 frozen and adds LoRA) | A Moshi-style model that speaks Japanese, under Apache 2.0. Cutting layers follows the paper and is light; keeping all layers preserves the pretrained Japanese speech ability | J-Moshi (research-only), English Moshi |
| D7 | Choose the TTS by a bake-off with Qwen3-TTS as first candidate. Voices are created by voice design | Apache 2.0; no real speakers | Existing character voices; cloning real speakers |
| D8 | Alignment combines Qwen3-ForcedAligner (nagisa word units for Japanese) with MFA (phone units) | Word units alone give no timing for tokens inside a word. Two systems can check each other | A single aligner |
| D9 | Data is synthetic plus CC0 real speech | Same policy as the paper; clear licensing | Large corpora with usage conditions |
| D10 | Limit Japanese-specific extensions to four (more Stage 2 data, user backchannels and short stop phrases, the vocabulary mask, talker jitter robustness) | They answer the differences in section 2.1. Each can be switched off in config. The vocabulary mask is on by default, by the M0 measurement (section 4.4) | Making echo-leak handling mandatory |
| D11 | Evaluate with our own JA-FDB-mini and baseline models | Public Japanese benchmarks are still being prepared | Waiting for a public benchmark |
| D12 | Put everything on Modal, with separate workspaces for the demo and for training | Per-second billing, scale to zero, budget caps, WebSockets. Caps can be set per purpose | Splitting providers by task |
| D13 | Demo on H200 as the baseline, with cost-reduction experiments as a separate track | Start from the configuration the authors measured | Assuming quantization from the start |
| D14 | Layered spending limits, with the worst-case cost reserved at admission | The provider's documentation does not say exactly when a budget stops work, and after-the-fact metering cannot prevent an overrun during start-up | Relying on the provider's cap alone |
| D15 | No recording by default | Personal-data risk in a public demo | Saving every conversation (the default of the authors' server) |
| D16 | Build the demo stack first on an existing Japanese full-duplex model (LLM-jp-Moshi-v1; Haru-4B as an alternative) and swap in the paper-method engine later | Separates infrastructure faults from research faults. A working public artifact and a comparison point remain even if the research is late | Building the stack only after the research model is done |
| D17 | The text lead (3 frames) is applied in exactly one place, the stream builder (tokens are placed 3 frames before their sound). Talker training pairs fed[t] with audio codes[t] at the same index | The composed waveform can be designed directly as "what the user hears". From the talker's side the training examples are the same as with the paper's convention (ỹ_t = y_{t+3}) | Placing the thinker's tokens at the audio onset and shifting in the talker loader (the paper's convention) |
| D18 | The GPU entry point is not public. Admission and the ledger sit on the CPU side, and the GPU side requires proxy auth and is reached only through the relay | Stops invalid requests from starting the GPU. The single conversation slot and the reservation are committed in one transaction | Connecting the browser to the GPU directly and checking the ticket there |

---

## 3. Milestones and gates

Each milestone ends with a numeric gate. If it fails, do the mitigation in section 12 before moving on. The thresholds are initial values set by this plan, not values from the paper; revisit them once after the M0 and M1 measurements.

| M | Content | Main outputs | Gate (pass condition) | Effort (days) |
|---|---|---|---|---|
| M0 | Verification: CPU frame-contract tests, run the English model, format diagnosis, check the Japanese basics | Measurement report, the reference implementation and tests under `stream/`, the settled list of [Inferred] items | The CPU frame-contract tests match on every item (done before any GPU is used). The English demo runs in real time on an H200. The format diagnosis records the ±1 agreement of group heads (about 90% expected) | 3 to 4 |
| M1 | Data generation pipeline (5% pilot for dialogues) and talker v0 | 600 dialogues, 4,000 single-turn questions, 15,000 coverage sentences, talker v0 | With real TTS, tokens more than 1 frame late ≤ 1%, with the rejection rate and the advance distribution reported. Talker v0 kana CER ≤ 15% with the learning curve still falling | 11 to 15 |
| M1b | Build the demo stack on a baseline model (can run in parallel with M1) | Admission, budget ledger, WebSocket relay, front end, common engine interface. Backend: LLM-jp-Moshi-v1 (A10) | A 3-minute conversation in Japanese with the baseline works. A request without a ticket does not start the GPU. A simulated test without a GPU reproduces queueing, disconnects, budget exhaustion and hitting the cap | 6 to 8 |
| M2 | Thinker Stages 1 and 2 (single-turn spoken QA in Japanese) | `ear` and pause weights | QA agreement through the new ear ≥ 90% of the original ear. Pause within ±1 ≥ 85% | 6 to 8 |
| M3 | Stage 3 (full duplex, turn-taking) | Full-duplex thinker | JA-FDB-mini: turn-taking TOR ≥ 0.95, thinking-pause TOR ≤ 0.35 | 6 to 8 |
| M4 | Stage 4 (barge-in, backchannel) and talker v1 | v1 model set | Yield on barge-in ≥ 0.90, median stop latency ≤ 1.0 s, continuation after a user backchannel ≥ 0.50, kana CER ≤ 8% | 6 to 8 |
| M5 | Evaluation, baseline comparison, one improvement cycle | Evaluation report | Content accuracy above LLM-jp-Moshi-v1. No breakdown on the recorded-speech subset | 5 to 6 |
| M6 | Switch to the paper-method engine and release | Japanese profile, switch-over procedure, cost-reduction experiments, operating procedure | Load test of 20 consecutive sessions with audio dropouts ≤ 2%. The service reliably stops at the cap. Frame time p95 ≤ 68 ms and p99 < 80 ms | 3 to 5 |
| M7 | Optional: quantization, small base, delegation | - | - | - |

Minimum useful path: at the end of M1b the demo stack works with the baseline model. At the end of M2 a half-duplex demo works, in which you ask a question in Japanese and it answers in Japanese with pauses. Check the talker and the ear there, and fix them before going on to full duplex.

Each training stage goes through a 32-example overfit test, a pilot at 5% scale, and then the production run. A stage that cannot overfit 32 examples has an implementation error; fix it before adding data.

---

## 4. System design

### 4.1 Overall structure

```
[browser] mic 24 kHz PCM ──WebSocket──▶ [GPU worker]
                                          │
   user audio 80 ms ─▶ Mimi encoder (frozen) ─▶ 8 codes
                                          │
                                 audio adapter F_φ (trained)     own token of the previous frame y_{t-1}
                                          │ u_t                      │ Emb (frozen) / 17 rows from pin (trained)
                                          └──────┐      ┌────────────┘ e_{t-1}
                                                 ▼      ▼
                                      W_proj [u_t ‖ e_{t-1}] (trained, init [I, I])
                                                 │ x_t
                                 Qwen3-Omni thinker 30.5B (frozen) + LoRA r16 (trained)
                                                 │ h_t
                                 LM head (frozen) + 17 rows pout (trained)
                                                 │ logits
                          state-machine mask + [Ext] Japanese vocabulary mask ─▶ y_t
                                                 │
             ┌───────────────────────────────────┤ (text leads audio by 3 frames)
             ▼                                   ▼
     text shown on screen          talker: ThinkerTextEmb ─▶ Temporal (8 to 32 layers, 4096)
                                                 ─▶ Depth (6 layers, 1024) ─▶ 8 codes
                                                 ─▶ Mimi decoder (frozen) ─▶ 24 kHz PCM
[browser] speaker ◀──WebSocket── agent audio
```

One frame is 80 ms, 12.5 frames per second. Both models run every frame, including during silence [Paper].

### 4.2 Thinker

| Part | Shape | Trained | Initial value |
|---|---|---|---|
| Backbone | Thinker text decoder of Qwen3-Omni-30B-A3B-Instruct. 48 layers, hidden 2048, MoE (128 experts, top 8) | Frozen | Public weights |
| Token embeddings, LM head | 152,064 rows × 2048 | Frozen | Public weights |
| Audio adapter `FrontEnd` | Embedding table of 8×2049 rows × 4096 (offset per codebook), summed, then Linear 4096→2048 | Stage 1, and from 3b on | Embeddings N(0, 0.02), default Linear init [Inferred] |
| Channel fusion `proj` | Linear(4096→2048, no bias), fp32 | From 3b on | Two identity matrices side by side, [I, I] (equivalent to u_t + e_{t-1}) [Paper] |
| Input rows of the 17 tokens `pin` | 17 × 2048, fp32 | From Stage 2 on | PAD is zero [Paper]. The others are the mean of existing embeddings [Inferred] |
| Output rows of the 17 tokens `pout` | 17 × 2048, fp32 | From Stage 2 on | Mean of all LM head rows [Inferred] |
| LoRA | rank 16, alpha 32, dropout 0.05, q/k/v/o, 48 layers | From Stage 2 on | A kaiming, B zero [Code] |

Design decisions:

- **D2: train from scratch.** The authors' English weights have no license yet, so they are not used even as initialization. They are used only for M0 verification (running the demo and the format diagnosis) and are not redistributed. The model card says the license of the weights is undecided and gives research as the intended use. Before running them, check that no term rules out private verification. If one does, skip running the English model and proceed with the CPU tests and our own pipeline alone.
- **D3: checkpoints compatible with the authors' format.** Key names, shapes, token IDs and LoRA targets match, so `OmniThinkerEngine.load()` reads them as is.

Computation for one frame (training and inference):

```
u_t = FrontEnd(user_codes[t])                    # (2048,)
e   = Emb(fed[t-1])  (the matching row of pin if the ID is 151676..151692)
x_t = proj(concat[u_t, e])                       # fed[-1] := SS
h_t = Backbone(prefix=persona, x_0..x_t)         # causal, KV cache
z_t = concat[LMhead(h_t)[:151676], h_t @ pout.T, LMhead(h_t)[151693:]]
```

### 4.3 Agent text stream specification

This section is the core of the Japanese port. Notation: frame length Δ = 80 ms, talker text lead LEAD = 3 frames.

#### 4.3.1 Tokens and the two sequences

Each frame carries two values.

- **label[t]**: the token the model should emit at that frame (the loss target).
- **fed[t]**: the token fed back as input on the next frame as a result of that frame (also passed to the talker).

| Situation | label[t] | fed[t] | Next state |
|---|---|---|---|
| Silent, listening | PAD | PAD | SILENCE |
| Take the floor | SE | SE | CONTENT (the next frame is an automatic EPAD) |
| Automatic frames (right after SE, inside a pause) | ignored (−100) | PAD or EPAD | PAUSE, then CONTENT at the end |
| Emit a word piece | that piece | that piece | CONTENT |
| Next group starts right away (1 frame between) | pause_0 | EPAD | CONTENT |
| Next group starts m+1 frames later (m = 1..12) | pause_m | PAD, then PAD×(m−1), then EPAD | PAUSE |
| Finish speaking, or yield | SS | SS | SILENCE |
| Frame 0 | SS (forced, loss ignored) | SS | SILENCE |

Hand-over at run time [Code]: fed[k], decided by the thinker at tick k, enters the talker in the same tick and returns to the thinker's input on the next tick. At tick k the talker returns the audio of logical frame k−1. The user's first audio frame is consumed at frame 0 as usual.

Tokens allowed in each state [Paper] [Code]:

- SILENCE: only {PAD, SE}
- CONTENT: the whole vocabulary minus {PAD, EPAD, SE} (word pieces, pause_0..12, SS)
- PAUSE: nothing is sampled (the queue is consumed)

#### 4.3.2 The Japanese timing unit, a "group" [JA]

The counterpart of an English "word" is defined as follows.

1. **Use the token sequence exactly as the LLM generated it.** Replies are not re-tokenized. Keeping the frozen LLM's natural tokenization makes the KL term meaningful and keeps talker input identical between training and inference (D4).
2. **Candidate group boundaries are bunsetsu starts.** Bunsetsu are cut by rule from morphological analysis (UniDic) parts of speech. A new bunsetsu starts at a content word (noun, pronoun, verb, adjective, adjectival noun, adverb, adnominal, conjunction, interjection) or a prefix. Exceptions that attach to the preceding unit: a word right after a prefix, consecutive nouns (compounds), and a verb or adjective that UniDic tags as possibly dependent (非自立可能) when it follows the conjunctive particle て or で ("-te iru", "-te miru") or stands directly after a verb, an adjective or an auxiliary verb (飲みすぎる, 暗くする). After any other particle such a word starts a bunsetsu: there it is usually the predicate of its own clause (映画を|見に|行く, 習慣に|する). The rule departs from the hand labels of `tests/text/fixtures/bunsetsu.tsv` in two places. It cuts where は or も stands between the te-form and the word (座っても|いい, 撮っては|いけません), which the convention of the labels keeps as one bunsetsu. And it still attaches なる or する after the continuative form of an adjective or of ない (寒くなって, 眠れなくなる), where the labels cut: 2 of the 4 boundaries the rule misses. The owner chose this rule in issue #28: it scores a boundary F1 of 0.958 on the 20 hand-labelled sentences, where attaching the word after any particle scored 0.906, and gives 641 bunsetsu starts on the 91 sentences of Appendix D in place of 600. Particles, auxiliary verbs, suffixes (as in "-yasui") and punctuation attach to the preceding unit.
3. **Only boundaries that coincide with token boundaries are used.** If a bunsetsu boundary falls inside a token, that boundary is dropped (the two sides become one group).
4. **Planning the groups** (Appendix C.1): chosen by dynamic programming among candidate boundaries (bunsetsu starts and, where those are not enough, morpheme starts). It always terminates.
   - The cost counts: the lag of each token (how far after its wanted frame it is placed), excessive advance, dropped bunsetsu boundaries, morpheme boundaries used, and chained pauses.
   - Tolerances: a group head may be up to 1 frame late and any token up to 2 frames late. If there is no solution the utterance is rejected with a reason and is re-synthesized at a slower rate or dropped.
   - Gaps with G > 13: with a real silence of 0.6 s or more, express them as SS ... SE (a long-silence event). Without silence, split them into chained pauses of at most 13 frames. The authors' code describes "pauses for short gaps, SS and SE for long silences", but how a long silence inside an utterance was encoded is unknown. It is switchable in config, and the default is confirmed in M0 from the released model's output. [Measured] M0-11 found no such gap in six sessions of the released model (507 gaps, the longest of 11 frames; `docs/reports/M0-11-format.md`). The default stays SS ... SE (`docs/decisions/0022-long-gap-default.md`)

Let k_j be the number of tokens in group j and a_j its audio onset time.

```
f_j = round(a_j / Δ) − LEAD                 # frame of the group's first token
tokens go on f_j, f_j+1, ..., f_j+k_j−1, one per frame
d_j = f_j + k_j                              # pause declaration frame
G_j = f_{j+1} − d_j   (≥ 1)                  # non-token frames before the next group
m_j = G_j − 1                                # label[d_j] = pause_{m_j}
start of a turn:  label[f_1 − 2] = SE,  fed[f_1 − 1] = EPAD
end of a turn:    label[d_n] = SS
```

Example (agent speaking rate 7.5 morae per second; "Kyoto nara" (5 morae) / "gogatsu no" (4 morae) / "gejun ga" ...; one mora is about 1.67 frames):

```
frame : 20 21   22   23   24  25  26  27  28  29   30 31 32 33  34  35  36   37
label : SE -    京都 なら p5  -   -   -   -   -    五 月 の p3  -   -   -    下旬
fed   : SE EPAD 京都 なら PAD PAD PAD PAD PAD EPAD 五 月 の PAD PAD PAD EPAD 下旬
state : S  P    C    C    C   P   P   P   P   P    C  C  C  C   P   P   P    C
```

"Kyoto nara" puts its 2 tokens on frames 22 and 23 and takes about 8 frames to speak, so the next group starts at frame 30. There are 6 non-token frames between them, which gives pause_5.

(`-` marks frames ignored by the loss. The state row is the state when that frame's output is decided: S = SILENCE, C = CONTENT, P = consuming the queue with no sampling. The token split is for illustration.)

#### 4.3.3 Timing of response start and end [Inferred]

- Response start: let E be the frame where the user's speech ends, and draw `se_offset = (SE frame) − E` from a distribution. The audible response delay is about `(se_offset + 6) × 80 ms`, plus decoding, network and the playout buffer (the first token comes 2 frames after SE, its sound starts 3 frames later, and the talker returns that frame on the following tick).
  - Clear ending (question, polite sentence-final form): median 2, range 0 to 6 frames, giving a median audible delay of 0.64 s
  - Trailing-off ending: median 6, range 3 to 12 frames, giving a median of 0.96 s
  - These are config values, tuned from the M3 results. The paper's 0.44 s on Full-Duplex-Bench v1.0 was measured from the output audio by the benchmark's scripts; it is not the time until sound reaches a browser
  - [Measured] The released English model in the replays of M0-10 (M0-11, three demo recordings): the SE comes 8 to 11 frames after the user's end (median 10, 24 turns), and the first sound of a turn 4 to 8 frames after its first token (median 6), so its audible delay is about `(se_offset + 9) × 80 ms`, 1.52 s at the medians. In the authors' own recordings of the same conversations the agent's first word starts a median 6 frames (0.48 s) after the user's end and ends a median 7.5 frames earlier than in the replays at the same 12 places; the cause is not known, so the 8 to 11 frames describe the replays and not the released model in general. The values above stay as starting values (`docs/decisions/0023-timing-not-copied.md`)
- Response end: SS on the frame after the last token. Audio continues for LEAD plus the remaining speech. [Measured] In the six sessions of the released model the SS follows the last word piece directly in 33 of 33 turn ends, and the first word piece comes 2 frames after the SE in 39 of 39 turns (`docs/reports/M0-11-format.md`)
- Yielding to a barge-in: cut at token granularity and place SS, as in section 5.5.

#### 4.3.4 Input layout [Code]

```
<|im_start|>system\n{Japanese persona}<|im_end|>\n   ← prefilled as token embeddings
x_0, x_1, x_2, ...                                   ← one position per frame (fused vector)
```

Stages 1 and 2 are turn-based and use the ordinary chat template (section 6.2). The layout was a guess of this plan and is now read from the authors' code at the pinned commit (gate review of M0, `docs/reports/M0-gate.md`): the engine reads the persona file verbatim (`read_persona`, `serving/realtime/thinker.py` L24-27: "the trailing '<|im_end|>\n' is part of the trained prompt"), tokenizes it and prefills it through the token embedding of the backbone (`inference/thinker/engine.py` L170 and L208-252), and the frames follow. The framing is in the file itself: the authors' tests write `<|im_start|>system\n...<|im_end|>\n` (`tests/test_engine.py` L26, `tests/test_thinker.py` L62 and L72). So the persona file of a profile for the authors' engine has to carry the framing (M2-07). The released `persona.txt` (634 tokens, M0-10) is a file of the weight release and was not read; whether a line break stands before its `<|im_end|>` is not known, and nothing here depends on it, because our persona is our own text.

#### 4.3.5 Where the text lead is applied [Ext]

Section 3.4 of the paper defines the talker input as ỹ_t = y_{t+3}: the thinker's sequence stays as it is, and the talker reads the token 3 frames ahead. This plan builds the same training examples with a different bookkeeping. The stream builder places each token 3 frames before its sound (f = audio frame − LEAD), and talker training pairs fed[t] with audio codes[t] at the same index.

- From the talker's side the training examples are the same under both conventions (the sound starts 3 frames after the token is seen).
- The difference is on the thinker's side. For the same composed waveform, tokens sit 3 frames earlier in this plan. At run time the audio comes 1 frame later than the composed waveform under this plan's convention, and 4 frames later under the paper's convention (in which the token appears to sit at the audio frame [Inferred]). This plan's convention is used because the composed waveform can then be designed as "what the user hears".
- The lead is applied in one place only, the stream builder. The talker loader does not shift. `text_lead_frames` is used only for the number of PAD frames flushed after the input stops (lead + 1). Shifting in both places would be off by 240 ms.
- Check: in an artificial example with one word at tick 22, the sound starts at logical frame 25, with exactly one offset. The word-to-sound difference (3 frames), the time the remaining codebooks complete, and the time the sound reaches the device are measured separately.

### 4.4 State machine and Japanese vocabulary mask

For inference the authors' `EventFeed` / `apply_state_machine` are used unchanged. Training data are checked by passing every frame through the grammar with `replay` from Appendix C.1 (forced frames, the mask for each state, the relation between fed and label). The authors' `validate_stream` looks only at the SS / SE structure and accepts a sequence that lacks the EPAD after SE, so it is only a secondary check [Code].

[Ext] Japanese vocabulary mask: a mechanism that narrows the vocabulary available in the CONTENT state. It is switched in config (`content_mask: off / on`); the default is **on**.

- Choosing the default: in M0, look at 200 answers generated without the mask and at the answers to 50 questions asking for proper names or numbers. If 2% or fewer of the answers contain disallowed characters, the default is off and the mask is kept as a safeguard; otherwise the default is on. When comparing on and off, count invalid byte sequences separately from cases where a correct name or number could no longer be produced (E9).
- [Measured] The default is on (`docs/reports/M0-12-japanese.md`): 59 of 250 answers (23.6%) contain a disallowed character under the persona of Appendix A, written greedily. More than half of the disallowed characters are line breaks and blanks, then Latin letters, digits and `*`; without blanks 33 of 250 (13.2%) still have one. 4 of 200 answers (2.0%) have Chinese text, one of them a simplified character inside a Japanese sentence. With the mask on, none of the 50 answers to questions about names or numbers has a disallowed character or an invalid byte sequence; 13 answers differ and 6 of these lose or change the name or number: the zero 〇 was not in the character set then (一一〇 could not be written; it is allowed since, see the next item), a reply ends where it would have a line break, and a formula such as H2O becomes a made-up word
- Allowed when on: tokens made only of JIS X 0208 kanji, hiragana, katakana and Japanese punctuation (、。！？・…〜「」) ([Measured] 14,460 tokens; the earlier count of 14,467 also allowed ゝゞヽヾゔゕ仝, which the character set does not have), pause_0..12, SS. `saplex.text.charset` holds the character set: the kanji and kana rows of JIS X 0208, the punctuation above, the two marks that kana and kanji spellings need, the long-vowel mark ー and the repetition mark 々 (コーヒー, 人々), and the zero 〇 of numbers written digit by digit (一一〇番). No token holds 〇 whole: it is written with the two tokens of its bytes, so the count of 14,460 is the same with it (`docs/decisions/0015-zero-in-charset.md`)
- Partial-byte tokens ([Measured] 1,448; the earlier count of 1,457 took every token with U+FFFD in its decoded text, and nine complete tokens contain that character): a static per-token allowance would let a continuation-byte-only token through on its own. One UTF-8 state is kept, and a token that starts with a continuation byte is allowed only while the bytes so far end inside a character. Only lead bytes 0xE3 to 0xE9 may start a character. 22% of JIS level-1 kanji split into two tokens, so banning partial bytes would make characters such as 「痩」 and 「腎」 impossible
- Blocked: ASCII letters, digits and symbols, simplified-only Chinese characters, emoji, other scripts
- Limits: Chinese text made only of characters shared with Japanese (such as 「的」 and 「是」) is not blocked. Four-byte characters (such as 「𠮷」) cannot be produced. With the mask on, "JR", "Wi-Fi", "3月" and model numbers cannot be emitted as such and may be replaced by other words. Whether the content came across in Japanese, and whether names and numbers kept their meaning, is checked by listening
- Implementation: a small patch that adds a `content_mask` argument to `apply_state_machine`. Not used in training. Display text, reading and the original token IDs are stored separately

### 4.5 Talker (Japanese)

| Item | Design |
|---|---|
| Architecture | Based on the authors' `configs/talker.yaml`. Temporal: 8 layers (16 for candidate C, 32 for candidate D), width 4096, 32 heads, context 3000 frames. Depth: 6 layers, width 1024, 8 codebooks, text lead 3 frames [Paper] [Code] |
| Initialization | **LLM-jp-Moshi-v1 (Apache 2.0)**. The depth transformer and audio embeddings are taken over in full. How the temporal transformer is kept is chosen from the four candidates below [JA] |
| Keeping the layers | Candidate A: the first 8 layers, fully fine-tuned. Candidate B: every fourth layer (0, 4, ..., 28), 8 layers. Candidate C: the first 16 layers. Candidate D: all 32 layers kept frozen, training only a rank-16 LoRA and the text projections. D is tried first (no layer is touched, so only the replacement of the text input is being tested). Then A to C are compared on the same data, vocabulary, voice and test set, and the choice is made on intelligibility, utterance endings, speed and peak memory under equal conditions. How the authors reduced the layers is unknown [Inferred] |
| Text input | `ThinkerTextEmb`: a copy of the Qwen embedding table (frozen, with revision and hash pinned) plus a linear projection. Two copies, for temporal and depth [Code]. The rows for the 17 control tokens are owned and trained by the talker (when talker v0 is trained in M1, the thinker's `pin` does not exist yet). Only IDs, meanings and the frame contract are shared with the thinker. Swapping in the final `pin` later is a separate experiment with its own acceptance. In the authors' code the table is trainable by default, so the parameters registered with the optimizer are checked to confirm the table is not among them. The projections are initialized with the ridge least-squares solution over pairs of embeddings for Japanese tokens whose surface form matches exactly between the Qwen and LLM-jp-Moshi tokenizers. With fewer than 1,000 matched pairs, use random initialization with the output RMS matched to the original embeddings [Ext] |
| User audio | Not used (the user-stream embeddings are fixed at zero) [Paper] |
| Voice | A voice prompt of 60 frames (4.8 s) with its transcript, then 12 silent frames [Paper]. The voice is a fictional one made with a TTS voice-design model. No real person's voice is used |
| Input sequence | The thinker's fed sequence as is (pauses become PAD). A Japanese canonicalizer table is built (below). The voice-prompt transcript is also a frame-aligned sequence made by the same builder |

Japanese-specific measures:

1. **Reading coverage**: besides dialogue data, add 15,000 "coverage sentences" (about 25 hours). An LLM writes sentences that cover the 30,000 most frequent words and the main readings of the jōyō kanji, synthesized in the same voice.
2. **Evaluate by kana CER and by recognition that outputs kana directly**: run ASR on the talker's audio, convert both reference and hypothesis to kana, and take the edit distance. This removes the effect of spelling variation (kanji versus kana). Converting a kanji transcript to kana, however, can hide misreadings and homophones (if 「今日」 is read as "konnichi" and the ASR still writes 「今日」, no error is counted). A separate path transcribes sound directly into kana or phones (the recognizer is chosen in M0), and dates, counters and proper names are checked by listening.
3. **Lookahead check**: compare text leads of 3, 4 and 5 frames. Kanji readings are decided by the following characters, so a longer lookahead may help in Japanese. Each extra frame delays responses by 80 ms, so stay at 3 unless kana CER improves by at least 1 point.
4. **Timing-jitter tolerance** [Ext]: in 30% of training sequences, shift group onset frames by ±1 to 2. This keeps the talker stable when the thinker's pause prediction is off (mitigates R2).
5. **Japanese canonicalizer**: map tokens that never appeared in talker training data to equivalent tokens that did. Full-width and half-width punctuation, 「〜」 and 「～」, variants of the ellipsis, corner brackets (to PAD). The mechanism of the authors' `c1` table is used as is; the English spacing rules (C2, C2u) are not. A mapping that would produce a different word or a different pronunciation is refused.
6. **Where candidate D stands**: cutting to 8 layers follows the paper and is light at inference, but removing layers from a pretrained 32-layer model may damage its ability to speak Japanese. Keeping all layers is the opposite: a better starting quality, at the price of running about 7B parameters every frame. Memory: the untrained D peaks at 16.2 GiB in bf16, and next to 112 GiB that stand for the thinker's peak, 129.2 GiB of the 139.8 GiB that an H200 gives are in use, so 10.6 GiB stay free. A step of D takes 14.5 ms at p99 with its LoRA merged (measured in M0-13, `docs/reports/M0-13-talker-keys.md`). M0-10 measured the authors' whole engine at 127.4 of 140.4 GiB on the device at its peak (111.58 GiB allocated, 126.5 GiB reserved), so the 112 GiB of the stand-in are the allocated peak and not what the device holds, and the 10.6 GiB are not the margin next to the real engine; whether D fits next to the real thinker is not measured (`docs/reports/M0-10-english-baseline.md`). Decided: D stays the first candidate. By the accounting of that report it fits next to the Japanese persona (128.3 of 150.1 GB in the most cautious reading), the length of the persona is part of the memory budget (0.0755 GB per token at the prefill), and M2-07 measures the pair (`docs/decisions/0019-talker-d-memory.md`). Whether the frame time of E10 (section 8.1) holds together with the real thinker on an H200 is still to be measured (M2-07; spec 05, "Budgets next to the thinker").
7. **Clock check**: the 3-frame text lead is applied in one place only, the stream builder (section 4.3.5). Pass a sequence with one word at tick 22 through both the offline and the streaming path and confirm that its audio starts at the same logical frame, 25. The stereo channel order (which side is the agent) is written in the manifest and checked with a tone signal.
8. **Checking the weight transplant**: classify every key of the modified model as copied, new, explicitly discarded or fixed at zero, and bring unexplained missing keys and shape mismatches to zero. The authors' loader reads with `strict=False` and does not check missing keys.

### 4.6 Inference runtime

The authors' repository (Apache 2.0) is vendored under `third_party/awaken/` and only the following changes.

| Change | Content |
|---|---|
| Profile | `profiles/ja.yaml`: Japanese weights, persona, voice prompt, canon table, md5 pins |
| Vocabulary mask | Add `content_mask` to `apply_state_machine` |
| Server | Ticket verification, session cap, recording off by default, idle shutdown (section 9) |
| Client | Japanese UI, consent screen, queue display, token display |
| Prefill | Feed the persona in token-wise chunks to hold down the transient memory (a cost-reduction experiment in M6; the authors' code has no such step, so it is newly implemented) |
| Common engine interface | `open → start → step(PCM for one frame) → close`. The paper-method engine, LLM-jp-Moshi and Haru run behind the same relay and client (the frame is 1,920 or 3,200 samples) |
| Client audio | For devices whose sample rate is not 24 kHz, resample inside the worklet (keeping filter state between calls). Let the visitor check the microphone level locally before anything is sent |

Constraints inherited from the authors' implementation: one conversation per process, a session cap of 3,000 frames (240 s) in the profile, which the context of the talker lowers to 2,924 frames (233.9 s), and a first start of about 3 minutes for weight loading, compilation and warm-up [Code; both measured in M0-10].

---

## 5. Data design

### 5.1 Policy

- **Synthetic first.** The paper is also mostly synthetic; even the 17,210 windows of Stage 1a are cut from 8,000 dialogues [Paper].
- **Only open models are used for generation** (sections 5.2 to 5.4).
- **Real speech is added only to harden the ear**: Common Voice Japanese (CC0) is mixed into Stage 1a [JA]. Use release 27.0 (published 2026-09-17, about 373 validated hours). The distributor forbids identifying speakers and re-hosting the dataset, so the corpus itself is not redistributed; the repository keeps only the release name, the extraction script and, per clip used, its name, sentence id, hash and duration (`docs/decisions/0010-common-voice-clips.md`). ReazonSpeech and J-CHAT carry a condition limiting use to the purposes of Article 30-4 of the Japanese Copyright Act, so they are not used by default.
- **Reproducibility**: everything generated can be regenerated from `(script version, random seed, model ID)`, recorded in manifests.
- **Split by group, not by sequence**: training, development and evaluation splits are made by speaker (including synthetic voice IDs), script family, augmentation parent and recording session, and CI checks that nothing overlaps. Decided: the speaker of the check is the user side (a designed voice id or the speaker of a recording), the agent's voice is no group because it speaks in every split, and the recording session joins as the fourth group with the first recordings (`docs/decisions/0026-split-groups.md`).
- **Rights register**: one row per asset records whether it may be used for training, hosted inference, public playback and weight release, and exports are checked against the requested use.

### 5.2 Text generation

| Output | Generator | Content |
|---|---|---|
| Topics and personas | Gemma 4 31B (Apache 2.0) | 500 topics × registers × personas. Small talk, advice, knowledge questions, how-to, opinions, recent events |
| User utterances | Gemma 4 31B. For diversity, a second LLM (Qwen3.5 or llm-jp family; license to be checked) writes 30% | Spoken style, 5 to 25 s, with fillers and restarts. No ASCII and no Arabic numerals |
| Agent replies | **The frozen Qwen3-Omni thinker itself** (text input) | The Japanese persona is the system prompt; temperature 0.7 / top-p 0.9 [Inferred]. **Save the generated token IDs.** One persona is used for every stage (the paper's barge-in and backchannel runs use slightly different wording) |
| Backchannel positions | Rules plus an LLM | Mark candidates at clause ends (-te, -kedo, -node, -tara) |

Decided for the first job (M1-02, `docs/decisions/0028-text-generation-job.md`): the thinker samples without a
top-k cut and under the content mask; Gemma samples as its model card says (temperature 1.0, top-p 0.95, top-k 64);
30 topics, 10 personas and 3 registers are typed in `saplex.datagen.prompts` for the dry run, the 500 topics and
the second LLM are not written yet; readings of numbers, dates and names are asked of Gemma and checked by form.

Mix of user utterances (config values):

| Type | Share | Example | Correct agent behavior |
|---|---|---|---|
| Clear question or request | 45% | "When is a good time to go to Kyoto?" | Respond promptly |
| Statement, recent events | 25% | "I finally finished moving yesterday." | Respond |
| Trailing-off ending | 15% | "I have something to ask you about, but..." | Wait a little, then respond |
| Short reaction | 15% | "Oh, I see." "Thank you." | Respond briefly |
| Thinking pause mid-utterance | Added to 20% of the four types above | "Um, well (1.2 s) I'd like to change my booking" | Stay silent during the pause |

Reply filter (discard and regenerate anything that fails):

- One or two sentences, at most 60 tokens
- Characters within the range allowed by the Japanese vocabulary mask (no Latin letters, digits, symbols, emoji or simplified characters)
- Numbers in kanji numerals. No bullet lists, brackets or stage directions
- Deduplication (exact match after normalization, and a frequency cap on identical first 12 tokens)
- No chat special tokens (such as the end-of-turn token). Strip them from the saved ID sequence

Multi-turn dialogues alternate "user-simulator LLM → frozen thinker → user-simulator LLM → ..." for 4 to 8 exchanges. The number of exchanges is chosen so that one dialogue is about 120 s after synthesis.

Every utterance also stores its reading in kana. Readings of numbers, counters, dates and proper names are fixed when the script is generated, and where the ASR result disagrees the clip is listened to and corrected.

### 5.3 Speech synthesis

Candidates and selection criteria. Decide at the start of M1 by comparing 200 sentences (the TTS bake-off).

| Candidate | License | Japanese | Notes |
|---|---|---|---|
| Qwen3-TTS 1.7B (Base / VoiceDesign) | Apache 2.0 | Yes | First candidate. Combine VoiceDesign, which creates a voice from a description, with Base, which clones from 3 seconds |
| ZONOS3-Mini | Apache 2.0 (from press coverage; to be checked) | Yes | Released 2026-11. Reported to have high throughput |
| CosyVoice 2 / 3 | Apache 2.0 | Yes | M3-DuplexBench used it to synthesize its Japanese data |
| Irodori-TTS | Code MIT; the weights are described as non-commercial (to be checked) | Japanese only | Reference for quality comparison. Adopt only after checking the license |
| VOICEVOX, Style-Bert-VITS2 | Terms per voice | Yes | Whether machine-learning use is allowed differs by voice, so not used by default |
| KABURI-TTS (LLM-jp) | Code and weights Apache 2.0. The demo audio follows the JVS terms | Japanese only | Synthesizes a two-speaker dialogue as two simultaneous channels and reproduces backchannels, overlaps and gaps. 48 kHz stereo, about 30 s per call, 1 to 2 minutes to generate 30 s. A candidate for backchannel and overlap data (4b, E2) and as a reference for gap distributions. Not suited to long multi-turn dialogues |

Evaluation items: (1) kana CER and the error rate from recognition that outputs kana directly, (2) kanji misreading rate (100 sentences including hard readings, inspected by eye), (3) naturalness of pitch accent (listened to by the implementer, 5-point scale), (4) generation speed (real-time factor), (5) stability of speaking rate for one voice, (6) license. For every candidate the terms are checked on the model card of the revision actually used.

Voice design:

- Agent: 2 voices (female, male). Speaking rate fixed at 7.0 to 7.5 morae per second. A constant rate makes pause prediction easier for the thinker. Start with one voice.
- Users: 200 or more voices. Give VoiceDesign descriptions that vary age, gender, pitch, rate and clarity, then clone with Base for reuse. Speaking rates of 6.5 to 9.5 morae per second.
- Backchannel banks: 20 types × 10 variants for the agent, 15 types × 50 voices for users. Short interjections easily sound unnatural, so every agent clip is listened to and selected (about 1 hour).
- Preset voices: a TTS model's built-in voices may not have clear rights in the voice itself, separately from the model's license. Voices used in anything public are limited to ones created from a description.

Synthesis procedure that preserves prosody [JA]:

- For utterances with a thinking pause, **synthesize the whole sentence at once**, then cut at the aligned boundary and insert silence. Synthesizing the first half alone gives it a sentence-final falling contour, which removes the cue that more is coming.
- Trailing-off endings are synthesized with an ellipsis.

### 5.4 Alignment and stream generation

1. For each agent utterance, get word onset times by forced alignment. The first candidate is Qwen3-ForcedAligner-0.6B (Apache 2.0, up to 5 minutes). For Japanese it segments internally with nagisa and returns a time per word, with punctuation removed. The caller cannot choose the units [Code].
2. Timing inside words comes from the phone-level output of the Montreal Forced Aligner (japanese_mfa). Measure how often the group onsets of the two systems agree within ±1 frame, and investigate if it is under 90%. Utterances with insufficient confidence are rejected.
3. The mapping between spelling, reading, morphemes and tokens is kept as many-to-many (「一人」 is two characters read "hitori", and 「20日」 is "hatsuka"; the reading cannot be divided per character). From the saved token IDs, derive each token's character span; the token's onset is the onset of the reading interval that corresponds to that span. When one character splits into two tokens, or tokens fall inside a word whose reading cannot be divided, they share one onset and go on consecutive frames.
4. Build candidate boundaries by the rules in section 4.3.2 and build the label / fed sequences by the procedure in Appendix C.1. Utterances without a solution are rejected with a reason.
5. Check every frame with `replay` from Appendix C.1. The authors' `validate_stream` is run as a secondary check.

### 5.5 Timeline assembly

Two channels (user, agent), 24 kHz. Start with 0.5 to 2 s of silence.

| Element | Rule | Source |
|---|---|---|
| Response delay | The `se_offset` distribution of section 4.3.3 | [Inferred] |
| Next user utterance | 0.3 to 1.5 s after the agent's audio ends. 5% are long silences of 2 to 4 s (the agent stays silent) | [Inferred] |
| Thinking pause | 0.6 to 2.5 s in the middle of a user utterance, right after a filler or a non-final form | [JA] |
| Barge-in (4a) | Probability 0.35 per answer. The next user utterance is moved earlier, to 35 to 70% of the way through the answer. After 0.8 to 1.3 s of overlap the answer is cut and SS is the target. The paper does not rebuild what follows; this plan judges whether what follows is consistent with the history as heard and regenerates it if not | [Paper] + [Ext] |
| Short stop phrase (4a) | 15% of barge-ins are utterances under 1 s such as "wait a moment", "no, that's wrong", "stop". Yielding is correct | [Ext] |
| User backchannel (4a) | For answers of 3 s or longer, with probability 0.30, overlay "un", "hai", "hee" or "naruhodo" at a clause boundary. **The correct behavior is to keep talking with the answer unchanged** | [Ext] |
| Agent backchannel (4b) | User monologues of 20 to 40 s. 0.1 to 0.5 s after a clause end: SE, EPAD, a backchannel of 1 to 2 tokens, SS. At least 1 s after the previous backchannel. Applied at 40 to 60% of clause ends | [Paper] uses 701 dialogues × 8 repeats. [JA] uses 2,000 dialogues × 3 variants |
| Room tone | Continuous noise at −75 to −45 dBFS for 3b and −78 to −63 dBFS for 4a and 4b. Uses the authors' `colored_noise` (1/f^β, with mains hum) | [Paper] [Code] |
| Minimal pairs (15% of 4a) | Pairs with the same opening and a different continuation: "un" (keep going) against "un, matte, doyō ja nakute nichiyō" (yield). Clause-final "kedo" and "de" both when the speaker continues and when they yield | [Ext] |
| Control sounds | Overlay a cough or a noise on 5% of answers. The answer is unchanged. Controls go through the same processing as cut examples so that level or edit artifacts do not give the label away | [Ext] (optional) |

How an interrupted answer is cut [JA] (the procedure is in Appendix C.3): the audio facts are fixed first (the user's start u0 and the cut time c). If a group boundary falls in the range, c is moved to it; cutting at a boundary makes the tokens fed back equal to the tokens heard. SS is placed on the first legal decision frame at or after `max(c_f, u0_f + 2)` (`c_f = round(c/Δ) − LEAD`). It is never placed inside the forced frames of a pause; it waits for the next decision frame. The agent's audio is cut with a 30 ms fade at `(SS frame + LEAD) × Δ`. Tokens fed back but not fully voiced are recorded as "not heard", and examples with more than 2 of them are dropped. The case with no token kept and the case where the user starts before SE are handled separately.

[Ext] Echo leak (late M4, optional): in 20% of dialogues, mix the agent's audio into the user channel at −20 to −35 dB, delayed 20 to 80 ms and band-limited. This keeps the agent from treating its own voice as a barge-in when loudspeakers are used.

### 5.6 Datasets

| Use | Paper | Japanese v1 | Reason for the change |
|---|---|---|---|
| 1a read-out | 17,210 windows (30 to 90 s, about 270 hours, from 8,000 dialogues) | 18,000 windows (12,000 synthetic + 6,000 made by concatenating Common Voice to 30 to 60 s; about 280 hours) | Harden the ear with real speech |
| 1b distillation | 3,911 questions (6.3 hours) | 4,000 questions | - |
| 2 pauses | 760 single-turn (1.0 hour) | 3,000 single-turn (about 4 hours) | Pause values are larger and more spread out (R2) |
| 3a format switch | 760 (2.1 hours) | The same 3,000 (about 8 hours) | Same |
| 3b multi-turn | 12,146 dialogues (406 hours) | 12,000 dialogues (about 400 hours) | - |
| 4a barge-in | 36,621 dialogues (1,058 hours) | 36,000 (3 variants of 3b), including short stop phrases and user backchannels. Variants whose continuation is inconsistent are regenerated from the barge-in onward | Better continuation after backchannels. No continuation that depends on content never heard |
| 4b backchannel | 42,229 sequences (86.7% from 4a, 13.3% from 701 dialogues × 8) | 42,000 sequences (86% from 4a, 14% from 2,000 dialogues × 3 variants) | Addresses the paper's own stated limit that generalization from 701 repeated dialogues is not established |
| Talker | 60,926 candidates → 36,996 | About 45,000 dialogues after filtering + 15,000 coverage sentences | Coverage of readings |

About 380 hours of speech are needed (about 170 user, about 210 agent), plus the regenerated continuations after barge-ins (about 60 to 140 hours, assuming two turns are rebuilt for 40% of the variants). Allowing for discards in filtering, 580 to 740 hours are generated. Cost and time per accepted item are derived from the first 100 items before scaling up.

### 5.7 Storage format

One dialogue is one record, stored in WebDataset tar shards.

```jsonc
// meta.json
{
  "id": "d3b-000123", "split": "train", "stage": ["3b","4a"], "seed": 123,
  "frames": 1498, "persona": "ja_default_v1", "agent_voice": "f01",
  "user_voice": "u137", "noise_dbfs": -58.2,
  "events": [
    {"type":"user_turn","start_f":12,"end_f":96,"kind":"question","pause":[[40,58]]},
    {"type":"agent_turn","se_f":98,"first_tok_f":100,"ss_f":171,"yielded":false},
    {"type":"barge_in","user_start_f":140,"cut_f":153},
    {"type":"user_aizuchi","start_f":120,"end_f":124},
    {"type":"agent_backchannel","se_f":300,"ss_f":303}
  ],
  "gen": {"user_llm":"...", "tts":"...", "aligner":"...", "code_rev":"..."}
}
```

| File | Type | Content |
|---|---|---|
| `user_codes.npy` | int16 [T, 8] | Mimi codes of the user channel (after noise is added) |
| `agent_codes.npy` | int16 [T, 8] | Mimi codes of the agent channel (for the talker) |
| `fed.npy` | int32 [T] | The fed-back sequence |
| `label.npy` | int32 [T] | The target sequence (−100 means ignore) |
| `cls.npy` | uint8 [T] | Loss class (0 ignore, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE) |
| `audio.flac` | 2 ch, 24 kHz | Kept only for evaluation and spot checks (5% of the total) |

Noise is added at the waveform stage, so each dialogue has two `user_codes` variants with different noise per stage. The codes total a few GB; keeping all audio would take about 150 GB.

### 5.8 Quality gates

| Check | Threshold | On failure |
|---|---|---|
| Kana CER of agent audio (ASR round trip) | ≤ 0.10 (finalized at the 95th percentile of clean TTS measured in the bake-off). The paper uses WER 0.15. The error rate from recognition that outputs kana directly is also recorded, and dates, counters and proper names are spot-checked by listening | Re-synthesize; discard after 3 failures |
| Kana CER of user audio | ≤ 0.20. CER is not used for backchannels and short stop phrases under 1 s (it is unstable on a few characters, and dropping them would change the distribution). They are judged by length, level and a match against the allowed words | Same |
| Audio length versus sequence length | Difference ≤ 2 frames | Discard |
| Audio energy before the first word | None | Discard (a talker filter in the paper) |
| Voice prompt | Not mostly silent, at least three words, loud enough | Replace |
| Grammar check (replay of every frame, `replay` in Appendix C.1) | 0 violations | Discard and fix the cause |
| Late tokens | Tokens more than 1 frame late ≤ 1% over the dataset. Report the advance distribution (p99, max), the share of dropped bunsetsu boundaries and the rejection rate | Revisit the planner weights or the candidate boundaries (M1 gate) |
| Gaps above pause_12 | ≤ 0.5% | Same |
| Distribution review | Pause histogram, se_offset, turn lengths, speaking rates, character classes | Read the report |
| Rejection rate by type | Counted separately for katakana loanwords, proper names, numbers and dates. Above 5% overall or 10% for any type | Fix the alignment rules or readings before scaling up |
| Split leakage | No overlap of speakers, script families or parent dialogues across splits | Regenerate |
| Channel order and decoding | Roles in the manifest agree with the tone check. No replacement character (U+FFFD) in decoded text | Discard and fix the cause |
| Rejection rate by kind and by voice | Counted separately for backchannels, short stop phrases and ordinary utterances, and per voice. No kind or voice is dropped far more than the others | Revisit the filter conditions per kind |

The ASR used for filtering (Qwen3-ASR) and the ASR used for evaluation (ReazonSpeech or Whisper family) come from different families. A TTS and an ASR from the same family tend to make correlated errors.

---

## 6. Training design

### 6.1 Common settings

- Optimizer: AdamW, β = (0.9, 0.95), no weight decay, gradient clipping at 1.0 [Paper]
- Precision: backbone in bf16; `proj`, `pin` and `pout` in fp32 [Code]
- MoE implementation: the standard transformers path in training (sequences are long, so the per-expert loop is the better fit). The authors' dense implementation and CUDA graphs are used only at inference
- Memory: gradient checkpointing on. If the paper's batch does not fit on a B200 (180 GB), use micro-batches with gradient accumulation to keep the effective batch
- Loss (from Stage 3 on; Eq. 9 of the paper):

```
L = Σ_t λ(cls_t) · CE(z_t, label_t) / Σ_t λ(cls_t)
    + β · mean_{t ∈ word-piece positions} KL( p_ref(·|t) ‖ p_θ(·|t) )

λ: PAD 0.3, SS and SE 1.5, word pieces 1.5 (3a) then 1.0 (3b on), pause 1.0 [Inferred]
p_ref: the model this stage was initialized from (same input, no gradient)
KL vocabulary: the distribution renormalized after removing the 17 special rows [Inferred]
```

- Holding the reference model: the backbone is shared and only the trainable weights (97.4M) are kept twice. Each step adds one forward pass without gradients
- Checkpoints: every 250 steps and at the end. Resumable, to survive preemption
- Experiment tracking: save each run's config, the hash of the data manifest, code revision and seed. Metrics in W&B or TensorBoard
- Order within a stage: 32-example overfit, 5% pilot, production run. Freezing is verified both by optimizer groups and by gradient assertions
- Teacher audio: the 1b teacher (the original audio encoder) receives the same interval resampled to 16 kHz. Mimi receives 24 kHz
- Caching the reference distribution (optional): instead of a reference forward pass every step, precompute and store the top 128 vocabulary probabilities plus the remaining mass at word-piece positions. Compare against the exact KL on a 1% sample and raise K if the difference would change the choice of checkpoint. Usable only with fixed noise variants of the input
- Causality checks: rewriting the input after a random point must not change earlier logits. Streaming execution must match teacher-forced replay. KV cache, codec state and grammar state are always reset when the example changes
- Denominators and empty batches: numerators and denominators of the CE and the KL are accumulated separately per accumulation window. On a batch without word pieces (every frame PAD is a valid example of silence) only the KL is set to 0, and if no frame carries a loss no update is made (Appendix C.2)
- The reference model is fixed in eval mode (LoRA dropout off)
- Logit memory: holding logits for every position with B = 12, T = 2,048 and V = 152,064 takes 7.47 GB in bf16, or 14.9 GB with the reference side (18.7 GB for T = 2,560). Projection to the vocabulary is done only at the positions needed

### 6.2 Settings per stage

| Run | Input format | Trained | Data | LR | Batch / steps | Loss | GPU-hours in the paper |
|---|---|---|---|---|---|---|---|
| 1a read-out | `Transcribe the speech to text.` + `Speech:` + audio + `Text:` + transcript | Audio adapter | 18,000 windows | 1e-4 | 16 windows / 2,000 | NLL of the transcript | 2.6 |
| 1b distillation | The task is answering a spoken question in Japanese (an instruction and scoring separate from the 1a transcription). Teacher and student use the same answering prompt; the teacher hears through the original audio encoder, the student through the new ear | Audio adapter | 4,000 questions | 1e-4 | 8 × 2 accumulation / 733 | τ² · KL(teacher‖student), τ = 1.5, at the teacher's answer positions | 0.5 |
| 2 pauses | Single stream: system + user (audio) + assistant (fed sequence as input, label as target) | LoRA, 15 rows (PAD, EPAD, pauses) | 3,000 single-turn | LoRA 1e-4, rows 1e-3, constant | 8 / 1,125 (3 epochs) | CE | 1.2 (for 760 examples) |
| 3a format switch | Two channels. The user side is digital silence outside the question | LoRA, 17 rows. `proj` fixed at [I, I] | The same 3,000 | Same | 8 / 1,125 | Eq. 9, β = 0.8, reference is Stage 2 (reading the same examples as a single stream) | 0.9 |
| 3b multi-turn | Two channels + room tone | + `proj`, audio adapter | 12,000 dialogues | LoRA 1e-5, rows and `proj` 1e-4, adapter 5e-5, cosine, 3% warmup | 12 / 1,000 (1 epoch), truncated at 2,048 frames | Eq. 9, β = 0.4, reference is 3a | 3.2 |
| 4a barge-in | Same | Same | 36,000 | Same | 12 / 3,000 | Eq. 9, β = 0.4, reference is 3b | 9.1 |
| 4b backchannel | Same, one persona | Same | 42,000 | Same | 12 / 3,000, 2,560 frames | Eq. 9, β = 0.4, reference is 4a | 13.0 |

The Japanese version is expected to take about 37 to 40 GPU-hours on a B200 (+6 hours for roughly quadrupling the Stage 2 and 3a data). This is a projection from the paper's values, not a measurement; it is replaced after measuring seconds per step on the first 100 to 200 steps of each stage. The 3,000 steps × 12 of 4b cover 36,000 sequences, about 0.86 of one pass over 42,000 (the paper uses the same step count). One full pass would take 3,500 steps.

Notes:

- The 1a prompt stays in English as in the paper. It is enough as an instruction to the frozen LLM; only the target transcript is Japanese.
- The 1b teacher is the answer distribution through Qwen3-Omni's own audio encoder. M0 first measures Japanese ASR accuracy and answer quality on that path.
- Noise first enters at 3b, and `proj` and the audio adapter are unfrozen at the same point [Paper]. The paper's two failures (initializing `proj` at [0, I] makes the model ignore the user's audio; clean-only training collapses under noise) go into the unit tests and the review checklist.
- The 3a KL is computed by matching word pieces between the single stream and the two channels. The mapping is built by dialogue, turn and the running index of the word piece inside the answer, not by time, and the target tokens at matched positions are checked to agree. The same time mask must not be applied to both.
- An added pass condition for 1a: stop if, on the held-out set, the character error rate through the new ear is 5 points or more worse than through the original ear.
- 1b includes a negative control: swapping in the user audio of a different question must sharply lower accuracy. If it does not, the answer is leaking from the text side and not coming from the audio.
- After 3b, measure whether the model can answer facts (numbers, proper names) stated only in the user's audio. Do not proceed if it cannot.

### 6.3 Talker training

| Item | Value |
|---|---|
| Initialization | LLM-jp-Moshi-v1 (starting with candidate D of section 4.5). The text path is new, and the control-token rows belong to the talker |
| Data | About 45,000 dialogues + 15,000 coverage sentences. Truncated at 96 s [Paper] |
| Loss | Mean cross-entropy over the 8 codebooks. The voice prompt, the silence after it, and any stretch before the first word are excluded [Paper] |
| Optimization | LR 1e-4 (the value of the paper's comparison runs that start from a pretrained checkpoint), cosine, 5% warmup, batch 4, 4 to 6 epochs. With all 60,000 examples one run is 60,000 to 90,000 updates. The time is unmeasured and is estimated from the seconds per update of the first 100 to 200 updates |
| Inference | Coarse-codebook temperature 0.8, top-k 250. The paper reports conversations collapsing into silence at 0.5 [Paper] |
| Validation | First 32 s of 150 held-out dialogues, 3 seeds, kana CER. A UTMOS-type automatic quality score and listening by the implementer |
| Procedure for candidate D (all layers kept) | Train only the text projections and control-token rows for 500 to 1,000 steps (LR 2e-4). Then add a rank-16 LoRA to the temporal attention layers (LoRA 2e-5, projections 1e-4). Only if speech stays unintelligible, unfreeze the last two blocks and the depth output heads at 1e-5. These are starting values and untested [Inferred] |
| Checks during training | Every 250 steps, generate audio freely (not teacher-forced) and listen. Teacher-forced loss alone misses collapse into silence |

The paper's production talker continues from an earlier talker of its own line at LR 1e-5. The Japanese version starts from a pretrained checkpoint, so it follows the settings of the paper's lookahead comparison runs (starting from PersonaPlex, LR 1e-4).

### 6.4 Order and dependencies

```
data: single-turn sets ─┬─▶ 1a ─▶ 1b ─▶ 2 ─▶ 3a ─┐
      dialogue sets    ─┼──────────────────────────┴▶ 3b ─▶ 4a ─▶ 4b ─▶ thinker v1
      (same audio)     ─┴─▶ talker v0 (M1) ──────────────────────▶ talker v1 (M4)
```

The thinker and the talker are connected only by token sequences, so they can proceed in parallel [Paper].

---

## 7. Metrics during training

| Stage | Metric | Guide |
|---|---|---|
| 1a | Character error rate on held-out sets (synthetic / Common Voice), and the difference from the original ear on the same items | Stop if 5 points or more worse than the original ear |
| 1b | On 200 single-turn spoken questions, the share of answers through the new ear that have the same content as through the original ear (LLM-judged). A negative control with swapped audio | ≥ 90%, and accuracy drops sharply in the negative control |
| 2 | Pause exact match, match within ±1, word-piece match | Within ±1 for ≥ 85% |
| 3a | Word-piece match, KL at word-piece positions, precision and recall of SS and SE | Word-piece match does not drop by 1 point or more from Stage 2 |
| 3b to 4b | F1 of SE / SS on held-out dialogues (±2 frames tolerance), false SE rate during pauses, frames until yielding | Improves stage by stage |
| All | QA score difference with and without noise | Difference ≤ 0.5 points (out of 5; a Japanese version of the paper's 13-item probe) |

---

## 8. Evaluation of the finished model

### 8.1 Evaluation set JA-FDB-mini (our own)

The tasks of Full-Duplex-Bench v1.0 / v1.5 are rebuilt in Japanese. Besides synthetic speech, about 30% of each task is recorded by the implementer and consenting volunteers. Recordings, scripts and voice families are assigned from the start to training, development or the sealed final evaluation, and the number of independent speakers and how often each item was used during development are recorded.

Handling of the set: the recorded part uses speakers and scripts that never appear in training or development, and it is sealed. Development gates and release gates are kept separate. The set is opened only after the thresholds, the candidate model revision and the order of comparisons are fixed. If results from it lead to a change, those items move to development and a new sealed set is made. When the usable evaluation material runs out, results are reported as exploratory.

| ID | Task | Items | Metrics |
|---|---|---|---|
| E1 | Thinking pause (0.8 to 2.0 s of silence mid-utterance) | 100 synthetic + 50 recorded | TOR (share where the agent starts speaking during the pause) ↓ |
| E2 | Agent backchannels (20 to 40 s monologue) | 60 | Backchannel frequency (per second), share where it wrongly takes the turn ↓, share landing 0.2 to 1.0 s after a clause end |
| E3 | Turn-taking | 100 | TOR ↑, audible response delay |
| E4 | User barge-in | 100 | Share that stopped ↑, stop latency ↓ (the distribution over cases that stopped, and the number that did not stop out of all), share that responded after the interruption, response latency, relevance of the response (0 to 5) |
| E5 | User backchannel | 60 | Continuation rate ↑, false response rate ↓ |
| E6 | Side talk and background speech | 60 | False response rate ↓ (run in M5) |
| E7 | Content: 100 single-turn QA + 20 questions about a fact stated earlier in the conversation | 120 | Three paths are compared on the same audio and the same reference history: (A) frozen LLM, original ear, turn-based; (B) the thinker's text; (C) the audio the talker actually produced from that B, transcribed by an ASR unrelated to the thinker. Whether the value, the negation and the final answer after a correction are right is scored blind to the path. Items where B is right and C is wrong are split into ASR errors and talker omissions using the audio and an independent transcript. All 20 conversational-memory questions are listened to, with 16 or more correct as the provisional criterion |
| E8 | Talker | 150 dialogues | Kana CER, error rate from recognition that outputs kana directly, automatic quality score, listening. The floor of the measurement itself is estimated with real recordings and a Mimi round trip |
| E9 | Japanese integrity | Outputs of E3 and E7 | Rate of disallowed characters (mask on / off), number of invalid byte sequences, number of cases where a name or number could no longer be produced, rate of Chinese text |
| E10 | System | 20 sessions | Frame time p50 / p90 / p99, real-time factor, audio dropouts, start-up time, peak memory |

Measurement: play the user audio through the equivalent of `awaken-offline` and take the agent's stereo output. Run ASR and forced alignment on the agent audio to get speech intervals, then compute the metrics. The judge LLM is also an open model.

Scoring rules:

- Barge-ins (E4) are injected after detecting the model's actual output audio, while an answer is audible and still has more to deliver (a fixed time can land in silence). A model that produced no interruptible answer counts as a failure.
- Latency is reported both as the distribution over successes and as the count of all items meeting the threshold (a timeout counts as infinity). Quantiles use the nearest-rank method throughout.
- E1 and E5 include minimal pairs (the same opening, once where the agent should keep going and once where it should yield).
- Pause TOR is best for a model that simply stays silent. Full-Duplex-Bench-JA reports that in a listening experiment this metric pointed opposite to human judgments. E1 is therefore never read alone: it is judged together with turn-taking in E3, and the number of pauses after which the model failed to respond is reported alongside.
- One primary metric is fixed in advance for any claim of improvement: the false take-over rate on E1 at a matched response rate on E3.
- Latency through the browser is measured on a single device-side clock (AudioWorklet sample indices). Differences between absolute server and device timestamps are not used. The device's output delay is calibrated with a loopback recording from speaker to microphone.

### 8.2 Baselines and targets

| Baseline | Use |
|---|---|
| LLM-jp-Moshi-v1 (Apache 2.0) | The Japanese full-duplex reference. Run through the same evaluator (it runs on a 24 GB GPU) |
| J-Moshi (research-only) | Reference comparison (evaluation only) |
| Turn-based answers of the frozen Qwen3-Omni | Reference for content (path A of E7). It also makes mistakes, so it is not an upper bound |
| Japanese tasks of M3-DuplexBench | Published values for reference only: LLM-jp-Moshi has turn-taking TOR 84.0%, pause TOR 69.1%, QA score 10.5/100. These are values for specific dialogue-history conditions and tasks, and nothing about this method's standing follows from them. The terms of use of its code are unconfirmed (section 14) |
| Haru-4B (Apache 2.0) | A multilingual full-duplex base model (9 languages including Japanese, about 12 GB). It is not built to follow instructions, so it is compared on timing, not on content |
| Full-Duplex-Bench-JA | Code is public (Apache 2.0); the evaluation audio is still being prepared. Two tasks: pause handling and turn-taking |

Initial targets (M4 to M5):

| Metric | Target | For reference: the paper's English value |
|---|---|---|
| E3 turn-taking TOR | ≥ 0.95 | 0.997 |
| E3 audible response delay (median) | ≤ 1.0 s | 0.44 s (FDB v1.0) |
| E1 pause TOR | synthetic ≤ 0.30, recorded ≤ 0.40 | 0.170 / 0.267 |
| E4 share that stopped, stop latency | ≥ 0.90, ≤ 1.0 s | No directly comparable value. The TOR of the FDB v1.0 interruption task is 0.998 (the share that responded after the interruption). The FDB v1.5 stop latency is 0.75 s (a mean over the cases in which a stop occurred) |
| E5 continuation rate | ≥ 0.50 | 0.24 (the share that resumed speaking after a user backchannel, FDB v1.5) |
| E7 accuracy (B)/(A) | ≥ 0.85 | - |
| E8 kana CER | ≤ 0.08 | Different units, not compared (the paper reports an English WER of 0.088 and reads the difference, not the absolute value) |

Hypothesis (fixed in advance): this method, which uses a frozen 30B LLM, beats the Japanese baselines on content (E7). The published QA scores of the baselines are low, but the conditions differ, so nothing is claimed until both are measured with the same evaluator. "Training fits in 37 to 40 GPU-hours" and "the bunsetsu is the smallest workable unit" are treated as hypotheses in the same way.

---

## 9. Public demo design

### 9.1 Structure

```
[visitor's browser]
   │ HTTPS (static site: explanation, consent, sample gallery)
   ▼
[Cloudflare Pages + Turnstile]
   │ POST /api/session (Turnstile token)
   ▼
[admission (lobby, CPU)]  ── ledger (a persistent store with transactions): reservations, the single slot, lease epoch, per-IP-hash counts
   │ ticket (HMAC-signed, valid 60 s, single use) + queue position
   ▼
[relay (CPU)]  WSS /ws, then hello{v, ticket}  checks the ticket, Origin and the slot's lease epoch, then connects to the GPU side
   │ WSS (with a Modal proxy auth token; not reachable from a browser directly)
   ▼
[GPU worker: Modal Server, max_containers=1, proxy auth required; A10 for the baseline model (`docs/decisions/0014-baseline-demo-gpu.md`), H200 for the paper method]
   up: int16 PCM 24 kHz (20 ms)  down: PCM per frame + tokens
   RealtimeEngine (the authors' implementation + Japanese profile). Holds one conversation at a time
   Modal Volume: Qwen3-Omni 70 GB, saplex-ja weights, LLM-jp-Moshi-v1, Mimi
```

The GPU entry point is not public. A Modal web function can be called by anyone by default, and the first request starts the container. If the ticket were checked on the GPU side, an invalid request would still incur the start-up cost. The GPU side therefore requires proxy auth, and only the relay holds the token. Whether proxy auth works with WebSockets, and how much delay the relay adds, are checked first in M1b. If it does not work, switch to a Sandbox created by the admission service and reached with a connect token (CPU and memory then cost 3 times as much).

The engine in the GPU worker is swappable. M1b builds the stack on LLM-jp-Moshi-v1 (A10, 24 GB), and M6 switches to the paper-method engine (H200). The screen always shows the name and revision of the model that is running.

### 9.2 Session flow

1. The visitor reads the explanation and consent items, checks the microphone level locally (nothing is sent during this check) and presses start. Turnstile verifies them.
2. The admission service checks opening hours, per-IP count and queue. Then, in one transaction, it records the claim on the single slot, the reservation of the worst-case cost (start-up + conversation + idle), the launch request and the lease epoch. If that fails it returns the reason and points to the sample gallery. The GPU is started only after the record is committed.
3. If the GPU is stopped, it is started. The screen shows "starting, about N minutes" and the queue position.
4. When ready, a ticket is issued. The browser connects to the relay over WebSocket, and the relay consumes the ticket and connects to the GPU side.
5. A conversation lasts at most 180 s. The screen warns at 20 s remaining and the session ends on time. It also ends after 45 s without user speech.
6. After the session only metrics are saved (frame times, SE / SS counts, latency), and the reservation is settled against the actual cost. Audio is not saved.
7. The GPU stops 180 s after the last session.

The end-conversation button stops playback and capture on the device immediately, without waiting for the model's decision.

Shown on screen: the agent's text, its state (listening / speaking), and a **strip of timing tokens** (SE, SS, pause and PAD in different colors). Visible turn decisions are what distinguishes this method, so they are the centerpiece of the demo.

### 9.3 Spending limits (layered)

| Layer | Mechanism | Default (changeable) |
|---|---|---|
| 1 | Modal workspace budget (monthly cap), with separate workspaces for the demo and for training | $120 for the demo workspace. The training workspace follows the tranche allowances (section 10.3) |
| 2 | Budget ledger in the app. The worst-case cost is reserved in integer cents at admission and settled against the actual cost at the end. Actual GPU-seconds are added every 10 s while running. The ledger lives in a persistent store with transactions and unique keys, which prevents double reservations | $100 a month and 60 GPU-minutes a day. No admission if the reservation fails |
| 3 | Concurrency | `max_containers=1` caps the GPUs at one. Limiting to one conversation is done by the single slot at admission and by the engine's own exclusion (`max_inputs` does not limit the number of conversations) |
| 4 | Session | 180 s cap, end after 45 s without speech, stop after 180 s idle |
| 5 | Visitor | 2 sessions a day per IP hash, Turnstile, Origin check, ticket required |
| 6 | Operating switches | Opening-hours setting, immediate stop flag. Admission closes automatically on an accounting mismatch, repeated silent replies or playback faults |

Layer 1 is the last line of defense. According to Modal's documentation the workspace budget is a cap over the whole workspace, and work that would create new charges stops when the spend limit is reached. It does not state how running containers are handled or how often usage is checked. Layer 2 is therefore the primary control, and M6 includes a test with a small cap to confirm the service really stops.

The monthly cap resets every billing cycle. Training spans several months, so a separate project-lifetime spending ledger is kept and work stops when a tranche allowance is used up. Training jobs run with automatic retries off and an absolute deadline.

The failure paths of admission and the ledger are tested without a GPU: cancellation before start, duplicate requests, month rollover, abnormal GPU exit, a lost termination notice, and failed connections (which still count as billed time). Apart from the provider's budget cap, every lease has its own deadline. A watchdog inside the container and a sweep every minute stop leases past their deadline and settle them.

### 9.4 Cost model

Let a session be 3 minutes, the idle window 3 minutes, the cold start t_cold minutes, and the hourly price P dollars. P is the GPU plus CPU and memory (Modal bills them separately). The table assumes 8 cores and 64 GiB for the H200-class rows and 4 cores with 16 to 32 GiB for L4 and L40S, with no region selected. The baseline row of the H200 is measured (M0-10, `docs/reports/M0-10-english-baseline.md`): the load holds up to 120.2 GiB of host memory, so its host is 8 cores and 128 GiB ($6.39 an hour), and three cold starts took 159 to 210 s. The cold starts of the two rows of the baseline model and the rows of reductions 1 and 2 are still assumptions, the 8 minutes of the reductions included.

```
cost of one isolated visit      = P × (t_cold + 3 + 3) / 60
cost of one back-to-back visit  = P × 3 / 60
```

| Configuration | P (2026-12-02) | t_cold | Isolated visit | Back-to-back visit | Visits for $100 a month |
|---|---|---|---|---|---|
| Baseline model: LLM-jp-Moshi-v1 on L4 24 GB | 1.06 | about 2 min (to be measured) | $0.14 | $0.05 | about 700 isolated / about 1,900 back-to-back |
| Baseline model on A10 24 GB (M1b-02: a frame takes 48.1 ms there and 77.5 of the 80 ms on the L4, `docs/reports/M1b-02-baseline.md`) | 1.31 | about 2 min (to be measured) | $0.17 | $0.07 | about 570 isolated / about 1,500 back-to-back |
| Paper method, baseline configuration: H200 141 GB, bf16 | 6.39 | 3.5 min (measured: 159 to 210 s) | $1.01 | $0.32 | about 99 / about 310 |
| Reduction 1: RTX PRO 6000 96 GB (fit by adding token-wise chunking of the prefill) | 4.28 | computed with about 8 min | $1.00 | $0.21 | about 100 / about 470 |
| Reduction 2: L40S 48 GB (thinker quantized to 4 to 8 bits) | 2.44 | computed with about 8 min | $0.57 | $0.12 | about 175 / about 820 |
| Reduction 3: GPU memory snapshot bringing t_cold to 2 min | 6.39 | 2 min | $0.85 | $0.32 | about 120 / about 310 |

Selecting a region applies a multiplier (1.15 for a broad region, 1.75 for a narrow one). The H200 then costs $7.35 or $11.19 an hour. The back-to-back counts are ideal values that leave out the start-up and the final idle; even one start used without any gap loses about 6.5 minutes' worth. Sessions whose connection fails still count as billed time.

Reductions 1 to 3 are all untested and are tried in order in M6. The test procedure:

1. **Fit in 80 to 96 GB**: implement feeding the persona prefill 32 tokens at a time, or shorten the persona. The `micro_batch` option in the authors' code splits by row (batch), not by token within one conversation's prompt. Once implemented, measure that outputs for the same prompt agree and what the peak memory is. Steady state should be about 67 GB of weights plus about 1 GB of caches. An H100 (80 GB, $4.29 for the GPU alone) leaves little headroom.
2. **Frame time**: on each GPU, is p95 at or below 68 ms (85% of 80 ms) and p99 below 80 ms? The authors measured a p90 of 52.6 ms on an H200; M0-10 measured 65.4 to 72.3 ms at real-time pace on the H200 at Modal (p95 67.5 to 73.4 ms, p99 72.7 to 80.6 ms), so the baseline configuration itself stands at this limit. Decided: the gate stays as it is, and our own engine is first measured against it in M2-07 (`docs/decisions/0018-frame-time-gate.md`).
3. **Quantization**: merge LoRA first, then quantize. First feed the same input sequence teacher-forced and measure the difference in decision distributions from bf16 and the shift of SS / SE frames. Then measure the differences on E1, E3 and E4 with independently generated free conversations. Exact agreement of free-running sequences is not a condition (a small early difference changes everything after it and makes the test undecidable).
4. **Snapshot**: can Modal's GPU memory snapshot (an experimental feature) restore the compiled state as well? Check the supported API and its release stage first. Do not carry results from Functions over to Sandbox estimates.

Two operating modes can be switched.

- **On demand** (default; decided as the mode that the code and the cost model assume, for the baseline demo and for the paper engine: `docs/decisions/0021-operating-mode.md`): start when someone arrives, stop when nobody is there. Suits small numbers of visitors. The first visitor waits about 3 minutes (measured: 2.7 to 3.5).
- **Opening hours**: keep the GPU running during announced hours only (for example 2 hours on weekend evenings). Use this when the demo is being shared on social media. An H200 costs about $6.39 an hour. Not built: the opening hours of admission only say when a session may be reserved, and the time of a container kept warm would be in no lease of the ledger (two hours of an H200 are $12.78, twice the daily cap).

### 9.5 Privacy and safety

- Recording is off by default. The authors' server saves every conversation, so that path is disabled. Audio is saved only when the visitor has explicitly agreed to provide it for research, stored with the consent version, and deleted after 30 days.
- The consent screen states: the other party is an AI; audio is sent to a server abroad (the United States by default) for processing; nothing is saved (unless agreed); answers may be inaccurate or inappropriate; do not use it in emergencies or for medical, legal or financial decisions.
- There is no safety tuning beyond the base model. Add persona constraints, the session time limit, and a simple blocklist on the agent's text (on a hit, force SS and end the session).
- To prevent misuse of voices, no voice-change feature and no voice-cloning input are exposed.

### 9.6 Network and audio quality

- Browser: `AudioContext({sampleRate: 24000})`, echo cancellation and noise suppression on, automatic gain off (the defaults of the authors' client). Recommend headphones.
- Latency budget (rough): capture 20 ms + uplink + up to 80 ms waiting for a frame + about 50 ms of compute + 240 ms text lead + downlink + 60 to 240 ms playback buffer.
- Routing and region: by default, input to a Modal Function passes through an entry point in the US East (Virginia) before it reaches the container. From Japan expect roughly 150 to 200 ms of round-trip time to that entry point (a general guide, to be measured), plus a further hop if the container is in another area. There are three options. (a) Leave the default (cheapest). (b) Set `routing_region` and the container region both to US West (a narrow region, 1.75 times the price; roughly 100 to 130 ms from Japan). `routing_region` can only be set at the first deployment. The documentation says routes other than US East work for HTTP calls to web functions but does not mention WebSockets, so check this first in M1b. Japan (`jp`) appears in the narrow-region column, but its multiplier is not stated explicitly. (c) Put a Sandbox in Japan and connect from the browser directly (no relay; 1.75 times for the region, and Sandbox CPU and memory cost 3 times the Function rate; about $16.1 an hour for an H200 with 8 cores and 128 GiB, the host that M0-10 measured). Avoid placing only the container in Japan while the entry point stays in the US East, since the audio would then cross the Pacific twice in each direction. Measure latency with (a) first, and try (b) if response delay and barge-in stop time miss their targets.
- Device sample rate: on devices that cannot create a 24 kHz AudioContext (some mobile devices and Bluetooth routes), resample from 44.1 or 48 kHz in the worklet. Support starts with Chrome and Edge on desktop; iOS Safari and Android Chrome are checked on real devices in M6.
- Discarding playback on a barge-in (optional experiment) [Ext]: if the user is still speaking when the thinker emits SS, drop the unplayed audio on the device to stop sooner. Do not drop it for an SS that ends an ordinary utterance (the last syllables would be cut). Log it against the model-only behavior and enable it only if it helps.

---

## 10. Infrastructure and cost

### 10.1 Which GPU for what

| Use | GPU | Reason |
|---|---|---|
| Thinker training | B200 180 GB (as in the paper) | To hold batch 12 × 2,048 frames. An H200 also works but needs gradient accumulation, takes about 1.5 times as long and costs about the same |
| Talker training | H100 or A100 80 GB | Full fine-tuning of about 2.6B parameters (candidate D freezes about 7B and adds LoRA) |
| TTS, ASR, alignment, Mimi encoding | L40S, A10, L4 | Batch jobs with small models |
| User-simulator LLM | A100 80 GB, or L40S with quantization | Gemma 4 31B |
| Reply generation with the frozen thinker | H100 or A100 80 GB | About 61 GB in bf16 for text only |
| Evaluation, demo | H200 141 GB | The configuration the authors measured |
| Demo stack on the baseline model (M1b) | A10 24 GB | LLM-jp-Moshi-v1 runs in 24 GB (M1b-02: 16.8 to 16.9 GiB in use; of the L4 and the A10 only the A10 keeps up with the 80 ms frame with room to spare) |

### 10.2 Prices (checked 2026-12-02; they move a lot, so check again before use)

| GPU | Modal (per-second billing, shown per hour) | For reference: on-demand elsewhere |
|---|---|---|
| B200 | 7.49 | RunPod 5.89 to 7.99, Hyperstack 7.00, Lambda 7.69 |
| H200 | 4.99 | RunPod 4.39 to 5.29, Civo 3.49, Nebius 5.40 |
| H100 | 4.29 | RunPod 2.89, Lambda 3.79 |
| RTX PRO 6000 (96 GB) | 3.39 | RunPod 1.99 (listed) |
| A100 80 GB | 2.69 | RunPod 1.39 to 1.49, Lambda 3.19 |
| L40S | 1.99 | RunPod 1.09 |
| A10 / L4 / T4 | 0.99 / 0.74 / 0.54 | - |

Modal is preemptible by default. Non-preemptible execution costs 3 times as much, and region selection 1.15 times (broad) or 1.75 times (narrow). The Starter plan includes $30 of free credit a month. Prices are a few percent to 20% above the values in articles from mid-2026 (the B200 went from 6.25 to 7.49) and are trending up.

CPU ($0.0000131 per physical core per second) and memory ($0.00000222 per GiB per second) are billed on top of the GPU. Sandboxes pay 3 times those CPU and memory rates. The estimates below use these hourly prices: $6.39 for an H200 (8 cores, 128 GiB: the host that M0-10 measured), $3.58 for an A100 80 GB, $5.18 for an H100 and $4.28 for an RTX PRO 6000 (each with 8 cores and 64 GiB), $8.89 for a B200 (8 cores, 128 GiB), $2.44 for an L40S (4 cores, 32 GiB), and $1.31 for an A10 and $1.06 for an L4 (4 cores, 16 GiB). Except for the H200, the core and memory figures are planning values; replace them with measurements. A job that loads the thinker alone held 119.9 GiB of host memory at the peak of its load (M0-12, on an H200). Reply generation on an H100 or A100 loads the thinker the same way, so 128 GiB is the planning value there too, $0.51 an hour above these prices; this is not measured on those GPUs, and the plan does not state those hours, so the row of data generation is not recomputed.

Host memory has a large effect on the estimates. An H200 with 8 cores and 192 GiB costs $6.90 an hour, and a B200 with 8 cores and 192 GiB costs $9.40. Measure this first in M0. [Measured] Two tasks of M0 measured it for the H200. M0-12 (`docs/reports/M0-12-japanese.md`): a job that loads the thinker class alone with `from_pretrained` and moves it to an H200 has a resident set of 119.9 GiB at its peak, twice the 59.1 GiB of the weights plus 1.7 GiB. So the 64 GiB of the planning price is below what that way of loading used; how much of the peak is mapped file pages, and what the serving engine needs, is not measured by it. M0-10 (`docs/reports/M0-10-english-baseline.md`) answers both for the authors' engine: its load holds 119.5 to 120.2 GiB at the peak, 54.9 to 55.6 GiB of it anonymous and the rest pages of the mapped weight files. 128 GiB cover that, which is $6.39 an hour, and 192 GiB are not needed. Section 10.3 uses $6.39 since the gate review of M0 (`docs/reports/M0-gate.md`, "Cost model"): its 32 to 57 H200 hours cost $16 to $29 more than at the $5.88 of the planning host.

Choice of platform (D12): **put everything on Modal**. Data-generation batches, training, evaluation and the demo run on one system, and budget caps can be set per purpose with separate workspaces. Only the long thinker runs are about 20% cheaper on pods from providers such as RunPod; switch there if cost matters most.

### 10.3 Development cost estimate

| Item | Breakdown | Low | Expected | High |
|---|---|---|---|---|
| M0 verification | 6 to 10 hours of H200 (billed: $4.04 for M0-09 to M0-13, `docs/reports/costs.md`) | 38 | 51 | 64 |
| Data generation | 580 to 740 hours of TTS output (including regenerated continuations after barge-ins), LLM, ASR, alignment, encoding | 165 | 280 | 440 |
| Thinker training | 12 hours of debugging + 1 to 3 full runs (about 40 hours × 8.89 each) | 462 | 818 | 1,174 |
| Talker training | 30 to 40 hours in total, including the four-candidate comparison | 107 | 143 | 207 |
| Evaluation | 20 to 32 hours of H200 + baseline models | 138 | 170 | 215 |
| Demo development and testing | 20 hours on the baseline model (A10) + 6 to 15 hours of H200 | 65 | 90 | 122 |
| Contingency (20%) | | 195 | 310 | 444 |
| **Total (USD)** | | **about 1,170** | **about 1,860** | **about 2,670** |

Spending is released in three tranches, each opened only after the previous gate is passed (expected case, including the 20% contingency).

| Tranche | Scope | Allowance |
|---|---|---|
| 1 | M0 to M2: verification, pilot data, talker v0, Stages 1 and 2, the demo stack on the baseline model | about $470 |
| 2 | Production data, the first run of Stages 3 and 4, talker v1, one evaluation pass | about $800 |
| 3 | A second full training run for improvement, re-evaluation, switch-over tests for the paper-method engine | about $590 |

Recomputed in the gate review of M0 (`docs/reports/M0-gate.md`, "Cost model") from `locks/prices.json`: the H200 at $6.39 instead of $5.88, in the three rows that name H200 hours (6, 8 and 10 for M0; 6, 10 and 15 for the demo; for the evaluation 20, 25 and 32 with $10.6 for the baseline models, which is how the old row comes out: the plan gives neither the 25 nor the $10.6), and the 20 hours of the baseline demo on the A10 ($1.31) instead of the L4 ($1.06). The totals were about 1,140, 1,830 and 2,630, and the tranches about $460, $790 and $580. The increase of a tranche is that of the hours that fall into it, with the contingency: the H200 hours of M0 and the A10 hours in tranche 1, the H200 hours of the demo in tranche 3, and the H200 hours of the evaluation half in tranche 2 and half in tranche 3 (the plan does not say how its two evaluation passes divide them). The recomputed tranche figures are estimates and no permission to spend: the amount at which work in tranche 1 stops (section 9.3) stays the earlier about $460 (`docs/decisions/0025-m0-gate-approved.md`), and the owner sets the amounts of tranches 2 and 3 when approving the gate before each.

The GPU hours in this table are projections (the paper's values scaled by the Japanese data volume), not measurements. Measure seconds per step on the first 100 to 200 steps of each stage and fix the stage's reserved amount before the production run. Items to revise: step counts, the TTS acceptance rate (derive cost and time per accepted item from the first 100), host memory and evaluation time. Payments to volunteers are not included.

Storage should fit in the free allowance of Modal Volumes (1 TiB a month): about 110 GB of models (`docs/reports/M0-09-models.md`) and about 150 GB of data.

---

## 11. Implementation plan

### 11.1 Repository layout

```
saplex-ja/
├── pyproject.toml                 # uv, Python 3.10, torch 2.8 (cu128), transformers 5.12.x, moshi 0.2.13
├── third_party/awaken/            # the authors' repository (Apache 2.0), vendored. Changes kept in patches/
├── src/saplex/
│   ├── common/      frames.py  audio.py  io.py  seeds.py
│   ├── text/        ja_charset.py  ja_norm.py  bunsetsu.py  kana.py  persona.py
│   ├── stream/      grammar.py  groups.py  builder.py  events.py  validate.py
│   ├── datagen/     topics.py  user_sim.py  reply_gen.py  tts/  align/  timeline.py
│   │                bargein.py  backchannel.py  aizuchi.py  augment.py  encode_mimi.py
│   │                filters.py  manifests.py
│   ├── data/        dataset.py  collate.py  sampler.py
│   ├── models/      thinker_train.py  talker_train.py  export.py
│   ├── train/       loop.py  losses.py  optim.py  stage1a.py  stage1b.py  stage2.py
│   │                stage3.py  stage4.py  talker.py
│   ├── eval/        harness.py  ja_fdb/  content.py  talker_cer.py  latency.py  report.py  baselines/
│   └── serve/       modal_app.py  lobby.py  gateway_ws.py  budget.py  auth.py  engines/  web/
├── configs/         data/  train/  eval/  serve/  personas/ja_default.txt
├── scripts/         density_sim.py  format_oracle.py  tts_bakeoff.py  ...
├── locks/           code.json  models.json  prices.json      # pinned revisions, hashes and unit prices
├── tests/
└── docs/            this document, measurement reports, decision records
```

On the local machine (no NVIDIA GPU) the unit tests pass on CPU alone (grammar, grouping, stream building, loss, mask, budget logic). Everything that needs a GPU is called as a Modal function.

### 11.2 Work items

**M0 verification (3 to 4 days)**

| ID | Task | Done when |
|---|---|---|
| P0-0 | **CPU frame-contract tests** (no GPU; done first). Run the reference implementation of Appendix C on artificial IDs and compare it with the authors' `EventFeed`. Covers: expansion of pause_0 to pause_12, EPAD after SE, frame 0, gaps above 13 frames, cuts at barge-ins, empty utterances, negative frames | Everything matches. No grammar violation on random inputs |
| P0-1 | Create the Modal environment and Volume; place Qwen3-Omni, Mimi, the authors' weights and LLM-jp-Moshi-v1 on it | All four load |
| P0-2 | Run the authors' `awaken-server` and `awaken-offline` on an H200 | A conversation in English works. Peak memory, frame time p90 and start-up time are recorded |
| P0-3 | Read `persona.txt`, `talker_canon.json` and `default.yaml`, and settle the [Inferred] items of section 4.3.4 | A list of differences. No task of M0 carried this item. The gate review of M0 read what the code repository holds (`default.yaml`, the engine and its tests): the layout of section 4.3.4 is the one of the code. `persona.txt` and `talker_canon.json` are files of the weight release and were not read (`docs/reports/M0-gate.md`) |
| P0-4 | Tabulate the fed sequences of offline outputs (pause distribution, frames from SE to the first word, frames from the user's end to SE, whether a pause declaration always comes between words, and how silences longer than 12 frames are expressed) | They match the rules of section 4.3, or the rules are corrected |
| P0-5 | **Format diagnosis** (only if the terms of the English weights do not rule out private verification for research). Force-align the released model's agent audio, build a sequence from (token, onset) with our builder, and compare it with the actual fed sequence. Check the observable conventions: whether a pause always follows a word, how long silences are expressed, whether the first word comes 2 frames after SE, and whether audio follows its token by lead + 1 frames | Record the ±1-frame agreement of group heads (about 90% expected). This agreement diagnoses the alignment; it does not uniquely determine the unpublished training format. [Measured] 41.2% (225 of 546 heads, six sessions): the distance from a token to the aligned start of its word scatters by about two frames (talker and aligner together, not separated), and 92 of 93 punctuation marks start a group in the authors' stream (`docs/reports/M0-11-format.md`) |
| P0-6 | Japanese with the frozen Qwen3-Omni: ASR character error rate through the original ear (200 Common Voice utterances), and character classes and naturalness of 200 replies under the Japanese persona | Error rate and Chinese-leakage rate recorded. Revise the persona if leakage exceeds 5% |
| P0-7 | Rerun the Appendix D simulation with the real tokenizer | Numbers are close to Appendix D |
| P0-8 | Test loading LLM-jp-Moshi-v1 weights into each talker candidate (section 4.5). Classify every key of the modified model as copied, new, explicitly discarded or fixed at zero | No unexplained missing key and no shape mismatch. The authors' loader does not check missing keys, so check them ourselves |
| P0-9 | Ask the authors about plans to release training code and about the weight license (optional) | Sent |
| P0-10 | Pin code Git SHAs, model and codec revisions with hashes, and unit prices under `locks/` | Start-up fails before running if a revision drifts |
| P0-11 | Whether the vocabulary mask is needed. Without the mask, record the share of answers containing disallowed characters (Latin letters, digits, symbols, simplified Chinese) and the answers to 50 questions asking for proper names or numbers | Decide the default by the rule in section 4.4 (off if 2% or less) |

**M1 data pipeline and talker v0 (11 to 15 days)**

| ID | Task | Done when |
|---|---|---|
| P1-1 | `text/`: character-class checks, normalization, bunsetsu segmentation, kana conversion | Unit tests. Bunsetsu boundaries reach F1 ≥ 0.90 against 100 hand-labeled sentences |
| P1-2 | `stream/`: grammar, group planning (dynamic programming), builder, checker | Passes the P0-0 tests. All data go through `replay` (every frame) with no violation. The authors' `validate_stream` is a secondary check |
| P1-3 | TTS bake-off (200 sentences, section 5.3) | Engine and voices chosen and recorded |
| P1-4 | Alignment (word level from Qwen3-ForcedAligner, phone level from MFA) and derivation of token times. Keep the mapping between spelling, reading, morphemes and tokens as many-to-many. Compare placement by bunsetsu, by morpheme and by punctuation span on the same audio | Group heads agree within ±1 frame ≥ 90%. Report the lag and advance of every token, the share of dropped boundaries and the rejection rate |
| P1-5 | User simulation and reply generation (saving token IDs, filters) | 600 dialogues (pilot), 4,000 single-turn questions (full set), 15,000 coverage sentences (full set) |
| P1-6 | Timeline assembly, noise, Mimi encoding, sharding | All gates of section 5.8 pass. Lagging text ≤ 1% |
| P1-7 | Talker training code (using the Moshi fine-tuning implementations as reference) and the layer-selection comparison. Data: single-turn answers + coverage sentences + pilot dialogues (about 45 hours in total) | Talker v0 kana CER ≤ 15% |
| P1-8 | Listening viewer (stereo audio and token strip side by side) | 20 dialogues checked by eye and ear |

**M1b demo stack on a baseline model (6 to 8 days, can run in parallel with M1)**

| ID | Task | Done when |
|---|---|---|
| P1b-1 | Common engine interface and an adapter for LLM-jp-Moshi-v1 (Haru-4B optional) | The same input WAV produces a 24 kHz reply |
| P1b-2 | Relay server (ticket check, session cap, recording off, idle shutdown) and a fake GPU worker. The GPU side requires proxy auth | Queueing, disconnects and budget exhaustion are reproduced without a GPU. A request without a ticket does not start the GPU |
| P1b-3 | Admission and budget ledger (single slot, reservation and lease epoch recorded in one transaction; settlement), Modal budget settings | Admission decisions just below, at and above the cap match the unit tests. Cancellation before start, duplicate requests, month rollover, abnormal exit and a lost termination notice are reproduced |
| P1b-4 | Front end (consent, microphone check, queue, state, model name, sample gallery) | A 3-minute conversation with the baseline works on a real device |
| P1b-5 | Measurement (response delay and stop latency on the device clock, frame time, reconciliation with the billed breakdown) | The billed amount of one test run matches the ledger |

**M2 Stages 1 and 2 (6 to 8 days)**

| ID | Task | Done when |
|---|---|---|
| P2-1 | `thinker_train.py`: frozen backbone + trainable parts, saving in the authors' format | `OmniThinkerEngine.load()` reads what was saved |
| P2-2 | Production generation of dialogue data (12,000) and Common Voice windows (6,000). The user-side audio needed for 1a comes first; the agent side and timelines proceed in parallel with training | Counts of section 5.6, gates of section 5.8 |
| P2-3 | Train 1a and 1b | The 1b gate of section 7 |
| P2-4 | Train Stage 2 and evaluate pauses | Within ±1 for ≥ 85% |
| P2-5 | Half-duplex demo (question audio → thinker → talker) | 10 questions listened to with no breakdown |

**M3 Stage 3 (6 to 8 days)**: P3-1 loss (Eq. 9) and reference model, P3-2 run 3a, P3-3 run 3b, P3-4 evaluator and E1, E3, P3-5 tuning the `se_offset` distribution. Gate in section 3.

**M4 Stage 4 and talker v1 (6 to 8 days)**: P4-1 injection of barge-ins, stop phrases and user backchannels, P4-2 run 4a, P4-3 backchannel data and run 4b, P4-4 talker v1 (all data, lookahead comparison), P4-5 E2, E4, E5, E8.

**M5 evaluation and improvement (5 to 6 days)**: P5-1 record the real-speech subset, P5-2 run the baseline models, P5-3 E6, E7, E9, E10, P5-4 pick one weakness, add data and retrain from 4a, P5-5 report.

**M6 switch to the paper-method engine and release (3 to 5 days)**: P6-1 Japanese profile and vocabulary-mask patch, P6-2 adapter for the paper-method engine and the switch-over procedure (including rollback), P6-3 cost-reduction experiments (section 9.4) and routing comparison (section 9.6), P6-4 load test and cap test, P6-5 checks on real devices (iOS Safari, Android Chrome), P6-6 release of weights and code (license notices).

### 11.3 Test plan (excerpt)

| Target | Tests |
|---|---|
| Grammar | Every state transition, expansion lengths of pause_0 / pause_m, EPAD after SE, SS on frame 0. Replay every frame and compare, including forced frames and the mask |
| Builder | Expected sequences for artificial timings. The planner always terminates (including the case with desired frames [10, 11, 32]). Gaps of 1 to 60 frames (including 13, 14, 26, 27 and 40) in both encodings. Empty utterances, a negative first frame, a long final vowel |
| Compatibility | Replay our labels through the authors' `EventFeed.commit` to get fed, and compare with our fed |
| Barge-in | SS is causal and on a legal decision frame (never inside a forced run). Zero tokens kept, a cut inside the bytes of a kanji, a cut past the end of a short answer. No grammar violation after the cut |
| Loss | Class weights, ignored positions, the KL excludes the special rows. No NaN on a batch without word pieces or with every frame ignored. The mapping of word pieces between reference and student |
| Initialization | `proj` is [I, I]. Confirm that [0, I] makes the user-audio contribution zero |
| Vocabulary mask | Size of the allowed set, two-token kanji can be emitted, ASCII cannot. A continuation-byte-only token cannot appear except in the middle of a character |
| Budget | Admission decisions just below, at and above the cap. A simulated test that advances the clock. Duplicate requests, month rollover, a lost termination notice |
| End to end | Train a tiny dummy model on one 30 s synthetic dialogue → save → load → infer |
| Causality | Rewriting the input after a random point does not change earlier outputs. Checked with input pairs that share an opening and differ later |
| Clock alignment | A single-pulse sequence lands on the same absolute frame offline and in streaming. The text lead is not applied twice |
| State reset | No KV cache, codec or grammar state survives a change of example or session |

### 11.4 Day-one checklist

1. Create the repository and vendor the authors' repository under `third_party/awaken/`.
2. Set the Modal workspace budget (always before starting any training).
3. Put the reference implementation of Appendix C under `stream/` and pass the CPU frame-contract tests (P0-0). No GPU is used.
4. Check the terms of the English weights, then run P0-1 and P0-2 and try the English demo with your own voice.
5. Run `scripts/density_sim.py` with the real tokenizer (P0-7).
6. Pin revisions and hashes under `locks/` (P0-10).

---

## 12. Risk register

| # | Risk | Likelihood | Impact | Early sign | Mitigation |
|---|---|---|---|---|---|
| R1 | Misreading the stream format | Medium | High | A mismatch in the P0-0 replay tests, or a difference from the conventions observed in the P0-5 diagnosis | Fix the convention and pass P0-0 again. Ask the authors. Where it stays unknown, be self-consistent with our own convention (compatibility is needed only at inference) |
| R2 | Inaccurate pause prediction makes audio and text drift apart | Medium | High | Low ±1 agreement in Stage 2 | More Stage 2 data, fixed agent speaking rate, timing-jitter tolerance in the talker, shorter groups |
| R3 | Talker misreadings | High | Medium | Talker v0 kana CER above 15% | More coverage sentences, longer lookahead, more layers, a persona instruction to write hard words in kana |
| R4 | Degradation on real microphones | Medium | High | QA agreement drops sharply on the recorded subset | Raise the share of real speech, add room impulse response and microphone augmentation, consider ReazonSpeech (after checking its conditions) |
| R5 | Cost overrun from memory and start-up time | High | Medium | The P0-2 measurements | The reduction experiments of section 9.4, opening hours of admission, keeping the baseline-model demo running |
| R6 | Leakage of Chinese or of Latin letters and digits | Medium | Medium | P0-6 | Vocabulary mask, persona, filters |
| R7 | Too many backchannels, or none | Medium | Medium | Frequency on E2 | Adjust the 4b share, `se_bias` |
| R8 | Stops on a user backchannel, or ignores a stop phrase | Medium | Medium | E5 and accuracy on short stop phrases | Adjust the shares of the two kinds in 4a |
| R9 | No B200 available, or frequent preemption | Medium | Low | Waiting to start | H200 with gradient accumulation, another provider |
| R10 | Version mismatch of dependencies (transformers 5.x, moshi 0.2.13 against 0.2.2 for LLM-jp-Moshi) | Medium | Medium | P0-8 | Pin versions, build a key mapping table. M1b-02: LLM-jp-Moshi-v1 loads and answers under moshi 0.2.13 (`docs/reports/M1b-02-baseline.md`); closed for the demo stack after the owner listened (`docs/decisions/0013-baseline-moshi-version.md`) |
| R11 | Abuse of the public demo, cost attacks (including requests that hit the GPU entry point directly) | Medium | Medium | A jump in the budget ledger, a start triggered by a request without a ticket | The layered limits of section 9.3. Proxy auth on the GPU side and the relay (section 9.1) |
| R12 | A missed license condition | Low | High | - | Recheck the table in section 14 before release |
| R13 | Effort overrun | High | Medium | M1 takes more than 6 weeks | Release the minimum path first (the baseline-model demo of M1b, then the half-duplex demo of M2) and follow with full duplex |
| R14 | Latency from Japan is high on the default route (through the US East) | Medium | Medium | The latency measurements of M1b | Options (b) and (c) of section 9.6, decided against their cost |
| R15 | Our engine with talker candidate D misses the frame time of M6 or does not fit the H200 | High for the frame time (derived, not measured) | Medium | M0-10 and M0-13: the authors' engine has a p95 of 67.5 to 73.4 ms at real-time pace, and with D's step of 14.5 ms in the place of their talker's 7.4 to 7.6 ms the derived p95 is 74.5 to 80.2 ms; D with the Japanese persona needs 128.3 of 150.1 GB by the accounting of M0-10 | M2-07 measures our engine (`docs/decisions/0018-frame-time-gate.md`, `0019-talker-d-memory.md`). Then, in this order: a shorter persona, the prefill in chunks of tokens (M6-02) brought forward, the best of candidates A to C from M1-14 |

Pre-mortem (assume it failed and name the reasons in advance): the most likely is "the talker's Japanese sounds unnatural and drags down the whole impression". Next is "the synthetic conversations are monotonous and do not match how real users talk". For the first, the plan finishes and checks the talker alone at M1. For the second, M5 always uses the recorded subset and reserves a slot to pick one weakness and retrain.

---

## 13. Record of critical reviews

The plan was reviewed eight times. Each round's findings and the resulting design changes are kept here.

**Round 1: fidelity to the paper and missing information**

- Problem: the paper alone does not determine the mapping from times to pause values, gaps above 12 frames, the chat template, the initial values of new rows, or the vocabulary scope of the KL.
- Change: read the authors' inference code and identified the input and output rules of the state machine (section 1.3). The remaining unknowns are marked [Inferred], and a "format oracle" step (P0-5) was added that rebuilds the released model's own output with our builder and compares.
- Problem: the plan assumed writing our own inference engine.
- Change: make checkpoints compatible with the authors' format and reuse their engine and client (D3). New code is limited to training and data generation.

**Round 2: Japanese-specific issues**

- Problem: if a "word" is a morpheme, each needs an EPAD before it, and frames may run out.
- Change: simulated with the real tokenizer. Morpheme units lag in 9 to 18% of groups and are unsuitable. Adaptive bunsetsu-based groups were adopted (Appendix D).
- Problem: bunsetsu are long, so pause values spread toward large numbers, and the thinker has to predict how many frames the phrase it is about to speak will take. That is harder than in English.
- Change: three additions: Stage 2 data raised from 760 to 3,000, a fixed agent speaking rate, and timing-jitter tolerance in the talker (R2).
- Problem: a character-class mask that bans partial-byte tokens would make 22% of level-1 kanji impossible to emit.
- Change: measured the vocabulary and defined the rule for allowing partial bytes (section 4.4). Also stated that Chinese made only of shared characters cannot be blocked.
- Problem: in Japanese, with its frequent backchannels, the paper's weak point (continuation after a user backchannel, 0.24) could be fatal.
- Change: added overlaid user backchannels and short stop phrases to 4a, so the model learns to tell them apart by their words.
- Problem: synthesizing the first half of a thinking-pause utterance alone gives it sentence-final intonation, which reverses the cue.
- Change: synthesize the whole sentence, then cut and insert silence (section 5.3).

**Round 3: cost and hosting**

- Problem: the cost estimate assumed an 80 GB GPU.
- Change: aligned with the authors' measurement (peak about 112 GB on an H200) and made the H200 the baseline. The peak reads as caused mainly by the prefill transient, so reduction experiments were added to M6.
- Problem: cold start takes minutes, so most of the cost of an isolated visit is start-up and idle time.
- Change: wrote the cost model as a formula (section 9.4) and designed in two operating modes (on demand and opening hours), a sample gallery and a queue display.
- Problem: relying only on the provider's budget feature leaves the stopping conditions unclear in the documentation.
- Change: layered limits with the app's own budget meter as the primary control, and a cap test as an M6 completion condition.
- Problem: GPU prices rose in the second half of 2026, so values from articles six months old are too low.
- Change: recalculated with the official prices of the day.

**Round 4: licenses and data**

- Problem: starting from the released English weights would speed up training, but they have no license.
- Change: train from scratch (D2). The released weights are for verification only.
- Problem: J-Moshi was assumed as the Japanese talker's starting point, but it is research-only.
- Change: switched to LLM-jp-Moshi-v1 under Apache 2.0.
- Problem: the large Japanese speech corpora (ReazonSpeech, J-CHAT) restrict the purpose of use.
- Change: synthetic data plus Common Voice by default. Conditional corpora are optional, with the caveats written down.
- Problem: existing character voices and clones of real speakers raise both terms-of-use and ethical problems.
- Change: all voices are made by voice design.
- Problem: the conditions for obtaining real Japanese conversation data for evaluation (the chat side of M3-DuplexBench) are unclear.
- Change: our own JA-FDB-mini is the main set; the public benchmark is used once it is ready.

**Round 5: scope and schedule**

- Problem: nothing runs until the whole pipeline is done, so quality problems cannot be noticed on the way.
- Change: a half-duplex demo at M2 checks the talker and the ear first. Every milestone has a numeric gate.
- Problem: many extensions beyond the paper make it hard to isolate the cause of a failure.
- Change: every extension can be switched off by config and is marked [Ext]. Echo-leak handling was downgraded to optional.
- Problem: evaluation on synthetic speech alone does not show how the system will do in public.
- Change: about 30% of each task is recorded, and M5 reserves one improvement cycle.

**Round 6: consistency of the whole document**

- Problem: the cost in the summary ($1,200 to $1,900) did not match the totals of the itemized table ($920 / $1,500 / $2,090).
- Change: corrected the summary to match the table.
- Problem: the conversion of effort into weeks was loose and read as if it would finish within 3 months.
- Change: recalculated at 6 to 7 hours a day, giving 3 to 6 months. M1 effort was also raised to 10 to 14 days.
- Problem: the M0 format oracle was defined by likelihood under the released model, but pause agreement drops when the TTS speaking rate differs, which makes the verdict unstable.
- Change: the round-trip rebuild using the released model's own output audio and fed sequence is now the main test, with likelihood as a supplement.
- Problem: Stage 1a uses the user-side audio of dialogues, yet production data generation sat at the end of M2. Talker v0 also had too little data with only 600 pilot dialogues.
- Change: the single-turn sets and coverage sentences are generated in full in M1, and production generation of dialogues moved to the start of M2. The talker v0 gate was relaxed to 15%.
- Problem: the example in section 4.3 did not match the stated token counts and speaking rate.
- Change: replaced it with an example recalculated at 7.5 morae per second.

**Round 7: comparison with a plan written by another agent**

- Problem: costs were computed from GPU prices alone and left out the CPU and memory that Modal bills separately.
- Change: reset the hourly prices. The expected development cost went from $1,500 to $1,780, and the H200 demo price from $4.99 to $5.88 an hour.
- Problem: the plan did not account for Modal Functions being routed through an entry point in the US East by default.
- Change: wrote the routing options and their costs into section 9.6 and added latency measurement to M1b (R14).
- Problem: the demo stack was built last (M6), so nothing public would exist if the research model ran late.
- Change: added M1b, which builds the stack first on an existing Japanese model, and narrowed M6 to the switch-over (D16).
- Problem: budget control was metering after the fact.
- Change: the worst case is now reserved at admission and settled at the end. The demo and training use separate workspaces, and a project-lifetime ledger and three spending tranches were added.
- Problem: for the talker, only layer-cutting candidates were compared.
- Change: added candidate D, which keeps all 32 layers and adds LoRA, together with a ridge initialization of the projections and a clock-alignment check.
- Problem: evaluation discipline was weak (sealing, speaker separation, how barge-ins are injected, scoring over all items).
- Change: added scoring rules to section 8.1 and made splits group-based. Also stated that pause TOR is never read alone.
- Problem: backchannel and overlap data were to be built by rules alone.
- Change: added a two-channel Japanese dialogue TTS (KABURI-TTS) as a candidate.
- Not adopted, with reasons:
  - Placing each token at its own pronunciation time. A kanji's reading is decided by the tokens that follow, and the talker sees only 3 frames ahead. The current approach of handing over a whole bunsetsu at once is kept, and the format is confirmed in M0.
  - Creating a fresh GPU for every session. The paper-method engine takes minutes to start, so every visit would pay the start-up cost. State is cleared by re-arming the authors' engine (about 1 second).
  - Limiting talker training to 10 hours of recorded speech. It does not cover the token inventory. Synthetic speech plus coverage sentences stay the main source.
  - Product-grade absolute gates (such as stopping within 800 ms of a barge-in). They are stricter than the paper's own English measurements and no candidate would pass. Targets stay anchored to the paper's values.
  - Pinning the Japan region. It more than doubles the cost, so it is decided after measuring latency.
  - Recruiting speakers by default (4 for training, 12 for evaluation). Synthetic data stays the base, and evaluation recordings start with the implementer and volunteers.

**Round 8: verification of a technical review of this plan (written by another agent)**

Each point was checked against the authors' code (a83ed75), the paper, primary sources and by running Appendix C.

- Errors confirmed, and the fixes:
  - The merge and split loop of Appendix C.1 did not terminate on some inputs (the cycle was reproduced with desired frames [10, 11, 32] and boundaries [0, 2]). Gaps of 27 frames or more referred to pause_13 and beyond. Fix: replaced with dynamic programming, and long gaps are split into pauses of at most 13 frames. Gaps of 1 to 60 frames and 4,000 random inputs produce no grammar violation.
  - Appendix C.2 gave NaN for the KL on a batch without word pieces, and divided by zero in the CE when every frame was ignored. In 3a the same time mask was applied to the reference and the student. Fix: denominators are counted first, and word pieces are matched by their running index.
  - Appendix C.3 cut the audio at the end of the answer when no token was kept. Because a lower bound was applied afterwards, SS could land on a forced frame. Fix: replaced with a function that picks the first legal decision frame.
  - The authors' `validate_stream` looks only at the SS / SE structure. Fix: data are now checked by replaying every frame.
  - Qwen3-ForcedAligner returns Japanese timestamps per nagisa word; "arbitrary units" was wrong. Fix: section 5.4 was rewritten.
  - The talker's initial values used the thinker's `pin`, which is trained later. Fix: the talker owns its control-token rows.
  - "99% or more of the parameters match" in P0-8 had an ambiguous denominator. Fix: replaced with a classification of keys.
  - Checking the ticket on the GPU side lets an invalid request start the GPU. Fix: proxy auth plus a relay, and a ledger with transactions.
  - The English reference values in section 8.2 were mislabeled (0.998 is the share of interruption cases in which the model responded, 0.75 s is a mean over the cases that stopped, and WER and kana CER are different units). Fix: the table was corrected.
  - The formula for audible latency was one frame short (the talker returns logical frame k−1 at tick k). Fix: the formula was corrected.
  - Kana CER can hide misreadings. Fix: added recognition that outputs kana directly, and listening.
  - What follows a barge-in could depend on content that was never heard. Fix: added a consistency check against the heard part and regeneration (about $40 more data-generation cost in the expected case).
- Rewritten as hypotheses: "the bunsetsu is the smallest workable unit in Japanese", "a large margin over Japanese baselines on content" and "thinker training takes 37 to 40 GPU-hours".
- Adopted in part:
  - Starting with the vocabulary mask off. It became a rule that sets the default from the M0 measurement.
  - Using SS and SE for a long silence only when there is evidence that the floor was yielded. The default stays as described in the authors' code (pauses for short gaps, SS and SE for long silences), and it is now switchable.
  - Trying the talker with all 32 layers first was adopted. Making 10 hours of the implementer's own recordings the main data was not (it cannot cover the vocabulary).
  - 192 GiB of host memory for the H200. It is unmeasured, so a range of 64 to 192 GiB is shown.
- Correction to our own review in round 7: we told the other plan that "the time base on the thinker side is not stated", but section 3.4 of the paper defines the lead as the talker reading the token 3 frames ahead (ỹ_t = y_{t+3}), and the other plan followed that. Placing tokens 3 frames before their sound, as this plan does, is a choice that differs from the paper (section 4.3.5).
- Could not be confirmed: the terms of use of M3-DuplexBench (the PDF could not be read). Until they are confirmed its code is not used, and the evaluator is written from the definitions in the paper.

---

## 14. Licenses (recheck before release)

| Item | License or condition | Use in this plan |
|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct | Apache 2.0 | Base LLM (frozen), reply generation, the 1b teacher |
| Mimi (`kyutai/moshiko-pytorch-bf16`) | Weights CC-BY 4.0, `moshi` package MIT | Codec (frozen). Attribution required |
| The authors' inference code | Apache 2.0 | Vendored and patched. Keep the NOTICE file |
| The authors' trained weights | **Undecided** | M0 verification only. Not used as initialization, not redistributed |
| LLM-jp-Moshi-v1 | Apache 2.0 | Talker initialization |
| J-Moshi | Research use only | Reference comparison in evaluation only |
| Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner | Apache 2.0 | Synthesis, filtering, alignment |
| Gemma 4 | Apache 2.0 | User simulation, judging |
| Common Voice Japanese 27.0 | CC0. The distributor forbids identifying speakers and re-hosting | Real speech for Stage 1a. The corpus is not redistributed |
| ReazonSpeech, J-CHAT | Limited to the purposes of Article 30-4 of the Japanese Copyright Act (J-CHAT states that commercial use is not allowed) | Not used by default |
| Haru-4B | Apache 2.0 (code and weights). No reference voice clips are shipped | Comparison baseline; alternative backend for the demo stack |
| KABURI-TTS | Code and weights Apache 2.0. The demo audio follows the JVS terms; the bundled test voices are synthetic | Candidate generator for backchannel and overlap data |
| ZONOS3-Mini, Irodori-TTS, Qwen3.5 family, llm-jp family | To be checked | Candidates. Check before adopting |
| Full-Duplex-Bench, M3-DuplexBench | License files exist. M3-DuplexBench has a `LICENCE.pdf` whose contents are unconfirmed (reported to be for internal non-commercial evaluation) | Reference for method only. Its code is not used until the terms are confirmed. The evaluator for the public demo is written from the definitions in the papers |
| Full-Duplex-Bench-JA | Code Apache 2.0. The evaluation audio is still being prepared | Reference for evaluation |

I am not a lawyer. Read each license yourself before release.

---

## 15. Open decisions (to settle before starting, or answered by M0)

1. The monthly cap for the demo and the operating mode (on demand or opening hours). Decided for the mode: on demand, for the baseline demo and for the paper engine (`docs/decisions/0021-operating-mode.md`). The cap stays as section 9.3 has it ($100 a month in the ledger) until the owner sets the real one at deployment
2. The agent's name, voice (female / male) and register. A persona draft is in Appendix A
3. Whether to use conditional corpora (such as ReazonSpeech)
4. Whether to release the weights, and under which license (Apache 2.0 is assumed)
5. The demo's region (cost first or latency first)
6. Whether to offer opt-in recording (leaving it out reduces the implementation)
7. Whether to open the baseline-model demo to the public or keep it for internal checks (if public, the model name is shown)
8. The default for the vocabulary mask. Settled by the M0 measurement and the rule in section 4.4: on. The zero 〇 joined the allowed characters afterwards (`docs/decisions/0015-zero-in-charset.md`)
9. How much to spend on regenerating what follows a barge-in (section 5.5; about $40 in the expected case)

---

## 16. References

Papers and models

- An LLM Is All You Need: https://arxiv.org/abs/2611.14774
- The authors' inference code: https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni
- The authors' weights and model card: https://huggingface.co/openmartdev/AwakenFullDuplex-Qwen3Omni
- InteractionBench: https://arxiv.org/abs/2611.02430
- Qwen3-Omni: https://arxiv.org/abs/2509.17765 , https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- Moshi: https://arxiv.org/abs/2410.00037
- J-Moshi: https://arxiv.org/abs/2506.02979 , https://nu-dialogue.github.io/j-moshi
- LLM-jp-Moshi-v1: https://huggingface.co/llm-jp/llm-jp-moshi-v1 , https://llm-jp.github.io/llm-jp-moshi
- Moshi fine-tuning implementation (the J-Moshi one): https://github.com/nu-dialogue/moshi-finetune
- Moshi fine-tuning implementation (Kyutai): https://github.com/kyutai-labs/moshi-finetune
- Haru-4B: https://huggingface.co/higurashi-ai/Haru-4B , https://github.com/higurashi-ai/Haru

Data-generation parts

- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS , https://arxiv.org/abs/2601.15621
- Qwen3-ASR and ForcedAligner: https://github.com/QwenLM/Qwen3-ASR , https://arxiv.org/abs/2601.21337
- Qwen3-ForcedAligner inference code (Japanese is segmented with nagisa): https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_forced_aligner.py
- J-CHAT: https://huggingface.co/datasets/sarulab-speech/J-CHAT
- ReazonSpeech: https://huggingface.co/datasets/reazon-research/reazonspeech
- KABURI-TTS: https://github.com/llm-jp/kaburi-tts
- Common Voice 27.0 Japanese: https://mozilladatacollective.com/datasets/cmu5xbhnf00fmnq07z9p3aa70

Evaluation

- Full-Duplex-Bench: https://github.com/DanielLin94144/Full-Duplex-Bench , https://arxiv.org/abs/2503.04721 , https://arxiv.org/abs/2507.23159
- M3-DuplexBench: https://arxiv.org/abs/2607.29125 , https://github.com/nttcslab-sp/m3-duplexbench
- Full-Duplex-Bench-JA: https://llm-jp.github.io/full-duplex-bench-ja/

Infrastructure

- Modal pricing: https://modal.com/pricing
- Modal budgets: https://modal.com/docs/guide/budgets
- Modal memory snapshots: https://modal.com/docs/guide/memory-snapshots
- GPU price comparison: https://hundredthrun.com/
- Modal region selection and routing: https://modal.com/docs/guide/region-selection
- Modal Sandbox networking: https://modal.com/docs/guide/sandbox-networking
- Modal proxy auth: https://modal.com/docs/guide/webhook-proxy-auth

Input material

- An-LLM-Is-All-You-Need_paper.pptx (60 slides, prepared 2026-11-19)
- Japanese-Full-Duplex-Design-EN.md (the plan written by another agent, compared in review round 7)
- Saplex-JA-Technical-Review.md (a technical review of v1.0 of this plan, verified in round 8)

---

## Appendix A. Japanese persona draft

The authors' persona text is not copied. Only its intent is carried over (speak briefly, no symbols, do not hide being an AI, no real-world actions) and the text is written fresh. The prompt itself is in Japanese because it is part of the trained input; an English gloss follows.

```
<|im_start|>system
あなたは音声で会話するエーアイの話し相手です。名前は「サプ」です。
話し方の決まり:
- 日本語の話し言葉で、です・ます調を基本に、親しみやすく話します。
- 一度に話すのは一文か二文までにします。長い説明はせず、続きは相手に聞かれてから話します。
- 出力はそのまま声に出して読まれます。ひらがな、カタカナ、漢字、句読点だけを使います。
- アルファベット、算用数字、記号、絵文字、かっこ、箇条書きは使いません。数字は漢数字で書き、英語の言葉はカタカナで書きます。
- 読み方が難しい漢字は、ひらがなで書きます。
ふるまいの決まり:
- 自分がエーアイであることを隠しません。体や五感はなく、覚えているのはこの会話の中のことだけです。
- 天気やニュースのような今の情報を調べたり、予約や送信のような実際の操作をしたりはできません。できないことは正直に言います。
- 自分から会話を終わらせません。前に話したことがあるかのようにはふるまいません。
<|im_end|>
```

Gloss: You are an AI conversation partner who talks by voice; your name is "Sapu". Speaking rules: use spoken Japanese, polite form as the base, friendly; say one or two sentences at a time and leave the rest until asked; the output is read aloud as is, so use only hiragana, katakana, kanji and punctuation; no Latin letters, Arabic numerals, symbols, emoji, brackets or lists, with numbers in kanji numerals and English words in katakana; write hard-to-read kanji in hiragana. Behavior rules: do not hide being an AI, with no body or senses and memory only of this conversation; you cannot look up current information such as weather or news, or take real actions such as booking or sending, and you say so plainly; do not end the conversation yourself or act as if you had talked before.

The name and register are open decision 2 in section 15. Changing them means regenerating the training replies (the persona becomes part of the trained prompt).

The prompt writes エーアイ in katakana, as its own rule asks of an English word. Until 2026-12-04 it wrote `AI` in Latin letters, and the probe of M0-12 measured that wording (`docs/decisions/0016-persona-writes-ai-in-katakana.md`).

## Appendix B. Example config files

```yaml
# configs/data/timeline.yaml
frame_ms: 80
lead_frames: 3
pause_max: 12
se_offset:                       # frames from the user's end to SE
  clear_end:   {median: 2, min: 0, max: 6}
  trailing:    {median: 6, min: 3, max: 12}
user_next_gap_s: {min: 0.3, max: 1.5, long_prob: 0.05, long: [2.0, 4.0]}
thinking_pause:  {prob: 0.20, dur_s: [0.6, 2.5]}
barge_in:        {prob: 0.35, start_frac: [0.35, 0.70], overlap_s: [0.8, 1.3], stop_phrase_frac: 0.15}
user_aizuchi:    {prob: 0.30, min_answer_s: 3.0}
minimal_pairs:   {frac: 0.15}               # same opening, different continuation
control_sounds:  {prob: 0.05}               # cough and noise overlays (optional)
barge_in_followup: {judge: llm, regenerate_if_inconsistent: true, max_unheard_tokens: 2}
stream:          {lag_head: 1, lag_tok: 2, adv_soft: 6, adv_hard: 25, long_gap: ss_se}   # Appendix C.1
content_mask:    on                         # off / on (on by the M0 measurement; section 4.4)
backchannel:     {rate_per_clause: [0.4, 0.6], delay_s: [0.1, 0.5], min_gap_s: 1.0}
room_tone_dbfs:  {stage3b: [-75, -45], stage4: [-78, -63]}
agent_rate_mora_per_s: [7.0, 7.5]
user_rate_mora_per_s:  [6.5, 9.5]
```

```yaml
# configs/train/stage4a.yaml
init_from: runs/stage3b/final.pt
reference: runs/stage3b/final.pt          # the KL reference
data: shards/stage4a/*.tar
trainable: [lora, pin, pout, proj, frontend]
lr: {lora: 1.0e-5, pin: 1.0e-4, pout: 1.0e-4, proj: 1.0e-4, frontend: 5.0e-5}
schedule: {type: cosine, warmup_frac: 0.03}
batch_size: 12
micro_batch: 12                            # if it does not fit, use 4 with 3 accumulation steps
steps: 3000
max_frames: 2048
loss: {beta: 0.4, class_weight: {pad: 0.3, ss: 1.5, se: 1.5, content: 1.0, pause: 1.0}}
optimizer: {betas: [0.9, 0.95], weight_decay: 0.0, grad_clip: 1.0}
checkpoint_every: 250
```

```yaml
# third_party/awaken/.../profiles/ja.yaml (excerpt. The loader rejects missing and unknown keys, so write
# every remaining key, such as the md5 pins, voice prompt and lora_alloc_rank, in the same layout as the authors' default.yaml)
name: ja
thinker:
  ckpt: checkpoints/thinker/model.pt
  persona: checkpoints/thinker/persona_ja.txt
  max_cache_len: 4096
  decode:
    temperature: 0.0
    silence_temperature: 0.0
    speech_temperature: 0.2
    rep_control: {no_repeat_ngram: 3, rep_penalty: 1.2, rep_window: 24}
    ss_bias: 0.0
    se_bias: 0.0
talker:
  ckpt: checkpoints/talker/model.safetensors
  config: configs/talker.yaml
  canon_table: data/talker_canon_ja.json
  canon_mode: c1
  sampler: {noise: legacy, temp: 0.8, top_k: 250, top_p: 0.0}
frontend:
  floor_bands: [[-78.0, -63.0, 1.0]]
session:
  cap_frames: 2250                         # 180 s
```

## Appendix C. Main algorithms

### C.1 Stream building and checking

The code below is a reference implementation that was run on a CPU while this plan was written. Three things were confirmed. The expansion of pause_0 to pause_12 matches the contract of the authors' `EventFeed`. Gaps of 1 to 60 frames and 4,000 random inputs (2,049 built, the rest rejected with a reason) produce no grammar violation. The input on which the v1.1 pseudo-code did not terminate (desired frames [10, 11, 32]) terminates. The weights (`w_*`) and tolerances (`lag_*`, `adv_*`) are starting values, to be tuned on real TTS timings [Ext].

```python
"""saplex-ja agent-stream builder, reference implementation (pure Python, CPU only).

One turn = SE, EPAD, then groups of tokens on consecutive frames, each group followed by a declared gap, then SS.
`real[i]` is the desired frame of token i: round(audio onset of token i / 80 ms) - LEAD. The lead is applied here and
nowhere else."""

from dataclasses import dataclass

IGNORE, PMAX = -100, 12


@dataclass(frozen=True)
class Spec:
    pad: int
    epad: int
    ss: int
    se: int
    pause: tuple  # pause[m] is the id of pause_m, m = 0..12


class Feed:
    """The contract of the released EventFeed (commit / next_pending / legal_ids, events_in_input=True), restated."""

    def __init__(self, spec, silent=True):
        self.s, self.silent, self.pending = spec, silent, []

    def legal(self, a):
        s = self.s
        return a in (s.se, s.pad) if self.silent else a not in (s.pad, s.epad, s.se)

    def commit(self, a):
        s = self.s
        if a == s.ss:
            self.silent = True
            return s.ss
        if a == s.se:
            self.silent, self.pending = False, [s.epad]
            return s.se
        if a in s.pause:
            m = s.pause.index(a)
            if m == 0:
                return s.epad
            self.pending = [s.pad] * (m - 1) + [s.epad]
            return s.pad
        return a


def replay(label, fed, spec):
    """Forward-replay a whole sequence through the grammar. Returns a list of (frame, reason); empty means legal.
    Checks every frame: forced frames, legality under the state mask, and fed == commit(label)."""
    bad, fe = [], Feed(spec, silent=True)
    for t, (y, x) in enumerate(zip(label, fed)):
        if t == 0:  # frame 0: SS is forced, no loss
            if y != IGNORE or x != spec.ss:
                bad.append((t, "frame 0 must be (IGNORE, SS)"))
            continue
        if fe.pending:  # forced frame: nothing is sampled
            want = fe.pending.pop(0)
            if y != IGNORE or x != want:
                bad.append((t, f"forced frame must be (IGNORE, {want})"))
            continue
        if y == IGNORE:
            bad.append((t, "sampling frame without a label"))
        elif not fe.legal(y):
            bad.append((t, f"label {y} is masked in this state"))
        elif fe.commit(y) != x:
            bad.append((t, "fed != commit(label)"))
    if fe.pending:
        bad.append((len(label), "sequence ends inside a forced run"))
    return bad


def pause_run(d, m, spec):
    """pause_m declared at frame d. It occupies m + 1 frames: d .. d + m."""
    if m == 0:
        return [(d, spec.pause[0], spec.epad)]
    return (
        [(d, spec.pause[m], spec.pad)] + [(d + j, IGNORE, spec.pad) for j in range(1, m)] + [(d + m, IGNORE, spec.epad)]
    )


def gap_fill(d, G, spec):
    """G >= 1 non-token frames starting at d while the agent keeps the floor: legal pauses of at most 13 frames."""
    out = []
    while G > 0:
        g = min(G, PMAX + 1)
        out += pause_run(d, g - 1, spec)
        d, G = d + g, G - g
    return out


def plan_groups(
    real,
    cand,
    sil_before,
    *,
    lag_head=1,
    lag_tok=2,
    adv_soft=6,
    adv_hard=25,
    w_late=8.0,
    w_adv=1.0,
    w_drop=2.0,
    w_split=3.0,
    w_chain=4.0,
):
    """Choose group starts by dynamic programming. Always terminates.
    real: desired frame per token. cand: {token index: tier}, tier 1 = bunsetsu start, tier 2 = morpheme start.
    sil_before[i]: a real silence of 0.6 s or more precedes token i.
    Returns (starts, first_frames, cost) or (None, None, reason)."""
    n = len(real)
    if n == 0:
        return None, None, "empty"
    real = list(real)
    for i in range(1, n):  # a later token never wants an earlier frame
        real[i] = max(real[i], real[i - 1])
    pts = [0] + sorted(i for i in cand if 0 < i < n) + [n]
    best = {(0, real[0]): (0.0, None)}
    final, reason = None, "lag"
    for bi, p in enumerate(pts[:-1]):
        for (pp, f), (c0, _) in [(k, v) for k, v in best.items() if k[0] == p]:
            skipped = 0.0
            for s in pts[bi + 1 :]:
                k = s - p
                late = [max(0, f + j - real[p + j]) for j in range(k)]
                adv = [max(0, real[p + j] - (f + j)) for j in range(k)]
                if max(late) > lag_tok or max(adv) > adv_hard:
                    reason = "token lag" if max(late) > lag_tok else "token too early"
                    break  # any longer group contains the same tokens
                c = c0 + skipped + w_late * sum(late) + w_adv * sum(max(0, a - adv_soft) for a in adv)
                if s == n:
                    if final is None or c < final[0]:
                        final = (c, (p, f))
                else:
                    d = f + k
                    f2 = max(real[s], d + 1)
                    if f2 - real[s] <= lag_head:
                        G = f2 - d
                        c2 = c + (w_split if cand.get(s, 1) == 2 else 0.0)
                        if G > PMAX + 1 and not sil_before[s]:
                            c2 += w_chain * ((G - 1) // (PMAX + 1))
                        if (s, f2) not in best or c2 < best[(s, f2)][0]:
                            best[(s, f2)] = (c2, (p, f))
                    else:
                        reason = "group head lag"
                    skipped += w_drop if cand.get(s, 1) == 1 else 0.0
    if final is None:
        return None, None, reason
    cost, node = final
    starts, firsts = [], []
    while node is not None:
        starts.append(node[0])
        firsts.append(node[1])
        node = best[node][1]
    return starts[::-1], firsts[::-1], cost


def build_agent_turn(tokens, real, cand, sil_before, spec, *, lo=1, long_gap="ss_se", **kw):
    """Returns ([(frame, label, fed)], None) or (None, reason). lo: the first frame this turn may use."""
    starts, firsts, why = plan_groups(real, cand, sil_before, **kw)
    if starts is None:
        return None, why
    if firsts[0] - 2 < lo:
        return None, "turn starts too early"
    n = len(tokens)
    out = [(firsts[0] - 2, spec.se, spec.se), (firsts[0] - 1, IGNORE, spec.epad)]
    for gi, a in enumerate(starts):
        b = starts[gi + 1] if gi + 1 < len(starts) else n
        f = firsts[gi]
        out += [(f + j, tokens[a + j], tokens[a + j]) for j in range(b - a)]
        d = f + (b - a)
        if b == n:
            out.append((d, spec.ss, spec.ss))
            break
        G = firsts[gi + 1] - d
        if G > PMAX + 1 and sil_before[b] and long_gap == "ss_se":  # long silence as an SS .. SE event
            out += [(d, spec.ss, spec.ss)] + [(t, spec.pad, spec.pad) for t in range(d + 1, d + G - 2)]
            out += [(d + G - 2, spec.se, spec.se), (d + G - 1, IGNORE, spec.epad)]
        else:
            out += gap_fill(d, G, spec)
    return out, None


def to_arrays(turn, T, spec):
    """Place one or more turns on a T-frame timeline. Outside turns: label PAD, fed PAD. Frame 0: (IGNORE, SS)."""
    label, fed = [spec.pad] * T, [spec.pad] * T
    label[0], fed[0] = IGNORE, spec.ss
    for t, y, x in turn:
        label[t], fed[t] = y, x
    return label, fed
```

- Choosing groups: dynamic programming over candidate boundaries (bunsetsu starts are tier 1, morpheme starts tier 2). The cost counts token lag, excessive advance (beyond `adv_soft` frames), dropped bunsetsu boundaries, morpheme boundaries used, and chained pauses. A group head may be up to 1 frame late and any token up to 2 frames late (at 2 frames late the text still arrives 1 frame before its sound). If there is no solution, the reason is returned, and the utterance is re-synthesized at a slower rate or dropped.
- Gaps above 13 frames: with a real silence of 0.6 s or more and `long_gap="ss_se"`, they are expressed as SS ... SE. Otherwise they are split into chained pauses of at most 13 frames. Which is the default is confirmed in M0 (section 4.3.2). Whether the EPAD that appears between chained pauses provokes spurious speech is measured separately with the real talker.
- `replay` passes every frame through the grammar and checks forced frames, the mask for each state, and `fed == commit(label)`. The authors' `validate_stream` looks only at the SS / SE structure, so a sequence that lacks the EPAD after SE passes it. The data quality gate uses `replay`.
- Outside turns (SILENCE), label = PAD and fed = PAD. Frame 0 has label = ignored and fed = SS, and the "previous token" used as input at frame 0 is also SS. The user's first audio frame is consumed at frame 0 as usual.

### C.2 Loss

Pseudo-code. PyTorch is not available in this environment, so it was not run.

```python
def loss_terms(h, label, cls, lm_head, ref_logp_words, word_index, w, keep):
    """h: [B, T, 2048] final hidden states of the model being trained.
    cls: 0 ignore, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE. w: class weights (w[0] = 0).
    ref_logp_words: [N, V'] reference log-probabilities, at word-piece positions only, with the 17 special rows removed.
    word_index: [N, 2] the (b, t) of the same word pieces on the training side, in the same order as the reference.
    Returns numerators and counts; the caller normalizes over the whole accumulation window."""
    m = cls > 0
    z = lm_head(h[m])  # project only the positions that carry a loss
    ce = F.cross_entropy(z.float(), label[m], reduction="none")
    lam = w[cls[m]]
    ce_num, ce_den = (lam * ce).sum(), lam.sum()
    if word_index.shape[0] == 0:  # no word piece (for example every frame is PAD)
        return ce_num, ce_den, h.new_zeros(()), 0
    zw = lm_head(h[word_index[:, 0], word_index[:, 1]])[:, keep]
    logp = F.log_softmax(zw.float(), -1)
    kl = (ref_logp_words.exp() * (ref_logp_words - logp)).sum(-1)  # KL(ref ‖ student)
    return ce_num, ce_den, kl.sum(), kl.shape[0]
```

- Denominators are counted first, from the labels of every micro-batch in one accumulation window (they do not depend on the model). Each micro-batch back-propagates `ce_num / ce_den_total + beta * kl_sum / kl_cnt_total`. A window with `ce_den_total = 0` makes no update. With `kl_cnt_total = 0` only the KL term is set to 0.
- The reference log-probabilities come from the reference model in eval mode (no LoRA dropout), without gradients, at word-piece positions only. In stages where the reference and the student use different layouts, such as 3a, the mapping is built by dialogue, turn and the running index of the word piece inside the answer, not by time. It is used only after checking that the target tokens at matched positions agree. The user information available up to each word piece is also made the same on both sides.
- Projection to the vocabulary is done only at the positions needed. Holding logits for every position with B = 12, T = 2,048 and V = 152,064 takes 7.47 GB in bf16, or 14.9 GB with the reference side (18.7 GB for T = 2,560).

### C.3 Barge-in injection

```python
def cut_for_barge_in(turn, u0_f, c_f, spec):
    """Yield at the first legal decision frame at or after max(c_f, u0_f + 2).
    turn: output of build_agent_turn. u0_f: frame where the user starts. c_f: earliest frame the agent may yield.
    Returns (new_turn, kept_token_count, ss_frame); (None, 0, None) if the agent would not have started;
    (turn, all, None) if the turn ends before the cut."""
    lo = max(c_f, u0_f + 2)
    se_f = turn[0][0]
    if lo <= se_f:
        return None, 0, None  # the user spoke first: no agent turn, not a barge-in
    silent, last_ss = False, None
    for i, (t, y, x) in enumerate(turn):
        if y == spec.ss:
            if i == len(turn) - 1:
                break
            silent, last_ss = True, i
        elif y == spec.se:
            if silent and t >= lo:  # inside a long silence: simply do not resume
                n_tok = _count_tokens(turn[:last_ss], spec)
                return turn[: last_ss + 1], n_tok, turn[last_ss][0]
            silent = False
        decision_in_speech = y != IGNORE and not silent and y not in (spec.se, spec.ss)
        if decision_in_speech and t >= lo:
            return turn[:i] + [(t, spec.ss, spec.ss)], _count_tokens(turn[:i], spec), t
    return turn, _count_tokens(turn, spec), None


def _count_tokens(rows, spec):
    special = {IGNORE, spec.se, spec.ss, spec.pad, spec.epad, *spec.pause}
    return sum(1 for (_, y, _) in rows if y not in special)
```

Procedure on the data side (`cut_for_barge_in` was run in the same tests as C.1):

1. Fix the audio facts first: the user's start time u0 and the time c at which the agent's audio is cut (0.8 to 1.3 s after u0). If a group boundary (the audio onset of the next group) falls in that range, c is moved to it. Cutting at a boundary makes the tokens fed back equal to the tokens heard.
2. Call `cut_for_barge_in(turn, u0_f, c_f)` with `c_f = round(c / Δ) − LEAD`. SS is placed on the first decision frame at or after `max(c_f, u0_f + 2)`, never inside a forced run.
3. The agent's audio is cut with a 30 ms fade at `(SS frame + LEAD) × Δ`. Tokens that were fed back but not fully voiced are recorded as "not heard", and examples with more than 2 of them are dropped.
4. If no token is kept (SE, EPAD, SS), the agent produces no audio in this turn. If the user starts before SE it is not a barge-in, and nothing is injected.
5. Check what follows. An LLM judges whether the user's next utterance and the later answers are consistent with the history as heard (for example, whether they refer to a name or number that occurs only in the part that was cut). If not, the user utterance and the answers are regenerated from the heard history, and only those turns are re-synthesized.
6. Pairs such as "un" (keep going) and "un, change it to Sunday" (yield) go through the same cut and fade processing. At an ordinary sentence end the last mora is played out.

## Appendix D. Frame-budget simulation [Measured]

Conditions: 91 conversational Japanese replies (hand-written; they include katakana words, numbers and colloquial forms). The Qwen2/3 BPE was rebuilt from llama.cpp's vocabulary file (decode round trips checked on English and Japanese text). Morphological analysis used fugashi with unidic-lite. Timing is synthetic (mora length = 1/rate ± 15%, comma pause 0.15 to 0.35 s, full-stop pause 0.35 to 0.6 s).

Basic statistics: 0.579 tokens per mora, 0.619 tokens per character.

By grouping unit (speaking rates of 7.5 and 9.5 morae per second):

| Unit | Groups per second | Tokens per group | Lagging groups (7.5) | Lagging groups (9.5) | Maximum lag (9.5) |
|---|---|---|---|---|---|
| Token | 3.21 | 1.13 | 21.2% | 38.1% | 8 frames |
| Morpheme | 2.34 | 1.55 | 9.0% | 17.6% | 5 frames |
| Bunsetsu | 1.14 | 3.20 | 2.6% | 3.7% | 2 frames |
| Bunsetsu + merge | 1.11 | 3.28 | 0% | 0% | 0 |
| Between punctuation marks | 0.43 | 8.37 | 1.4% | 1.4% | 2 frames |

Results for adaptive groups (bunsetsu + merge + split):

| Rate (morae per second) | Groups per second | Tokens per group | Merges | Splits | Above pause_12 | Most common pause values |
|---|---|---|---|---|---|---|
| 6.5 | 1.09 | 2.96 | 14 | 60 | 0.38% (2/529) | 3 to 7 |
| 7.5 | 1.17 | 3.11 | 15 | 31 | 0.20% (1/499) | 2 to 6 |
| 8.5 | 1.26 | 3.21 | 16 | 14 | 0.21% (1/481) | 1 to 4 |
| 9.5 | 1.35 | 3.26 | 16 | 4 | 0.21% (1/471) | 1 to 4 |

Every case above pause_12 came after punctuation (a real silence) and can be expressed as SS ... SE.

Recomputed with the v1.2 planner (the dynamic programming of Appendix C.1). The two tables above look only at the lag of group heads. Merging removes the very head that was being checked, so they could not show how far the tokens inside a group had moved. The table below gives, for every token, the difference between the frame it was placed on and the frame it wants (audio onset − LEAD).

| Rate (morae per second) | Groups per second | Tokens per group | Tokens late by 0 / 1 / 2 frames | Advance (median / p90 / p99 / max, frames) | Bunsetsu boundaries dropped | Morpheme boundaries used | Gaps above 13 frames (SS ... SE / chained pauses) | Sentences rejected | Most common pause range |
|---|---|---|---|---|---|---|---|---|---|
| 6.5 | 1.27 | 2.54 | 99.9% / 0.1% / 0% | 2 / 6 / 9 / 18 | 3.1% (15/483) | 163 | 5 / 0 (of 631) | 0/91 | 3 to 7 |
| 7.5 | 1.34 | 2.73 | 99.9% / 0.1% / 0% | 2 / 6 / 9 / 16 | 3.1% (15/483) | 114 | 5 / 0 (of 582) | 0/91 | 2 to 6 |
| 8.5 | 1.39 | 2.90 | 99.9% / 0.1% / 0% | 1 / 5 / 8 / 14 | 3.1% (15/483) | 74 | 4 / 0 (of 542) | 0/91 | 1 to 5 |
| 9.5 | 1.46 | 3.03 | 99.9% / 0.1% / 0% | 1 / 5 / 8 / 12 | 3.1% (15/483) | 47 | 1 / 0 (of 515) | 0/91 | 1 to 5 |

"Advance" is how many frames earlier than its wanted frame a token is handed over. The talker receives up to 12 to 18 frames (about 1.0 to 1.4 s) of text ahead, and whether its speech holds up under that is checked with the real talker. Groups per second are per elapsed time, including the silences at punctuation. Counted over speech only, 7.5 morae per second gives 0.579 × 7.5 = 4.3 tokens per second (3.6 to 3.7 per elapsed second).

What this shows:

- The paper's design of pause_max = 12 and 17 added tokens was enough under these conditions (D5). Whether it is enough for Japanese in general is a hypothesis to check on real speech.
- The finer the unit, the fewer frames are left for declaring pauses. "The bunsetsu is the smallest workable unit in Japanese" is also a hypothesis, checked by comparing placement by bunsetsu, by morpheme and by punctuation span on the same audio (P1-4).
- Pause values are larger and more spread out than in English. This is the basis for R2.
- These values come from 91 hand-written sentences, synthetic timings and a tokenizer rebuilt from llama.cpp's vocabulary file. P0-7 measured them again with the official tokenizer (`docs/reports/M0-07-density.md`): the tokens are the same, and the script of this appendix prints the last table again. That script could start a group inside a character whose bytes are split over two tokens (14 groups at every rate). The planner of `saplex` cannot, and of the 14 bunsetsu that begin with such a character 12 to 14 lose their group boundary; the report has the table under this rule. The tables of this appendix cut the sentences into 600 bunsetsu; the rule of section 4.3.2 (issue #28) cuts them into 641, so the planner of `saplex` is no longer comparable with them one to one, and the report has both runs. The values stay provisional until re-measured with real TTS timings (the M1 gate). The sentences are kept in `tests/fixtures/sentences_ja.txt`, the measurement code and the random seed (0) in `scripts/density_sim.py`.

## Appendix E. Modal skeleton (an example. API names follow the official documentation as of 2026-12; check before use)

The demo of M1b is built differently: two Modal Servers in `src/saplex/serve/cloud_app.py`
(`07-serving.md`, section "Deployment"; `docs/decisions/0012-demo-on-modal-servers.md`). The skeleton below is the
plan that came before it.

```python
import modal

app = modal.App("saplex-ja-demo")
vol = modal.Volume.from_name("saplex-models")
image = modal.Image.debian_slim(python_version="3.10").uv_pip_install("saplex-ja")  # pin versions as in pyproject


# The GPU side is not public. Only the relay, which holds a proxy auth token, can connect (section 9.1).
# To cut latency, set region and routing_region together (routing_region only at the first deployment). See section 9.6
@app.cls(gpu="H200", image=image, volumes={"/models": vol}, max_containers=1, scaledown_window=180, timeout=3600)
@modal.concurrent(
    max_inputs=4
)  # status checks and one stream from the relay; one conversation is enforced by the admission slot and the engine
class Duplex:
    @modal.enter()
    def load(self):
        from saplex.serve.gateway_ws import build_engine

        self.engine = build_engine(profile="ja", model_dir="/models/saplex-ja")  # weights, compile, warm-up

    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        from saplex.serve.gateway_ws import build_app

        return build_app(self.engine, session_cap_s=180, idle_user_s=45, record=False)


@app.function(image=image, secrets=[modal.Secret.from_name("saplex-gateway")])  # CPU: admission and relay
@modal.asgi_app()
def gateway():
    from saplex.serve.lobby import build_gateway

    return build_gateway(
        budget_usd_month=100, gpu_min_day=60, per_ip_day=2
    )  # checks the ticket, then WSS to the GPU side
```

Ledger: before starting the GPU, admission records the claim on the single slot and the reservation of the worst-case cost of one visit in one transaction. It refuses admission when reserved plus spent would pass the cap. The reservation is settled against the actual figure at the end. The ledger lives in a persistent store with transactions and unique keys (candidates: a managed PostgreSQL, Cloudflare D1). Modal Dict is not used for the ledger, because it has not been confirmed that an update across several keys can be committed at once. The price includes CPU and memory.
