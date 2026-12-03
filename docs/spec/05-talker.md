# 05 Talker

A Moshi-style model that voices the thinker's fed stream. It never sees the user's audio (user stream
embeddings fixed at zero) [Paper].

| Item | Design |
|---|---|
| Base | LLM-jp-Moshi-v1 (Apache-2.0): temporal 32 layers x 4096, depth 6 layers x 1024, 8 codebooks |
| Candidates | D: all 32 layers frozen + rank-16 LoRA + text projections (tried first). A: first 8 layers, full fine-tune (the paper's shape). B: every 4th layer. C: first 16 layers |
| Text input | Frozen copy of the Qwen embedding table (hash pinned) + trained linear projections, one for temporal (2048 -> 4096) and one for depth (2048 -> 1024) |
| Control rows | The talker owns and trains its own rows for the 17 control tokens. It never depends on the thinker's `pin` (which does not exist when talker v0 is trained) |
| Projection init | Ridge least squares over tokens whose surface form matches exactly between the Qwen and LLM-jp-Moshi tokenizers; below 1,000 pairs use random init with matched output RMS; always run a projection-only warm-up [Ext] |
| Input stream | The thinker's fed stream with pause -> PAD, after the Japanese canonicalizer |
| Lead | `fed[t]` pairs with `codes[t]`. The lead is already in the stream (see 02). `text_lead_frames` is used only for the end flush of LEAD + 1 frames |
| Voice | 60-frame voice prompt + transcript, then 12 silent frames. Designed (synthetic) voices only |
| Sampling | coarse codebook temperature 0.8, top-k 250 |

Rules:

- **Key audit.** Classify every key of the modified model as copied, new, explicitly discarded or fixed at
  zero. Unexplained missing keys and shape mismatches must be zero (the upstream loader uses `strict=False`
  and does not check missing keys).
- **Optimizer audit.** The big embedding table must not be registered with the optimizer (upstream leaves it
  trainable by default).
- **Pulse test.** One word at tick 22 produces sound starting at logical frame 25, offline and streaming.
- **Canonicalizer.** Map tokens unseen in talker training to seen equivalents (punctuation variants, brackets
  to PAD). Refuse a mapping that changes the word or its pronunciation.
- **Coverage.** Dialogue agent audio plus 15,000 coverage sentences; keep a manifest of word, reading and
  context, and report measured coverage.
- **Evaluation.** Kana CER via ASR round trip, plus recognition that outputs kana directly (kanji transcripts
  converted to kana can hide misreadings), plus listening for dates, counters and names.
- **Order of experiments.** D first (isolates the text-input replacement), then A to C on the same data,
  vocabulary, voice and test set. Measure speed and peak memory of D next to the thinker before training it
  for long.

Training (starting values): batch 4, cosine, 5% warm-up, 96 s crops; D: projections and control rows only for
500 to 1,000 steps at 2e-4, then LoRA 2e-5 and projections 1e-4; A to C: 1e-4. Listen to free-running
samples every 250 steps (teacher-forced loss misses collapse into silence). Loss: mean cross-entropy over the
8 codebooks, excluding the voice prompt, the spacer and audio before the first word.
