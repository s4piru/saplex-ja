# Outside sources for the release blog post

Papers, model cards and licences of the other systems, collected from the web on 2026-12-14 for
`docs/blog/summary.md`. [V] = read on the linked page that day. [NV] = not verified (what was tried is said). Where
sources disagree, both are given. Numbers are the authors' own claims unless stated otherwise.

## 1. The paper we implement and its code

- [V] Title: "An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex, Word-Level Spoken Dialogue"; arXiv:2611.14774, v1 submitted 10 Nov 2026; authors Tairan Chen, Richard Yucheng He, Yihang Liu, Baodong Cao, Chen Xu (no affiliations on the abstract page); paper licence CC BY 4.0. https://arxiv.org/abs/2611.14774
- [V] Abstract claim: a frozen general-purpose multimodal LLM can be adapted into a word-level full-duplex spoken dialogue system with little data; "thinker-talker cascade" on an 80 ms frame clock; 97M trained parameters (adapters and new token embeddings); four-stage curriculum of about 30 GPU-hours; competitive with open-source systems trained on far more speech on Full-Duplex-Bench and InteractionBench. https://arxiv.org/abs/2611.14774
- [V] The arXiv page links no code; the code is at github.com/avera-labs/AwakenFullDuplex-Qwen3Omni, organisation "AveraLabs" (same five authors). https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni
- Method in plain sentences [V, README] https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni :
  - The "thinker" is the Qwen3-Omni-30B-A3B-Instruct thinker, kept frozen (the base model is turn-based).
  - Time is cut into 80 ms frames (12.5 Hz); the thinker gets one position per frame and emits one agent-text token per frame: a word piece, a pause token, PAD, SS (yield) or SE (take the floor).
  - User audio (24 kHz) is encoded by the frozen Mimi codec (8 codebooks per frame) and read through a trained audio adapter.
  - Trained on the thinker: about 97.4M parameters = attention LoRA 13.4M + user-audio adapter 75.5M + channel-fusion layer 8.4M + 17 timing-token embeddings.
  - Four stages: (1) audio alignment, adapter only, ASR read-out on 17,210 items; (2) pause timing, pause tokens + rank-16 LoRA, 760 single-turn items; (3) turn-taking, two-channel format, 12,146 dialogues; (4) barge-in and backchannel, 36,621 dialogues then 42,229 sequences (incl. 701 backchannel dialogues x8). About 30 GPU-hours (30.5 on one B200).
  - A separate "talker" (Moshi-style; lineage from NVIDIA PersonaPlex; 8-layer temporal + 6-layer depth transformer) voices the text 3 frames (240 ms) later as 8 Mimi codebooks; trained in one stage, 2.65 h on one B200, 36,996 synthesized examples.
  - No voice-activity detector is used.
- Reported results [V, README tables; "Awaken numbers are from our runs; every other number is the benchmark's published result"; latencies in seconds] https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni :
  - Full-Duplex-Bench v1.0, pause handling TOR (lower better): synthetic 0.170 / Candor 0.267 (PersonaPlex 0.584/0.662, Moshi 0.985/0.980, Freeze-Omni 0.642/0.481, Gemini Live 2.0 API 0.255/0.310, GPT-Realtime API 0.010/0.120).
  - v1.0 backchannel frequency 0.073/s (PersonaPlex 0.025, Moshi 0.001); smooth turn-taking latency 0.44 (PersonaPlex 0.070, Moshi 0.265, GPT-Realtime 1.470); interruption relevance 2.681/5 (PersonaPlex 4.210, Freeze-Omni 3.615, GPT-Realtime 3.850).
  - v1.5 user interruption: response rate 0.42, stop/response latency 0.75/0.64 (Moshi 0.50, 1.16/1.47; GPT-4o Realtime 0.78, 0.23/1.50).
  - InteractionBench: spoken task 26%, grounded 53%, coherence 47, whisper & volume 5%; best among open systems on grounded (next 35%, Freeze-Omni) but below the API systems (GPT-Realtime 67% grounded, Gemini Live 88%).
  - Caveat stated by the authors: per-behaviour sets are small; differences of a few points may be run-to-run variation; API systems are "for reference only".
- [V] Languages: English only (README attribute table; HF card). https://huggingface.co/openmartdev/AwakenFullDuplex-Qwen3Omni
- [V] Licence: code Apache 2.0; weights "pending", licence "has not been decided yet" (HF metadata tag "other"); parts carry other terms: Qwen3-Omni Apache 2.0, Moshi/Mimi weights CC-BY 4.0, PersonaPlex, a default voice prompt made with a commercial TTS service whose terms were "still being confirmed". https://huggingface.co/openmartdev/AwakenFullDuplex-Qwen3Omni
- [V] Hardware (HF card): Linux, one NVIDIA GPU, CUDA 12.8; measured on one H200 (141 GB), peak about 112 GB, real-time factor about 0.66; more than an 80 GB GPU holds. https://huggingface.co/openmartdev/AwakenFullDuplex-Qwen3Omni
- [NV] Release date of the code and weights: neither page gives one (only "2026" in BibTeX).

## 2. Qwen models

- Qwen3-Omni [V] https://arxiv.org/abs/2509.17765 : "Qwen3-Omni Technical Report", arXiv:2509.17765, submitted 22 Sep 2025, 38 authors (first Jin Xu, last Junyang Lin; QwenLM GitHub). "Thinker-Talker MoE architecture"; theoretical cold-start end-to-end first-packet latency 234 ms; talker predicts multi-codebook codec tokens with a causal ConvNet; text 119 languages, speech understanding 19, speech generation 10; variants 30B-A3B (Instruct), Thinking, Captioner; Apache 2.0.
- Qwen3-Omni-30B-A3B-Instruct card [V] https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct : licence apache-2.0; Instruct = thinker + talker (audio/video/text in, audio/text out); Thinking = thinker only, text out; Captioner = audio captions. Japanese is in both speech input and speech output lists. No numeric latency on the card.
  - Disagreement: name "30B-A3B" (about 30B total, 3B active) vs Hub safetensors metadata "35B params".
- Qwen3-TTS [V] https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base : Apache-2.0; text-to-speech with 3-second voice cloning (Base), CustomVoice and VoiceDesign variants, sizes 1.7B and 0.6B; 12 Hz tokenizer (12.5 FPS in the card's table); 10 languages incl. Japanese; claimed end-to-end latency "as low as 97ms"; paper arXiv:2601.15621 (Jan 2026). Hub metadata lists the 1.7B Base at 2B params.
- Qwen3-ASR [V] https://huggingface.co/Qwen/Qwen3-ASR-1.7B : Apache-2.0; speech recognition + language ID; 1.7B and 0.6B; 30 languages incl. Japanese, plus 22 Chinese dialects; paper arXiv:2601.21337 (Jan 2026).
- Qwen3-ForcedAligner-0.6B [V] https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B : Apache-2.0; non-autoregressive; aligns a transcript with audio, word/character timestamps, up to 5 minutes of speech; 11 languages incl. Japanese; described in arXiv:2601.21337.

## 3. Moshi (Kyutai)

- [V] "Moshi: a speech-text foundation model for real-time dialogue", arXiv:2410.00037, v1 17 Sep 2024, v2 2 Oct 2024; Défossez, Mazaré, Orsini, Royer, Pérez, Jégou, Grave, Zeghidour. https://arxiv.org/abs/2410.00037
- [V] Abstract: speech-to-speech generation from a text LM backbone, speech as residual-quantizer codec tokens; models its own speech and the user's as parallel streams ("multi-stream"), removing explicit speaker turns; "Inner Monologue" = time-aligned text tokens predicted as a prefix to audio tokens, improving linguistic quality and enabling streaming ASR and TTS; theoretical latency 160 ms, about 200 ms in practice; "first real-time full-duplex spoken large language model". https://arxiv.org/abs/2410.00037
- [V] Abstract's critique of cascades: VAD + ASR + text LLM + TTS chains give multi-second latency, lose non-linguistic cues (emotion, non-speech sounds) and ignore overlap, interruptions and interjections. https://arxiv.org/abs/2410.00037
- [V] Repository: Mimi codec 24 kHz input, 12.5 Hz, 80 ms frame, 1.1 kbps; latency 160 ms = 80 ms frame + 80 ms acoustic delay, as low as 200 ms on an L4; 7B Temporal Transformer + small Depth Transformer; PyTorch needs about 24 GB GPU; MLX (4/8-bit) on Apple silicon; code MIT (Python), Apache (Rust); weights CC-BY 4.0. https://github.com/kyutai-labs/moshi
- [NV] Spoken languages of Moshi: not named on the repo page or the abstract.

## 4. Japanese full-duplex models

J-Moshi / J-Moshi-ext (Nagoya University, Higashinaka lab, HF org nu-dialogue)
- [V] Paper "Towards a Japanese Full-duplex Spoken Dialogue System", arXiv:2506.02979, 3 Jun 2025, Ohashi, Iizuka, Jiang, Higashinaka; Interspeech 2025; "first publicly available full-duplex spoken dialogue model for Japanese", built on Moshi. https://arxiv.org/abs/2506.02979
- [V] Data (paper HTML): pre-training J-CHAT, 68,892 h in Table 1 (text also says "approximately 60,000 hours" train split and "69,000 hours"); fine-tuning 344 h stereo = Japanese CallHome 16 h, CSJ 12 h, Travel Agency 115 h, Casual 148 h, Consultation 53 h; J-Moshi-ext adds 602 h multi-stream-TTS synthetic data (JapanesePersonaChat 94, JapaneseEmpatheticDialogues 102, Japanese Daily Dialogue 44, RealPersonaChat 362). Compute: pre-training 128 V100 32GB for 36 h; J-Moshi fine-tuning 16 V100 for 2 h. https://arxiv.org/html/2506.02979
- [V] Licence CC BY-NC 4.0 (no commercial use); "research use only"; base kyutai/moshiko-pytorch-bf16; inference needs Linux GPU with at least 24 GB VRAM, no macOS. https://huggingface.co/nu-dialogue/j-moshi-ext and https://huggingface.co/nu-dialogue/j-moshi
- [NV] J-Moshi-ext fine-tuning GPU count/time: paper gives 2,401 steps only.

LLM-jp-Moshi-v1 (NII LLMC / LLM-jp dialogue WG)
- [V] NII press release 25 Feb 2026: released under Apache 2.0, "commercially usable"; NII calls it the world's first commercially usable Japanese full-duplex model; trained on ABCI 3.0; J-CHAT (podcast dialogue, about 69,000 h) for pre-training, LLM-jp-Zoom1 (Zoom chit-chat, about 1,000 h, "to be published soon") for fine-tuning; architecture Moshi, about 7B parameters; beat J-Moshi on naturalness and meaningfulness (crowd ratings) on LLM-jp-Zoom1, Tabidachi, Japanese CallHome. https://www.nii.ac.jp/news/upload/nii_newsrelease_20260225.pdf
- [V] HF card: Apache-2.0; base kyutai/moshiko-pytorch-bf16; Linux GPU 24 GB+, no macOS; `moshi<=0.2.2`; paper IWSDS 2026. https://huggingface.co/llm-jp/llm-jp-moshi-v1
  - Disagreement: about 7B (NII) vs "8B params, BF16" (Hub metadata).
- [V] Paper: "Effects of Dialogue Corpora Properties on Fine-Tuning a Moshi-Based Spoken Dialogue Model", Abe et al., IWSDS 2026 (Feb 2026), pp. 104-108. https://aclanthology.org/2026.iwsds-1.10/
- [V] Project page scores (naturalness, LLM-jp-Zoom1 test): 3.34 vs J-Moshi 2.43 (real audio 4.51). https://llm-jp.github.io/llm-jp-moshi

Haru-4B and Haru-122B (higurashi Inc., HF org higurashi-ai)
- [V] Repository: Haru-4B released 2026-11-13; Haru-122B-A10B-Preview released 2026-12-03 (bf16, NVFP4 for Blackwell, GGUF); code and both weights Apache 2.0; "released for research"; not reliable on facts, does not follow instructions like an assistant. https://github.com/higurashi-ai/Haru
- [V] Architecture: user audio, model audio and model text summed into one LM position per frame; audio = 64-dim continuous latent (no discrete tokens) from the causal VibeVoice acoustic tokenizer (24 kHz, 3200 samples per latent); one-step MeanFlow MLP head; 7.5 Hz = one frame per 133 ms; 9 languages incl. Japanese. https://github.com/higurashi-ai/Haru
- [V] Haru-4B: Qwen3.5-4B text backbone; about 12 GB GPU. https://huggingface.co/higurashi-ai/Haru-4B
- [V] Haru-4B blog (13 Nov 2026, Rikuto Kotoge): pre-trained on 40M+ hours of speech in 160+ languages, 13M+ hours of separated two-channel dialogue; no LLM-generated dialogue or TTS speech; 256 B200 for about 8 days; about 65 ms end-to-end on an M1 Max (excluding up to 133 ms framing); no quantitative benchmark reported. https://blog.higurashi.ai/melte/haru4b/
- [V] Haru-122B-A10B-Preview-NVFP4: from Qwen/Qwen3.5-122B-A10B; 122B total / 10B active (Hub lists 123B); routed experts NVFP4 via QAT, rest bf16; SFT on 300 h synthetic full-duplex dialogue + real two-channel recordings ("details later"); about 80 GB, one Blackwell GPU (RTX PRO 6000, B200, B300, DGX Spark); bf16 build about 250 GB; codec parameters from Microsoft VibeVoice (MIT). https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-NVFP4
- [NV] Japanese share of Haru training data: not stated anywhere opened.

Other openly released Japanese full-duplex model found
- [V] aunvox-duplex-ja (genai-craft): fine-tuned from HIT-TMG/Lychee-FD (Step-Audio-2-mini family), about 13B, NF4 4-bit; response content from a separate LLM; trained on Japanese dialogue audio (Copyright Act Art. 30-4) + Irodori-TTS synthetic dialogues; "Aunvox Model License v1.0": free for research/personal/non-commercial, commercial needs permission; gated (only the public part was read). https://huggingface.co/genai-craft/aunvox-duplex-ja
- [NV] Lychee-FD itself and its licence: not opened.

## 5. Closed real-time voice models

- [V] OpenAI "GPT-Live-1", launched in the API 10 Sep 2026 (first in ChatGPT); full-duplex, one model over incoming and outgoing audio (not STT -> LLM -> TTS); native ASR transcripts and turn detection; can delegate reasoning/tools to a backend model (e.g. GPT-6 Astra); $0.05 per minute, backend billed separately; claims +30 points on Full Duplex Bench over GPT-Realtime-2.1; no language list, Japanese not mentioned. https://openai.com/index/introducing-gpt-live-1-in-the-api/
- [V] Model page `gpt-live-1`: deprecated, shutdown 1 Jun 2027, recommends `gpt-live-1.1`; endpoint `v1/live/sessions` only; audio+text in/out; active $0.05/min, standby $0.02/min. https://developers.openai.com/api/docs/models/gpt-live-1
- [V] `gpt-live-1.1` (the id our report used): multilingual (no list), more accurate transcription, more consistent accent across languages; same endpoint and price. https://developers.openai.com/api/docs/models/gpt-live-1.1
- [NV] Voice "marin" (used in our run): not listed on either page opened; the launch post lists 12 other voice names.
- [V] Google "Gemini Live API": interruption at any time, 70 languages (no list on the page), "Proactive audio"; only model id shown `gemini-4-live`; no date. https://aistudio.google.com/docs/live-api
- [V] Amazon "Nova 2.5 Sonic" (Bedrock, amazon.nova-2-5-sonic): speech-to-speech in one model, launched 5 Oct 2026, interruptions with configurable turn detection, code-switching, available in ap-northeast-1 (Tokyo); Japanese support not stated on the card. https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-5-sonic.md

## 6. Background literature

- Cascade and VAD limits: [V] see Moshi abstract in section 3 (latency of chained components, lost paralinguistics, no overlap). https://arxiv.org/abs/2410.00037 ; [NV] no separate primary source on VAD silence-threshold turn-taking was opened.
- [V] dGSLM, "Generative Spoken Dialogue Language Modeling", Nguyen et al. (incl. Dupoux), arXiv:2203.16502, Mar 2022: textless; dual-tower transformer with cross-attention over two channels of discovered speech units; about 2,000 h of two-channel Fisher audio, no text. https://arxiv.org/abs/2203.16502
- [V] SyncLLM, "Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents", Veluri et al., arXiv:2409.15594, Sep 2024, EMNLP 2024: adds time synchronisation to Llama3-8B so it runs with the real-world clock; tested with up to 240 ms latency; about 212k h synthetic + 2k h real dialogue. https://arxiv.org/abs/2409.15594
- [V] Freeze-Omni, Wang et al., arXiv:2411.00774, Nov 2024: speech in/out attached to a text LLM kept frozen throughout training (avoids forgetting); ASR/TTS paired data + 60,000 text Q&A, 8 GPUs; duplex style via multi-task training. https://arxiv.org/abs/2411.00774
- [V] SALMONN-omni, Yu et al., arXiv:2411.18138, Nov 2024: codec-free (embeddings, not codec tokens) full-duplex model that hears its own speech and background while speaking; a "thinking" mechanism for asynchronous text and speech; evaluated on turn-taking, barge-in, echo cancellation. https://arxiv.org/abs/2411.18138
- [V] OmniFlatten, Zhang et al. (Alibaba Tongyi authors), arXiv:2410.17799, Oct 2024: a text LLM turned into a full-duplex speech-text model in three stages (modality alignment, half-duplex, full-duplex) by "flattening" streams, backbone unchanged. https://arxiv.org/abs/2410.17799
- [V] MinMo, Chen et al., arXiv:2501.06282, Jan 2025: about 8B; 1.4M h speech; full-duplex; full-duplex latency about 600 ms theoretical, 800 ms practical. https://arxiv.org/abs/2501.06282
- [V] MiniCPM-o 2.6 (OpenBMB): Apache-2.0; 8B in the text (Hub: 9B); real-time speech conversation in English and Chinese, multimodal live streaming; "full-duplex" not used on the card; technical report 2025-01-24. https://huggingface.co/openbmb/MiniCPM-o-2_6
- [V] Full-Duplex-Bench v1.0, Lin et al. (Hung-yi Lee group), arXiv:2503.04721, Mar 2025, ASRU 2025: four behaviours: pause handling, backchanneling, (smooth) turn-taking, user interruption; automatic metrics. https://arxiv.org/abs/2503.04721
- [V] v1.0 metrics (as used in Awaken README): TOR = share of samples where the model takes the turn; backchannel frequency per second and JSD of timing; turn-taking and interruption latency; GPT-4-turbo judge rates relevance 0-5; samples: 353 pause (137 synthetic + 216 Candor), 55 backchannel, 119 turn-taking, 200 interruption. https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni
- [V] v1.5, arXiv:2507.23159, Jul 2025, ICASSP 2026: overlap handling in four scenarios: user interruption, user backchannel, talking to others, background speech; metrics: behaviour categories, stop latency, response latency, prosodic adaptation. https://arxiv.org/abs/2507.23159
- [V] Repo versions: v2.0 arXiv:2510.07838 (multi-turn with an automated examiner, LLM judge), v3.0 arXiv:2604.04847 (tool use under disfluent real speech); Candor clips only via BetterUp's gated repo under the CANDOR licence; repo licence type not named on the page. https://github.com/DanielLin94144/Full-Duplex-Bench
- [V] Turn-taking timing: Stivers et al., "Universals and cultural variation in turn-taking in conversation", PNAS 106(26):10587-10592, 2009: 10 languages; gaps cluster near zero (mode 0 ms), language means within about 250 ms of the cross-language mean; Japanese mean +7 ms, the fastest. https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608/
- [V] Inoue et al., "Multilingual and Continuous Backchannel Prediction: A Cross-lingual Study", arXiv:2512.14085, Dec 2025: about 300 h dyadic Japanese/English/Chinese; Japanese backchannel cues rely on short-term linguistic information, English and Chinese more on silence and prosody. https://arxiv.org/abs/2512.14085
- [V] Noguchi, Katagiri, Den, LREC 2014: Japanese corpus of "backchannel relevance places" from 28,983 key presses by 89 listeners; backchannels at those places rated more natural. https://aclanthology.org/L14-1563/
- [NV] "Japanese use about twice as many aizuchi as Americans" (Maynard 1986/1993): only in secondary sources from a search; primary not opened.

## 7. Data others use

- J-CHAT [V] card: Japanese dialogue speech from YouTube and podcasts; CC-BY-NC 4.0 (metadata "other"); gated; use "solely for the purpose of JAPANESE COPYRIGHT ACT ARTICLE 30-4"; "Commercial use is not admitted"; by SaruLab (U. Tokyo). https://huggingface.co/datasets/sarulab-speech/J-CHAT
  - [V] Paper arXiv:2407.15828 (v1 22 Jul 2024, v2 2 Apr 2026): "76,000-hour" corpus. https://arxiv.org/abs/2407.15828
  - Disagreement on size: 76,000 h (J-CHAT abstract) vs about 69,000 h (NII release, LLM-jp-Moshi card) vs 68,892 h (J-Moshi Table 1).
- [V] DuplexChat (SaruLab): two-speaker podcast dialogue manifests only (no audio): about 132,723 h Japanese and 282,634 h English; MIT for the manifests, audio rights stay with right holders; users re-download and separate into stereo. https://huggingface.co/datasets/sarulab-speech/DuplexChat
- Common Voice Japanese:
  - [V] Common Voice datasets are "exclusively available through Mozilla Data Collective" since Oct 2025. https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0
  - [V] Latest Scripted Speech release v28.0 ("2026-12" data cut-off); download via MDC browser, API or SDK. https://github.com/common-voice/cv-dataset
  - [NV] CC0-1.0 licence, Japanese hours (search snippet: v25.0, 725.11 h, 371.92 h validated, 7,813 speakers) and the "do not identify speakers" term: MDC dataset pages load by script (empty when fetched), MDC API returned 403, the HF mirror v11 returned 401. Snippet source: https://datacollective.mozillafoundation.org/datasets/cmn2hm68r01n4mm071qux43yu
- Emilia [V]: Emilia about 101.7k h, CC BY-NC 4.0 (non-commercial only); Emilia-YODAS about 113.9k h, CC BY 4.0; Japanese 1.7k h + 1.1k h; papers arXiv:2407.05361, 2501.15907. https://huggingface.co/datasets/amphion/Emilia-Dataset
- Irodori-TTS [V]: Japanese TTS, rectified-flow diffusion transformer, about 1.19B (v5-Small), latents from Semantic-DACVAE-Japanese-32dim (25 fps, 48 kHz); weights MIT; training data not named, licence of data not stated. https://huggingface.co/Aratako/Irodori-TTS-v5-Small
  - [V] Report arXiv:2612.20156 (12 Dec 2026, Chihiro Arata): about 123,000 h of speech; zero-shot cloning, voice design, tags; 95.1% kanji reading accuracy on its benchmark. https://arxiv.org/abs/2612.20156
- CALLHOME Japanese [V]: 120 telephone calls between native speakers (80 train, 20 dev, 20 eval released); TalkBank transcripts, cite references, no fee stated. https://talkbank.org/ca/access/CallHome/jpn.html
  - [V] LDC Second Edition LDC2026S02 (Jan 2026 newsletter): 49 h, 120 calls; non-members $3,000; members via their account. https://linguistlist.org/issues/37/224/
  - [NV] LDC catalog pages (LDC96S37, LDC2026S02 README): "temporarily unavailable" (maintenance) on every try.
- CSJ [V]: about 661 h, 3,302 recordings, 7.52M words, 1,417 speakers; about 90% monologue. https://clrd.ninjal.ac.jp/csj/en/data-index.html
  - [V] Fees (excl. tax): academic student 25,000 yen, academic non-student 50,000 yen; general 250,000 yen; commercial 500,000 yen (2 years, 10 users), 5M yen, or 10M yen (unlimited users). https://clrd.ninjal.ac.jp/csj/en/fee.html
- CEJC [V]: 200 h of everyday conversation, 577 conversations, 1,675 speaker slots (862 distinct), about 2.4M words, with video; public release March 2022; per-speaker mono recorders + one stereo room recorder. https://anlp.jp/proceedings/annual_meeting/2022/pdf_dir/E8-1.pdf
  - [V] Access: free online search (Chunagon) with registration, no audio download; full data only under a paid contract. https://www2.ninjal.ac.jp/conversation/cejc.html
  - [NV] CEJC price and commercial terms: NINJAL CEJC sub-pages returned 403; contract PDFs (CEJC_Commercial_SAMPLE.pdf) not opened.
