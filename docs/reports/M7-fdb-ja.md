# fdb-ja (M7-E3: the set and the smoke runs)

Protocol `configs/eval/fdb_ja.json` frozen at 4aa7e7b, amended once by Step B (multi_qa, room tone, calibration
systems, Haru-122B; decisions 0164-0166). One TTS (Irodori-TTS-v5-Small). No human listened (issue #51): every check
is automatic. Nothing is scored before task M7-D5 is merged.

| Set (private volume `saplex-fdb-ja`) | Value |
|---|---|
| Items | 800: 150 each of turn-taking, pause, interruption, backchannel, QA, and 50 multi_qa dialogues (4 questions); smoke set 11 (2 a scenario, 1 dialogue) |
| Voices | 20 + 2 smoke, designed from text, one reference clip each (11.9-19.0 s, all read right at the first try); 7-8 items per voice and scenario, 2-3 dialogues per voice |
| Room tone | pink, -58 dBFS RMS, seed 20261214, 300 s (`noise.wav`, equal to `protocol.noise()`); under every input and the loop's waits; input VAD unchanged (threshold 0.5, least silence 0.1 s) |
| Renoised inputs | 600 stored inputs re-checked with the tone: 19 dropped (span not heard as designed), refilled in 48 attempts; smoke 0 of 10 |
| Texts (five scenarios) | Gemma 4 31B run `20261214T064822Z`: 2,705 written; dropped 161 facts with no safe spelling (`texts.safe`), 29 near our training texts or the facts sets, 26 saying their own answer, 101 answered otherwise by Gemma, 675 twins |
| Texts (multi_qa) | four Gemma runs (`20261214T115226Z`, `T124136Z`, `T133543Z`, `T133614Z`; pilot `T114118Z` unused): 3,556 written, 288 passed the checks and differ from every set text; the lead's reading kept 58 (struck: wrong or ambiguous gold, changing fact, trivial chain, repeated topic); the build dropped 1 more twin; run `multi_qa-reviewed`, 6 left |
| Attempts | 1,185 for the 800 items (all builds); multi_qa 79 for 50 (29 dialogues dropped for a question of 4 voices not heard alone within 0.1 s, before such a question was made again with the next seed; then 23 of 23 at the first attempt) |
| Remakes | 5.4% of 1,937 utterances (limit 20%); multi_qa 0.7% of 274 |
| Dialogues | 200 question clips (median 3.8 s), sizes and VAD edges re-checked on CPU (all within 0.1 s); least input 0.44 h |
| Review of #352 | 110 interruption and QA items had a spelling a reply can hold by chance: 80 kept their safe spellings, 30 had none and were refilled (34 attempts) |
| Babble clip | `texts.BABBLE` in s01, its 3 speech segments joined (15.5 s), read right, one segment for the output VAD |

| Pause rebuild (B3) | Before (#352) | Rebuilt |
|---|---|---|
| Items with an undesigned silence >= 0.3 s in the user's turn | 78 of 150 | 0 of 150 (smoke 0 of 2) |
| Cut after a particle (else at the synthesis's own pause) | 149 of 150 | 9 of 150 (smoke 0 of 2) |
| Attempts | - | 225 for 150 (67 another silence, 8 timing) |
| Measured pause minus designed; span edges against design | - | median 0.017 s, max 0.112 s; median 0.032 s, max 0.098 s |

| Pin | Value |
|---|---|
| Irodori-TTS-v5-Small | `4d96f8a7c51ae62c70b89ee34b735e521eb074c6`, code `671c62b078acc6477662488d12da8e5814029e45`; codec Semantic-DACVAE-Japanese-32dim `47376ee24834d7a05a48ebabfe3cde29b3c5e214` |
| Haru-4B | `8d6e83bcd3701a76fc27a764965665da1df7da78`, code `91b2450779f1afdf1a877d7e3ff08c519ab50995` (haru-speech 0.2.1) |
| Haru-122B (not fetched) | `higurashi-ai/Haru-122B-A10B-Preview-NVFP4` `f3a93aa31f8619e6978a17a4826302dae448c252`, `haru_vllm` at `91b2450`, vLLM and vLLM-Omni 0.32.0 |
| J-Moshi-ext | `c4676f5aae2155bb20c300dd6c71b6115f97ec1f`; LLM-jp-Moshi-v1 `1b5ccfae9cb4f9e981af7538c55671175236af40`; moshi 0.2.2, sphn 0.1.12 |
| GPT-Live-1 | snapshot `gpt-live-1.1`, backend `gpt-6-luna`, voice `marin` |
| Silero-VAD | 6.3 |

| Smoke run (new smoke set, 11 items) | Outputs |
|---|---|
| ours-mouth (pack `M7-C2/20261214T000634Z`) | 11 of 11, complete |
| ours-mouth-head (that pack, head pack `M7-D3/20261214T062358Z`) | 11 of 11, complete |
| LLM-jp-Moshi-v1, J-Moshi-ext, Haru-4B | 11 of 11 each, complete |
| GPT-Live-1 | 11 of 11, complete; 197 s billed (about $0.16) |
| silent, babble (calibration, CPU) | 11 of 11 each, complete |

| Haru-122B plan (after E4's launch, if the money rule holds) | Value |
|---|---|
| Setup | one RTX PRO 6000 (96 GB, $3.39/h, about $4.5/h with CPU and memory); image `big`; `vllm serve --omni` with `haru_vllm.deploy haru_122b_nvfp4`; offline, frame by frame, one conversation at a time |
| Cost | fetch on CPU, image build, smoke, full run (about 4.4 h of input): about $20-35 |

The audio is not watermarked (SilentCipher's model is not on the model volume; the audio stays private).
