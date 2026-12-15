# fdb-ja (M7-E3: the set and the smoke runs; M7-E4: the other systems on the set)

Protocol `configs/eval/fdb_ja.json` frozen at 4aa7e7b, amended once by Step B (multi_qa, room tone, calibration
systems, Haru-122B, the real scorer; decisions 0164-0166, 0170). One TTS (Irodori-TTS-v5-Small). No human listened (issue #51): every check
is automatic. Nothing is scored before task M7-D5 is merged.

| Set (private volume `saplex-fdb-ja`) | Value |
|---|---|
| Items | 800: 150 each of turn-taking, pause, interruption, backchannel, QA, and 50 multi_qa dialogues (4 questions); smoke set 11 (2 a scenario, 1 dialogue) |
| Voices | 20 + 2 smoke, designed from text, one reference clip each (11.9-19.0 s, all read right at the first try); 7-8 items per voice and scenario, 2-3 dialogues per voice |
| Room tone | pink, nothing under 20 Hz (the first had 56.5% of its energy there), -58 dBFS RMS, seed 20261214, 300 s (`noise.wav`, equal to `protocol.noise()`, peak 227 of 32767); under every input and the loop's waits; input VAD unchanged (threshold 0.5, least silence 0.1 s) |
| Retoned inputs | every item checked again under the band-limited tone: set 10 of 800 failed (3 pauses with another silence of 0.3 s or more, 3 spans off, 4 dialogues with a question off), all rebuilt in 14 attempts; smoke 0 of 11. Speech turned down to fit under the tone: 206 of 800 items, at most 0.06 dB; samples that clip: 0 (21 had clipped under the first tone in inputs it was taken out of) |
| Earlier tone (first one) | 19 of 600 stored inputs failed and were refilled in 48 attempts |
| Texts (five scenarios) | Gemma 4 31B run `20261214T064822Z`: 2,705 written; dropped 161 facts with no safe spelling (`texts.safe`), 29 near our training texts or the facts sets, 26 saying their own answer, 101 answered otherwise by Gemma, 675 twins |
| Texts (multi_qa) | four Gemma runs (`20261214T115226Z`, `T124136Z`, `T133543Z`, `T133614Z`; pilot `T114118Z` unused): 3,556 written, 288 passed the checks and differ from every set text; the lead's reading kept 58 (struck: wrong or ambiguous gold, changing fact, trivial chain, repeated topic); the build dropped 1 more twin; run `multi_qa-reviewed`, 6 left |
| Attempts | 1,199 for the 800 items (all builds); multi_qa 83 for 50 (29 dialogues dropped for a question of 4 voices not heard alone within 0.1 s, before such a question was made again with the next seed; then 23 of 23 at the first attempt; 4 rebuilt under the new tone) |
| Remakes | 5.3% of 1,964 utterances (limit 20%); multi_qa 0.7% of 290 |
| Dialogues | 200 question clips (median 3.8 s), each heard alone again under the new tone; least input of the set 4.0 h |
| Review of #352 | 110 interruption and QA items had a spelling a reply can hold by chance: 80 kept their safe spellings, 30 had none and were refilled (34 attempts) |
| Babble clip | `texts.BABBLE` in s01, its 3 speech segments joined (15.5 s), read right, one segment for the output VAD; no answer of the sets in its text or in Qwen3-ASR's transcript of it, each looped |

| Pause rebuild (B3) | Before (#352) | Rebuilt |
|---|---|---|
| Items with an undesigned silence >= 0.3 s in the user's turn | 78 of 150 | 0 of 150 (smoke 0 of 2) |
| Cut after a particle (else at the synthesis's own pause) | 149 of 150 | 9 of 150 (smoke 0 of 2) |
| Attempts | - | 225 for 150 (67 another silence, 8 timing) |
| Measured pause minus designed; span edges against design | - | median 0.010 s, max 0.093 s; median 0.008 s, max 0.098 s (measured again under the new tone) |

| Pin | Value |
|---|---|
| Irodori-TTS-v5-Small | `4d96f8a7c51ae62c70b89ee34b735e521eb074c6`, code `671c62b078acc6477662488d12da8e5814029e45`; codec Semantic-DACVAE-Japanese-32dim `47376ee24834d7a05a48ebabfe3cde29b3c5e214` |
| Haru-4B | `8d6e83bcd3701a76fc27a764965665da1df7da78`, code `91b2450779f1afdf1a877d7e3ff08c519ab50995` (haru-speech 0.2.1) |
| Haru-122B (fetched, 66 lock rows; no V1 on the hub on 2026-12-14) | `higurashi-ai/Haru-122B-A10B-Preview-NVFP4` `f3a93aa31f8619e6978a17a4826302dae448c252`, `haru_vllm` at `91b2450`, vLLM and vLLM-Omni 0.32.0 |
| J-Moshi-ext | `c4676f5aae2155bb20c300dd6c71b6115f97ec1f`; LLM-jp-Moshi-v1 `1b5ccfae9cb4f9e981af7538c55671175236af40`; moshi 0.2.2, sphn 0.1.12 |
| GPT-Live-1 | snapshot `gpt-live-1.1`, backend `gpt-6-luna`, voice `marin` |
| Silero-VAD | 6.3 |

| Smoke run (smoke set of 11, under the new tone; the runs on the first tone were removed) | Outputs |
|---|---|
| ours-mouth (pack `M7-C2/20261214T000634Z`) | 11 of 11, complete |
| ours-mouth-head (that pack, head pack `M7-D3/20261214T062358Z`) | 11 of 11, complete |
| LLM-jp-Moshi-v1, J-Moshi-ext, Haru-4B | 11 of 11 each, complete |
| GPT-Live-1 | 11 of 11, complete; 197 s billed (about $0.16); audio in real time: at most 0.17 s queued, 0.03 s at an overlap's start; no event to stop playback |
| silent, babble (calibration, CPU) | 11 of 11 each, complete |

| M7-E4 on the set (800 items, protocol frozen at 4f02ff8; nothing of these systems scored) | Run id | Containers | Outputs |
|---|---|---|---|
| LLM-jp-Moshi-v1 | `ap-MICEpWhcuIrY57tSTdfu1v` | 2 L4 | 800 of 800, complete |
| J-Moshi-ext | `ap-ce9xkzklC9IB3O1nuioEfP` | 1 L4 | 800 of 800, complete |
| Haru-4B | `ap-xPhtocByTOUc90X7B2wf1M` | 2 L4 | 800 of 800, complete |
| GPT-Live-1 | `ap-wywnTAqccEXPVYF5CLb3R5` | waves of up to 10 sessions (CPU) | 800 of 800, each closed with its usage; 15,239 s billed (about $12.70); 1 rate limit and 3 closed connections, run again; median round trip 46.6 ms |
| silent, babble (calibration, CPU) | `ap-biSFmaK9ASzhzPvBzZdqaE`, `ap-aOx6uNojFdwcQoeiuYXyAW` | 3 CPU each | 800 of 800 each, complete |
| Calibration on the set (real scorer) | `ap-TGbGr4D4jZ9ltxPmRgkgwq` | 1 L4 | silent and babble 950 rows each, one for each id; every pinned value as expected, no problem |

| Real scorer on the smoke set (calibration systems only; scored again with each segment heard alone) | Value |
|---|---|
| silent (14 rows) | TOR 0, pause TOR 0, interruption and backchannel applicable 0, QA right 0 and answered 0, multi_qa right 0 and answered 0: as pinned; no word heard (no VAD speech) |
| babble (14 rows) | TOR 1, pause TOR 1, interruption applicable 1, stopped 0, backchannel applicable 1, kept 1, QA right 0, multi_qa right 0: as pinned; its transcript is the looped text, no answer in it |
| Qwen3-ASR on digital silence (never asked by the scorer) | "はい。" on 1, 2 and 10 s; "このようにして、" on 30 s |
| Loop | a system that never stops holds each turn the 60 s cap (babble: questions at 0.5, 64.7, 127.8 and 191.0 s; input 3.5 min) |

| Limits, left as they are | Bound |
|---|---|
| A segment over 10 s is cut for the recognizer at its quietest 20 ms, inside the segment | low risk: a word at the cut may be heard twice or not at all |
| `untone` (the first tone taken out) at the 21 samples that had clipped under it | off by at most the first tone's peak (213 of 32768) |
| Pause spans after the new tone | checked within 0.1 s of the last measurement (`checks.timing`) |
| Haru-122B: run-time downloads (`HF_HUB_OFFLINE=1`) | none in its smoke logs; FlashInfer compiles its sampler in each container (part of the load) |

| Haru-122B (M7-E4) | Value |
|---|---|
| Setup | one RTX PRO 6000 (96 GB, about $4.5/h with CPU and memory); image `big` on `nvidia/cuda:13.0.3-devel-ubuntu24.04` (FlashInfer compiles at startup) with libGL; `vllm serve --omni` with `haru_vllm.deploy haru_122b_nvfp4` (NvFp4 MoE backend VLLM_CUTLASS); offline, frame by frame, one conversation at a time |
| Smoke on the frozen inputs | 11 of 11 complete; load 235 s; run 106.5 s for 217.7 s of input (real-time factor 0.49); GPU 86.2 of 97.9 GB |
| Smoke again (server on 127.0.0.1, bias asserted) | 11 of 11 complete; load 281 s; run 132.3 s for 208.4 s of input (real-time factor 0.63); GPU 86.2 of 97.9 GB |
| Full run on the set (app `ap-NDO9K0trR9lqwUKg4Ebiha`, 2026-12-14) | 800 of 800 complete, no problems; load 225 s; run 6,190 s for 16,115 s of input (real-time factor 0.38); GPU 86.2 of 97.9 GB; one container, $8.30; not scored here |

The audio is not watermarked (SilentCipher's model is not on the model volume; the audio stays private).
