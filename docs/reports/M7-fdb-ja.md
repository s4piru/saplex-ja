# fdb-ja (M7-E3: the set and the smoke runs)

Protocol `configs/eval/fdb_ja.json` frozen at 4aa7e7b; M7-E3 filled its pins only. One TTS (Irodori-TTS-v5-Small).
No human listened (issue #51): every check is automatic. Nothing is scored before the owner's 'fdb-ja: run ours'.

| Set (private volume `saplex-fdb-ja`) | Value |
|---|---|
| Items | 750: 150 each of turn-taking, pause, interruption, backchannel, QA; smoke set 10 (2 a scenario) |
| Voices | 20 + 2 smoke, designed from text, one reference clip each (11.9-19.0 s, all read right at the first try); 7-8 items per voice and scenario |
| Texts | Gemma 4 31B run `20261214T064822Z`: 2,705 written; dropped 29 near our training texts or the facts sets, 44 saying their own answer, 83 answered otherwise by Gemma, 769 twins |
| Attempts | 1,111 for the 750 items: 361 slots refilled (321 timing off the design by over 0.1 s, mostly pause and backchannel; 19 misread 3 times; 13 a clip without speech for the VAD; 8 no pause point) |
| Remakes | 6.2% of 1,609 utterances (limit 20%) |

| Pin | Value |
|---|---|
| Irodori-TTS-v5-Small | `4d96f8a7c51ae62c70b89ee34b735e521eb074c6`, code `671c62b078acc6477662488d12da8e5814029e45`; codec Semantic-DACVAE-Japanese-32dim `47376ee24834d7a05a48ebabfe3cde29b3c5e214` |
| Haru-4B | `8d6e83bcd3701a76fc27a764965665da1df7da78`, code `91b2450779f1afdf1a877d7e3ff08c519ab50995` (haru-speech 0.2.1) |
| J-Moshi-ext | `c4676f5aae2155bb20c300dd6c71b6115f97ec1f`; LLM-jp-Moshi-v1 `1b5ccfae9cb4f9e981af7538c55671175236af40`; moshi 0.2.2, sphn 0.1.12 |
| GPT-Live-1 | snapshot `gpt-live-1.1`, backend `gpt-6-luna`, voice `marin` |
| Silero-VAD | 6.3 |

| Smoke run (smoke set only) | Outputs |
|---|---|
| ours-mouth (pack `M7-C2/20261214T000634Z`) | 10 of 10, complete |
| ours-mouth-head (that pack, D3's newest head pack `M7-D3/20261214T062358Z`) | 10 of 10, complete |
| LLM-jp-Moshi-v1, J-Moshi-ext, Haru-4B | 10 of 10 each, complete |
| GPT-Live-1 | 10 of 10, complete; 10 sessions closed with their usage, 151 s billed (about $0.13) |

The audio is not watermarked (SilentCipher's model is not on the model volume; the audio stays private).
