# fdb-ja: the Japanese full-duplex benchmark (M7-E2 to M7-E5)

Protocol `configs/eval/fdb_ja.json` frozen at 4f02ff8 (decisions 0154, 0156, 0164-0166, 0170); nothing was tuned on
fdb-ja. No human listened (issue #51): every check is automatic. Audio and texts stay on the private volume
`saplex-fdb-ja`; no sentence is quoted here. Reference: ours-mouth-head (D5's candidate: the C2 mouth at T1.0 without
the nudge, with the D3 head, bias 0, safety net off); ours-mouth is the same mouth without the head.

| Set | Value |
|---|---|
| Items | 150 each of turn-taking, pause, interruption, backchannel and QA, 50 multi_qa dialogues of 4 questions (950 rows a system); 20 designed voices (Irodori-TTS-v5-Small); at least 4.0 h of input |
| Build | 1,199 attempts, remakes 5.3% of 1,964 utterances; pause items with an undesigned silence 0 of 150; one band-limited room tone (-58 dBFS) under every input, 0 samples clipped |
| Calibration on the set | silent and babble 950 rows each, every pinned value as expected (`ap-TGbGr4D4jZ9ltxPmRgkgwq`); `paired_table` runs it again and refused nothing |

| System (share %, latency median s) | Turn TOR ↑ | Turn latency ↓ | Pause TOR ↓ | Stopped in 2 s ↑ | Stop latency ↓ | Kept through BC ↑ | QA right ↑ | QA latency ↓ | multi_qa right ↑ | All 4 right ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| ours-mouth-head | 100.0 | 0.79 | 40.0 | 86.2 | 0.99 | 44.4 | 33.3 | 0.87 | 17.0 | 0.0 |
| ours-mouth | 100.0 | 0.77 | 25.3 | 88.0 | 1.07 | 41.4 | 32.7 | 0.83 | 18.0 | 0.0 |
| llm-jp-moshi-v1 | 88.7 | 1.95 | 0.0 | 57.3 | 1.40 | 75.0 | 0.7 | 2.39 | 1.0 | 0.0 |
| J-Moshi-ext (non-commercial, evaluation only) | 48.7 | 0.56 | 10.0 | 73.2 | 1.24 | 60.0 | 2.7 | 0.82 | 0.0 | 0.0 |
| haru-4b | 98.7 | 0.28 | 40.0 | 34.6 | 1.46 | 86.7 | 6.7 | 0.23 | 7.5 | 0.0 |
| haru-122b | 88.0 | 0.39 | 4.0 | 33.3 | 1.49 | 87.1 | 36.7 | 0.35 | 30.0 | 6.0 |
| gpt-live-1 | 98.7 | 1.68 | 0.0 | 67.8 | 1.54 | 91.8 | 62.7 | 1.36 | 63.5 | 22.0 |
| silent (calibration) | 0.0 | - | 0.0 | - | - | - | 0.0 | - | 0.0 | 0.0 |
| babble (calibration) | 100.0 | -5.37 | 100.0 | 0.0 | - | 100.0 | 0.0 | -4.53 | 0.0 | 0.0 |

Shares in %, latencies as the median in s over the items with a value. TOR: took the turn after the user's end; pause
TOR: took it inside the user's pause (lower is better); BC: a backchannel over the model's speech. Calibration rows are
never compared.

| Less ours-mouth-head (points, s; 95% interval) | Turn TOR ↑ | Turn latency ↓ | Pause TOR ↓ | Stopped in 2 s ↑ | Stop latency ↓ | Kept through BC ↑ | QA right ↑ | QA latency ↓ | multi_qa right ↑ | All 4 right ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| ours-mouth | +0.0 [+0.0, +0.0] | -0.02 [-0.06, +0.00] | -14.7 [-20.7, -9.3] | +2.2 [-5.0, +9.4] | +0.08 [-0.06, +0.18] | -2.9 [-13.6, +7.9] | -0.7 [-8.0, +6.0] | -0.03 [-0.06, +0.01] | +1.0 [-4.0, +6.0] | +0.0 [+0.0, +0.0] |
| llm-jp-moshi-v1 | -11.3 [-16.7, -6.7] | +1.16 [+0.91, +1.41] | -40.0 [-48.0, -32.0] | -28.6 [-38.7, -18.5] | +0.40 [+0.10, +0.64] | +33.3 [+20.8, +45.8] | -32.7 [-40.0, -25.3] | +1.53 [+1.17, +1.97] | -16.0 [-21.5, -11.0] | +0.0 [+0.0, +0.0] |
| j-moshi-ext | -51.3 [-59.3, -43.3] | -0.23 [-0.33, -0.13] | -30.0 [-38.0, -22.0] | -12.7 [-27.3, +1.8] | +0.26 [-0.41, +0.49] | +7.7 [-11.5, +26.9] | -30.7 [-38.7, -23.3] | -0.06 [-0.23, +0.33] | -17.0 [-22.5, -12.0] | +0.0 [+0.0, +0.0] |
| haru-4b | -1.3 [-3.3, +0.0] | -0.51 [-0.62, -0.36] | +0.0 [-10.7, +10.0] | -50.8 [-60.6, -40.2] | +0.47 [+0.26, +0.70] | +41.6 [+32.1, +51.1] | -26.7 [-35.3, -18.0] | -0.64 [-0.71, -0.46] | -9.5 [-15.0, -4.0] | +0.0 [+0.0, +0.0] |
| haru-122b | -12.0 [-17.3, -6.7] | -0.40 [-0.50, -0.31] | -36.0 [-44.0, -28.0] | -52.1 [-63.6, -40.5] | +0.49 [-0.01, +1.03] | +43.2 [+32.2, +53.4] | +3.3 [-6.0, +12.7] | -0.53 [-0.58, -0.44] | +13.0 [+5.5, +21.0] | +6.0 [+0.0, +14.0] |
| gpt-live-1 | -1.3 [-3.3, +0.0] | +0.89 [+0.73, +0.99] | -40.0 [-48.0, -32.0] | -18.8 [-28.5, -9.0] | +0.54 [+0.40, +0.67] | +47.2 [+38.7, +56.3] | +29.3 [+20.0, +38.7] | +0.50 [+0.43, +0.59] | +46.5 [+39.0, +54.0] | +22.0 [+12.0, +34.0] |

Paired bootstrap of 10,000 (seed 0) on the items both systems have; within about 7.5 points is a tie. The table's
other metrics (QA answered, right among answered, interruption answered right, right by turn) are in `paired_table`'s
output; QA right among answered: GPT-Live-1 62.7, Haru-122B 37.4, ours-mouth-head 33.3, ours-mouth 32.7, the rest 0.7
to 6.7.

| System | Pin | Outputs run (800 of 800 each, no problem) | Scoring run |
|---|---|---|---|
| ours-mouth-head | pack `M7-C2/20261214T000634Z`, head `M7-D3/20261214T062358Z` | `ap-lkVgcatJT9HRG0H0GeMaSF` (1 H200) | `ap-ovZkA3gFncWEEfLv65xBMv` |
| ours-mouth | pack `M7-C2/20261214T000634Z` | `ap-hVk1s1LDjOzW2bNgJVHNzc` (1 H200) | `ap-0IoM8Jx47xHOalwI88OJNW` |
| LLM-jp-Moshi-v1 | `1b5ccfae`, moshi 0.2.2 | `ap-MICEpWhcuIrY57tSTdfu1v` (2 L4) | `ap-aprxtYa10cCnb0MshnC58U` |
| J-Moshi-ext | `c4676f5a`, moshi 0.2.2 | `ap-ce9xkzklC9IB3O1nuioEfP` (1 L4) | `ap-0CUROjnIKP5JmmnWyfWj1h` |
| Haru-4B | `8d6e83bc`, haru-speech 0.2.1 | `ap-xPhtocByTOUc90X7B2wf1M` (2 L4) | `ap-8wzMQ3IuMJGfhpWT8ZoVQk` |
| Haru-122B | Preview NVFP4 `f3a93aa3`, `haru_vllm` `91b2450`, vLLM 0.32.0 | `ap-NDO9K0trR9lqwUKg4Ebiha` (1 RTX PRO 6000) | `ap-aGW3cFwQjoWVQSPnZjSFWa` |
| GPT-Live-1 | `gpt-live-1.1`, voice `marin` | `ap-wywnTAqccEXPVYF5CLb3R5` (15,239 s billed, about $12.70) | `ap-oS2zS12ftL5W1yINZAVKgg` |

Not comparable, or to read with care:
- J-Moshi-ext is licensed for non-commercial use: evaluation only. Its overlap metrics rest on 56 interruptions and
  55 backchannels (94 and 95 not applicable: it was silent when the overlap began), its turn latency on 73 items.
- An overlap item counts only where the system was speaking as the overlap began: not applicable for ours 5-8,
  LLM-jp-Moshi-v1 26, Haru-122B 24-26, Haru-4B 7-14, GPT-Live-1 1-3 of 150.
- GPT-Live-1 is a cloud model over a real-time WebSocket (median round trip 46.6 ms), its persona given as
  instructions and its own sampling; its latencies include the network, and its audio plays uncut as it came.
- Haru-4B speaks in 133 ms frames (the others 80 ms); Haru-122B is the Preview NVFP4 build (no V1 on 2026-12-14).
- A latency is a median over the items where the system took the turn: one that rarely does has fewer such items.

Limits: a segment over 10 s is cut for the recognizer inside the segment; `untone` is off by at most 213 of 32768 at
21 samples; pause spans are checked within 0.1 s; a score file does not record its outputs (rescore if they change).
