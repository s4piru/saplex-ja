# M1-02 Text generation with saved token IDs

Dry run of `scripts/generate_text.py` (user simulator Gemma 4 31B, frozen thinker under the Japanese persona,
both on one H200). No human read the Japanese: the dialogues are judged by the filters alone.

## Smoke run

Run `20261204T094048Z`, 8 dialogues: 5 finished, user 35 of 35 kept, agent 32 of 51 kept (19 `sentences`),
168 s, $0.30.

## Results

Run `20261204T095217Z` on NVIDIA H200, seed 0, code `7e3755fb6be1e969dc3399d0cfc07e4d86c11801`: torch 2.8.0, transformers 5.12.1, tokenizers 0.22.2, fugashi 1.5.2, unidic-lite 1.0.8, CUDA 12.8, Unicode 15.0.0. The job took 302 s, which is $0.54 at the price of its container. GPU memory: 139.8 GiB, of which the thinker holds 59.1 GiB and the simulator 58.3 GiB. Host memory at its peak: 120.1 GiB up to the load of the thinker, 120.1 GiB over the job.

| Phase | Seconds | Rows | Largest batch | Tokens written | Tokens a second | Rows without their end | GPU memory at the peak, GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small files hashed, vocabulary read | 0.5 |  |  |  |  |  |  |
| Thinker loaded | 46.1 |  |  |  |  |  |  |
| Simulator loaded | 30.1 |  |  |  |  |  |  |
| User utterances (Gemma) | 77.5 | 244 | 32 | 7429 | 96 | 0 | 133.7 |
| Readings (Gemma) | 31.0 | 156 | 31 | 1583 | 51 | 0 | 122.1 |
| Agent replies (thinker) | 116.3 | 345 | 32 | 10322 | 89 | 3 | 124.4 |

| Utterances | User | Agent |
| --- | --- | --- |
| Written | 244 | 345 |
| Kept (the acceptance rate) | 244 (100.0%) | 231 (67.0%) |
| Not kept: `cut` | 0 (0.0%) |  |
| Not kept: `empty` | 0 (0.0%) |  |
| Not kept: `characters` | 0 (0.0%) |  |
| Not kept: `special_token` |  | 0 (0.0%) |
| Not kept: `tokens` |  | 3 (0.9%) |
| Not kept: `token_ids` |  | 0 (0.0%) |
| Not kept: `list_or_bracket` |  | 0 (0.0%) |
| Not kept: `characters` |  | 0 (0.0%) |
| Not kept: `sentences` |  | 111 (32.2%) |
| Not kept: `duplicate` |  | 0 (0.0%) |
| Not kept: `opening` |  | 0 (0.0%) |
| Not kept: `reading` | 0 (0.0%) | 0 (0.0%) |

| Dialogues and readings |  |
| --- | --- |
| Dialogues started | 50 |
| Dialogues finished | 37 |
| Exchanges of the finished dialogues | 228 |
| Spans with a reading from the generator, in the finished dialogues | 198 |
| Of these, read like the dictionary | 133 |
| Calls of `generate`, each with its seed | 81 |

## What later tasks need

| Finding | Value | Used by |
|---|---|---|
| Acceptance rate, user / agent | 100.0% / 67.0% | M1-10, M1-11, M2-04: write about 1.5 replies for one kept |
| Dialogues finished | 37 of 50 (a script is given up when one reply is rejected 5 times) | M1-11: start about 1.35 dialogues for one kept |
| Main reject reason | `sentences`, 32.2% of the replies: the thinker writes three or more sentences, mostly in the first reply | M2-04: a tighter persona or a third try, if the yield matters |
| Readings of the generator that equal the dictionary's | 133 of 198 spans | M1-04, M1-09: neither source is trusted alone; the kana CER after synthesis decides |
| Cost | $0.54 for 50 dialogues (228 kept exchanges): about $2.4 per 1,000 exchanges | M1-11, M2-04 budgets |
| Memory | GPU 133.7 of 139.8 GiB at batches of 32; host 120.1 of 128 GiB | M2-04: no larger batch, no smaller host |
| Files of the run | volume `saplex-runs`, `M1-02/20261204T095217Z/` (scripts, readings, record) | M1-04 input for its first clips |
