# 0030 Agent voice `a000` and the backchannel bank as recognized (M1-04)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). No human listened.

- **Agent voice:** `a000` (the description `voices.AGENT`, seed 0), although it speaks at 6.97 morae a second, 0.03 below the band of decision 0029. Of five seeds it is the only one near the band without a tail above 0.5 s (`docs/reports/M1-04-voices.md`).
- **Spot check:** the 100 utterances of the task were checked by the recognizer (kana CER, rate, tails) instead of by ear: 47 of 50 replies and 38 of 39 user utterances pass.
- **Bank:** only clips heard as written are kept. That leaves 17 of 20 agent items and 14 of 15 user items, from 39 user voices instead of 50 (11 of the first 50 were not registered). Enough variety for M1 data; the empty items are short vowels the recognizer cannot confirm.
- **Dropped step:** no second `tts.synthesize` wrapper: `saplex.cloud.tts_bakeoff.synthesize` is the batching, tested with a fake backend.
- **Undo:** `SAPLEX_TASK=M1-04 modal run --detach scripts/tts_bakeoff.py::bank` with other `--seeds` or more `--speakers` (about $1.5), then commit the two files of `configs/`. A listener can overrule through issue #51.
