# 0170 fdb-ja: the real scorer and its calibration, before the protocol is frozen (M7-E3)

**Choice:** the scorer is `fdb_ja.py::score_job`: Silero-VAD (0.5 s), then Qwen3-ASR and Qwen3-ForcedAligner on the
VAD's speech alone, in chunks of at most 10 s (a longer segment cut at its quietest 20 ms in the second half of each
10 s). The calibration check needs one row for each id of the full set, and babble's clip may hold no answer in its
text or in Qwen3-ASR's transcript, each looped. Run on the smoke set only: silent and babble score exactly as pinned,
14 rows each. **Reason:** on digital silence Qwen3-ASR returns "はい。" (1-10 s) and "このようにして、" (30 s), so
silence is never transcribed; a check on part of the set could pass; the review of #359 asked for the real models
before the freeze. In E4, silent and babble run and are scored on the full set first. **Undo:** revert `score.chunks`,
`score.words`, `score.calibration`'s ids and `score_job`.
