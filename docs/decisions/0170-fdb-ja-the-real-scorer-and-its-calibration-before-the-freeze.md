# 0170 fdb-ja: the real scorer and its calibration, before the protocol is frozen (M7-E3)

**Choice:** the scorer is `fdb_ja.py::score_job`: Silero-VAD (0.5 s), then Qwen3-ASR and Qwen3-ForcedAligner on each
VAD segment alone, never joined across silence, a segment over 10 s cut at its quietest 20 ms in the second half of
each 10 s. The table needs one row for each id of the set's items from the calibration systems, the reference and
every system compared; babble's clip may hold no answer in its text or in Qwen3-ASR's transcript, each looped. Run on
the smoke set only: silent and babble score exactly as pinned. **Reason:** on digital silence Qwen3-ASR returns
"はい。" (1-10 s) and "このようにして、" (30 s), so it never hears silence; checks on part of the set could pass
(reviews of #359). In E4, silent and babble run and are scored on the full set first. **Undo:** revert
`score.chunks`, `score.whole`, `score.table`'s items and `score_job`.
