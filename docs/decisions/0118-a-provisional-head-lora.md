# 0118 A provisional head LoRA is refused by an open deployment (M7-D3)

- **Choice:** a head run writes `"provisional": true` unless started with `--final`; `paper_worker` does not start with `SAPLEX_OPEN=1` and a head pack whose `result.json` (beside it) does not say `"provisional": false`. The head pack is a file, `<run>/pack.pt` = the start pack's served thinker file with the run's `lora.*` (`paper_ja.head_pack`), which `SAPLEX_HEAD` names (0112).
- **Reason:** the pilot's LoRA is trained on a provisional mouth and is never released. The code has no notion of a release candidate; the nearest is a deployment that admits the public. A run that does not say is treated as provisional. A file made from the served pack carries the folded ear, so one rule serves both ears.
- **Undo:** drop the call of `paper_ja.released` in `paper_worker.main`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
