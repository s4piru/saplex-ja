# 0052 The scores of LLM-jp-Moshi-v1 are reported under the pinned moshi 0.2.13 (M3-04)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). It closes the step that decision 0013 left to M3-04. The owner can overturn it.

- **Choice:** the baseline is scored under `moshi==0.2.13` with torch 2.8.0, the pin. The half of risk R10 that asked for this comparison is closed.
- **Reason:** on the same 30 items of `dev` the packages of the model card (`moshi==0.2.2`, `sphn==0.1.12`, torch 2.6.0) give 29 turns taken against 28, 6 early ones against 7, 1 answer of E7 against 0 and as much text (`docs/reports/M3-04-evaluator.md`). The median delay is 0.72 s against 0.96 s, three frames, with 30 sampled conversations each: no sign that the pin costs the model its speech or its timing, and the engine adapter runs unchanged under both.
- **Undo:** `SAPLEX_MOSHI=0.2.2 modal run scripts/measure_baseline.py::evaluate` scores it under the other packages; with more items the delay can be told apart from sampling.
