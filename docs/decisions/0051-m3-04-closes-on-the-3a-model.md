# 0051 M3-04 is closed with the numbers of the 3a model; those of the 3b model come with M3-03 (M3-04)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). The owner can overturn it.

- **Choice:** M3-04 is done with the harness and the development-set numbers of the stage 3a model and of LLM-jp-Moshi-v1 (`docs/reports/M3-04-evaluator.md`). Its "Done when" asks for the 3b model: M3-03 adds those numbers to its own report, with `scripts/run_paper.py::pack` and `::evaluate` and `scripts/generate_text.py::judge`.
- **Reason:** M3-04 depends on M2-07 alone and M4-04 on M3-04, but the 3b model needs M3-03, which waits for the data of M2-04. The harness is what later tasks build on; a run of it costs about $9 and no code.
- **Undo:** set M3-04 back to `waiting` in `docs/guide/STATUS.md` until M3-03 is merged.
