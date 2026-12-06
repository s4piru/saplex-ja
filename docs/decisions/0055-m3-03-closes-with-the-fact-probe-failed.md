# 0055 M3-03 closes with the fact probe failed: the ear does not hear new sentences

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). The owner can overturn it.

- **Choice:** M3-03 closes on the 3b model `M3-03/20261206T194559Z`, which has 4 of the 28 facts of the probe right; the thinker's own ear has 27, and 23 would pass. Stage 4a (M4-03) does not train before a model passes the probe, as the plan says: M4-03 starts with the ear (1a for several passes on the user's turns of M2-04 and Common Voice together, a shorter 1b, `answer` on the probe after each), then the chain. The chain was not run again on the ear tried here.
- **Reason:** the ear fails, not the voices and not the two channels. Turn by turn, through the ear after 1b, the probe has 6 facts right in the voices of `dev` and 3 of 29 in voices of `train`. One pass more of 1a on the 22,469 user turns of M2-04 (`turns`, run `M2-05/20261206T181115Z`) gives 9 and 12; 1b behind it (`M2-05/20261206T185847Z`) gives 4 again, the same 79 of 138 answers with the same content, and the same loss in stage 2 (stopped after 500 updates). 1b learns its 8,952 questions by heart and loses what 1a heard.
- **Money:** the trial of 1a and 1b is billed to M2-05 ($42.69 of 50), the stopped stage 2 to M2-06, the rest to M3-03. This replaces "1a is not run again" of decision 0054.
- **Undo:** `train --stage 2 --start M2-05/20261206T185847Z` goes on with the chain on the ear of the trial.
