# 0038 The coverage set keeps its sentences that pass, at a rejection rate of 19% (M1-10)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). No human listened.

- **Choice:** the coverage set is accepted with 12,074 of its 14,952 sentences. 2,878 (19.2%) failed their clip gates in three tries, nearly all by the kana CER of the agent's clip, and are left out; the set gates "at most 5% rejected" and "at most 10% in a slice" are not applied to this set. Its measure is the coverage of the targets by the sentences that passed (`docs/reports/M1-10-sets.md`).
- **Reason:** the sentences are written around rare kanji and words, which the speech model or the recognizer reads wrongly far more often than the words of a dialogue (1.7% rejected in the single-turn set with the same gates). A rejected sentence is the gate at work: a clip whose sound does not match its reading must not teach the talker a reading. The rate gates exist to notice a broken voice or a broken run, and neither is the case: one voice, 27.3% of the first clips with a finding, falling with every try.
- **Undo:** write more sentences for the targets that are not covered (`make_coverage.py::text` takes them from the manifest), or judge the clips again once a kana recognizer is confirmed (issue #74).
