# 0037 The coverage sentences target the thinker's tokens, not a frequency list (M1-10)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). No human listened.

- **Choice:** the target list of the coverage sentences is taken from the thinker's vocabulary: the 2,310 tokens that are one kanji of the first level of JIS X 0208, and the 3,254 tokens of several characters with a kanji that the dictionary (unidic-lite) knows as one word. Gemma 4 31B writes a sentence for two targets. Coverage is the share of these tokens, and of all 14,460 Japanese tokens, in the sentences of the records. A coverage record has no user speech: a silent turn of 0.5 s stands before each of its 8 sentences.
- **Reason:** the plan asks for the 30,000 most frequent words and the main readings of the jōyō kanji; no word frequency list and no jōyō table is among the confirmed data, and their terms are the owner's to confirm. The talker reads tokens, so the token inventory is the thing to cover, and it comes with the confirmed thinker. The talker does not hear the user, so a user clip for every sentence would cost as much as the sentences and change nothing in its training.
- **Undo:** confirm a frequency list (issue #81) and run `make_coverage.py::text` with it as the targets; the sentences made here stay valid.
