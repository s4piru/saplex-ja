# 0088 Questions of stage 1b are composed from clauses, answered by the `teach` teacher

- **Choice.** `saplex.datagen.details` composes each question from hand-written clauses (number, time, date, name,
  and some with two or three details), 12 openers and 28 asks that invite the answer to repeat the details; the
  details are drawn from pools. The answer is the frozen thinker's greedy answer of at most 48 tokens, as `teach`
  writes it (not A3's `reply` path: sampled, rewritten, Gemma loaded).
- **Reason.** Every detail and its spellings are known exactly, uniqueness and the overlap check hold by
  construction, 40,000 texts take 15 s, no model is needed, and no frame holds more than 0.1% of the texts.
- **Cost.** Less natural than free text; a question that overlaps a name, number set or template of the evaluation is
  drawn again (4 in 10 draws at present: the evaluation uses most plain hours and counts).
- **Undo.** Replace `details.questions` by any generator that returns the same fields.
