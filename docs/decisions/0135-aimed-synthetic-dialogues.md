# 0135 Aimed synthetic dialogues: a second writer, new kinds, asked pauses, 467 topics (M7-C8)

Decided by Track C of M7-C8 under the owner's order of 2026-12-10 (aimed dialogues) and the standing delegation.

- **Choice:** the thinker in text mode writes the user of 35% of new scripts, drawn per script (`textgen.SECOND`);
  kinds 40/10/35/15 (question, statement, trailing, short); 25% of the other utterances that do not speak over a
  reply are asked for one "…" behind a filler or a continuing form (`prompts.THINK`); topics from `topics.txt`.
- **Reason:** the thinker is the only confirmed text model besides Gemma; recorded speech is almost all statements
  and seldom trails (Common Voice turns 5.7%); no stored turn has a pause chosen by its writer.
- **Undo:** `SECOND = 0`, `THINK = 0`, KINDS back to 45/25/15/15. Another writer family needs the owner's word.
