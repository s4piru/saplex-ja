# 0023 The Japanese stream keeps its marks, its lead and its response delay where the released English stream differs

## Context

M0-11 compared six sessions of the released English model with what spec 02 and spec 03 assume
(`docs/reports/M0-11-format.md`). The grammar agrees. Three timing conventions differ:

- **Marks.** 92 of 93 punctuation marks head a group. The pause is declared after the word (a gap of 1 to 11
  frames, median 5), then comes the mark, and the next word follows on the next frame or the one after:
  `word, pause_4, ".", pause_0, word`. In 10 turns that end on a mark the SS therefore comes 5 to 9 frames after the
  last word's first piece, about where its sound ends. In spec 02 a mark never starts a group: it follows its word
  on the next frame, and the pause is declared after it.
- **Lead.** From the seventh word of a turn on, a group head lies 3 frames before its sound at the median (mean
  3.40, 220 of 300 within one frame of 3). The first piece of a turn lies 4 to 8 frames before it, median 6, by the
  level of the audio and by the aligner, and the distance falls to 3 over the first six words. Whether the
  authors' streams were built so or their talker starts slowly cannot be read from output.
- **Response delay.** In 24 turns after the user stopped, the SE comes 8 to 11 frames after the user's end, median
  10, and the first word starts 15 to 21 frames after it (median 18, 1.44 s). Spec 03 draws `se_offset` with a
  median of 2 (clear ending, 0 to 6) or 6 (trailing, 3 to 12). That is what the six replays of M0-10 did. In the
  authors' own recordings of the same conversations (the agent's words of the cards) the agent's first word
  starts 3 to 10 frames after the user's end (median 6) and ends a median 7.5 frames earlier than in the replays
  at the same 12 places. The cause is not known, so the 8 to 11 frames do not describe the released model in
  general.

## Options

- Marks: (a) keep them with the unit before; (b) make a mark a group of its own before the next unit, as the
  authors' stream has it.
- Lead: (a) 3 for every piece; (b) 6 for the first group of a turn; (c) 4 for every piece.
- `se_offset`: (a) keep the starting values; (b) draw 8 to 11 frames for every ending.

## Decision

(a) three times: nothing of the three is copied.

- Marks. The streams have to agree with the authors' engine in grammar only, and both orders are legal. With the
  mark next to its word the talker reads it while it still voices the word (it could know that a question ends),
  and the thinker declares the pause knowing the mark; the label after a word is then what the frozen LLM predicts
  there. Our aligner gives a mark no time of its own, so (b) would need an invented one. `candidates`, the planner
  and its statistics (design-plan Appendix D) are built on (a).
- Lead. The paper, the authors' `talker.yaml` and the released model inside a turn all say 3. (b) costs 240 ms of
  response time at every turn start. With bunsetsu groups the talker has read up to 3 tokens when the first sound
  is due; the released model had read 2 to 5 pieces (median 3) at that moment.
- `se_offset`. The target of E3 is a median audible latency of 1.0 s (spec 06). `(10 + 6) x 80 ms` is 1.28 s and
  misses it by construction; the starting values give 0.64 s and 0.96 s. The measured values come from 12 places
  in three recordings and do not tell a clear ending from a trailing one. M3 tunes the distribution (P3-5).

## Consequences

- Our SS follows the last mark and so comes about the length of the last group before the end of the sound; the
  authors' comes near that end.
- If talker v0 (M1-14) also starts a turn later than 3 frames after its first token, the composed waveform is not
  what the user hears and the delay formula of spec 02 changes: measure it there.
- If the thinker takes turns in pauses of the user with the starting `se_offset` (E1), 8 to 11 frames is a
  measured working point, at the price of E3.
- Nobody listened to the sessions. Whether the released model's sentence ends and questions sound right with the
  mark after the word, and whether the first words of a turn sound hurried, is in the listening backlog.

## How to undo

- Marks: let `saplex.text.segment.candidates` return a mark as a tier-1 candidate and give it the frame before the
  next unit as its wanted frame where the pipeline computes `real` (M1-06); build the streams again. Cheap before
  M1-08 builds shards, a rebuild of the data and both trainings after it.
- Lead: where the pipeline computes `real[i] = round(onset_i / 0.08) - LEAD`, subtract more for the first group;
  nothing in `saplex.stream` changes.
- `se_offset`: the row "Response delay" of spec 03 and the config of the timeline composer (M1-07).

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
