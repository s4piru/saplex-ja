# M1-06 Placement units on real timings

`python scripts/compare_units.py <text run> <onsets run>` on run `M1-05/20261204T130412Z`: the 189 replies in the
voice `a000` that pass the gate of the agent, timed by the aligner's words of their text, 5,123 tokens.
`saplex.datagen.streams.build_stream` with the planner's starting weights and three sets of places where a group
may start. Decision: `docs/decisions/0032-units-of-placement.md`.

## Results

| Units | Morae a second | Replies (rejected) | Tokens a group | Tokens late by 1 / 2 frames | Advance (median / p90 / p99 / max, frames) | Starts of a unit without a group |
|---|---|---|---|---|---|---|
| bunsetsu | below 6.5 | 30 (0) | 2.64 | 0.00% / 0.00% | 1 / 6 / 9 / 15 | 1 (0.5%) |
| bunsetsu | 6.5 to 7.5 | 144 (0) | 2.44 | 0.00% / 0.00% | 0 / 6 / 9 / 14 | 7 (0.5%) |
| bunsetsu | above 7.5 | 15 (0) | 2.47 | 0.00% / 0.00% | 0 / 5 / 9 / 14 | 0 (0.0%) |
| bunsetsu | all | 189 (0) | 2.47 | 0.00% / 0.00% | 0 / 6 / 9 / 15 | 8 (0.5%) |
| morpheme | below 6.5 | 30 (0) | 1.61 | 0.00% / 0.00% | 0 / 4 / 7 / 12 | 26 (5.5%) |
| morpheme | 6.5 to 7.5 | 144 (0) | 1.57 | 0.00% / 0.00% | 0 / 3 / 8 / 11 | 185 (7.1%) |
| morpheme | above 7.5 | 15 (0) | 1.63 | 0.00% / 0.00% | 0 / 3 / 8 / 12 | 17 (7.9%) |
| morpheme | all | 189 (0) | 1.58 | 0.00% / 0.00% | 0 / 3 / 8 / 12 | 228 (6.9%) |
| punctuation | below 6.5 | 30 (19 token too early) | 7.18 | 0.00% / 0.00% | 7 / 17 / 24 / 25 | 0 (0.0%) |
| punctuation | 6.5 to 7.5 | 144 (111 token too early) | 7.22 | 0.44% / 0.00% | 7 / 17 / 24 / 25 | 0 (0.0%) |
| punctuation | above 7.5 | 15 (10 token too early) | 5.93 | 0.00% / 0.00% | 4 / 15 / 25 / 25 | 0 (0.0%) |
| punctuation | all | 189 (140 token too early) | 7.09 | 0.29% / 0.00% | 7 / 17 / 24 / 25 | 0 (0.0%) |

`bunsetsu` is the plan: a group starts at a bunsetsu, or at a cost at another morpheme. `morpheme` lets a group
start at every spoken morpheme alike, `punctuation` only behind a punctuation mark.

## Answers

- **The bunsetsu is the right unit.** No reply is rejected, no token is late (the gate: at most 1% later than
  1 frame), and all but 8 of 1,619 bunsetsu starts head a group. Half of the tokens are fed on their frame,
  one in a hundred 9 frames or more before it.
- Morphemes make shorter groups and less advance, but a morpheme of one token leaves no frame for the pause
  between two groups: 6.9% of the starts get no group, and the stream has a pause token for every 1.6 tokens.
- Spans between punctuation marks do not fit: 140 of 189 replies have a token more than 25 frames early.
- The speaking rate (5.9 to 8.2 morae a second in these clips) changes none of this.
- The weights of the planner stay at their starting values.

## The token behind a token with the same onset (issue #32)

388 of the 1,808 group heads (21.5%) are followed by a token with the same onset: the rest of a split character
or of a word whose reading cannot be divided. If both want one frame, the planner's starting weights reject 2
replies, feed 126 tokens 1 frame and 18 tokens 2 frames late, and leave 276 of the 1,599 bunsetsu starts of the other 187
(17.3%) without a group. `build_stream` lets such a token want the frame after the token before it; the table above is
measured that way.
