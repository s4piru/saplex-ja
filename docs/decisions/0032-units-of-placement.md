# 0032 The bunsetsu stays the unit; a token with the onset of the token before it wants the next frame (M1-06)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation).

- **Choice 1:** groups start at bunsetsu starts, with other morphemes as the costlier second tier, and the planner keeps its starting weights. On 189 real replies: no rejection, no late token, a group at 99.5% of the bunsetsu starts (`docs/reports/M1-06-units.md`). Morphemes alone lose 6.9% of their starts and need half again as many pauses; punctuation spans reject 140 replies.
- **Choice 2 (issue #32):** in `build_stream`, a token with the same onset as the token before it wants the frame after that token. Of the three options of the issue this is "do not count the second token as late", for every such pair and not only for a split character.
- **Reason:** the two tokens are one sound, and the talker has both 2 frames before it instead of 3. Counting the second one as late costs 17.3% of the bunsetsu starts their group and 2 rejections on the same replies.
- **Limit:** inside a word of several tokens whose reading cannot be divided (東京), the later tokens sound later than the first; their real advance is larger than the report counts.
- **Undo:** remove the rule in `saplex.datagen.streams.build_stream` (one line) and run `scripts/compare_units.py` again; the planner then decides with `w_late` and `w_drop`.
