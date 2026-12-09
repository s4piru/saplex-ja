# 0074 The Open JTalk questions of M6-06 are a set of `dev` (M7-A2)

Decided by the coding agent under the owner's delegation (plan v2, section 0); the owner can overturn it.

- **Choice:** the 40 Open JTalk questions of `M6-06/inputs/ojt` are stored as the set `e11-ojt-m6` (8 conversations, no texts) with the split `dev`, though section 8 of the plan puts Open JTalk into the sealed split.
- **Reason:** the nudge was chosen on these questions (decision 0072), so they are exposed, and spec 06 moves exposed items to development. The pilot of A2 and the paired baselines need a set of an unheard voice that runs without a gate.
- **Consequence:** the sealed Open JTalk set of A1 must have other texts. It shares the Open JTalk voice with this set unless A1 takes another Open JTalk voice for it: the lead decides that in A1.
- **Undo:** delete `M7-A1/sets/e11-ojt-m6` on the runs volume, or set its `split` to `sealed`; then it runs at gates 3 and 4 alone.
