# 0146 Basis: a placed turn whose clip is silent is lost as `alignment` (M7-A9, review of #316)
- **Choice:** `place` gives `alignment` (not `silent`) to a turn with text whose clip's loudest 10 ms is below
  -50 dBFS (`QUIET`), and to one whose clip has sound but none under its tokens (SE to SS, LEAD frames later,
  `under`; 30 turns, placed 0.843, records unchanged); a zero-length timing with sound stays placed (no rule).
- **Why:** 246 placed turns of the five runs have such a clip (197 below -60; short turns peak near -13 dBFS), 142
  of them laid in kept records: tokens with a silent agent channel. The person probably spoke and the track lost
  it; as `silent` the turn would be dropped alone and leave a long user turn unanswered, the worse error ("when in
  doubt, speak"). Cost by the review: placed share 0.845, about 12 records and 418 s fewer than the fix alone.
- **Undo:** remove the `QUIET` rules from `saplex.cloud.basis.place` and place the runs again. Lead, owner's delegation.
