# 0078 The shorter barge-in overlap is an argument of the build, and its floor is five frames (M7-A4)

- **Choice:** `barge_in.overlap_s` of `configs/data/timeline.toml` stays 0.8 to 1.3 s; `records --overlap 0.3,0.8` composes the 675 records of M4-01 again from their clips (`SAPLEX_SOURCE=M4-01`, `--resume` with the runs of all tries; nothing is synthesized) into `M7-A4/<run>/`. The 0.3 to 0.8 s of plan v2 are drawn as asked, although the composer keeps no overlap under five frames: 21.5% of the barge-ins have one of 0.32 to 0.40 s.
- **Reason:** the records of M4-01 stay reproducible and stage C can train on either set; composing again cost $1.14 (M4-01: about $20) and changes nothing but the overlap. The floor is the cut of the paper (SS no earlier than 2 frames behind the user's start, the clip LEAD frames longer): a lower one changes the stream rules, and no barge-in was lost to it.
- **Undo:** train stage 4a on the shards of `M4-01/` again, or compose once more with another `--overlap`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
