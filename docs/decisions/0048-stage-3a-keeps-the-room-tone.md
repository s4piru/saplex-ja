# 0048 Stage 3a reads the user's channel as the records have it, with their room tone (M3-02)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a point the plan leaves open). The owner can overturn it.

- **Choice:** stage 3a trains on the user's codes of the single-turn records unchanged. The plan asks for digital silence outside the question and room tone from 3b on.
- **Reason:** every record of M1 has room tone of -75 to -45 dBFS under the whole user's channel (`saplex.datagen.timeline.compose`), so the ear of 1b and stage 2 already heard it under the question. Mimi codes cannot be cut and joined (the codec has a state), so digital silence would need the audio of 3,364 records composed and encoded again, for a model that 3b puts back under room tone. Measured afterwards with the codes of the agent's silent channel in their place (`--quiet`, `docs/reports/M3-02-3a.md`): that model transfers three times as fast and never takes the floor under room tone (SE 0 of 138).
- **Undo:** compose the single turns without room tone, encode them and train 3a on those shards (`scripts/train_thinker.py::train --stage 3a --data <folders>`).
