# 0047 The gate of M2 is approved with two conditions not met (M2-08)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: gate reviews, each failing condition with a reasoned decision). No human listened. The owner can overturn it.

- **Choice:** the gate of M2 is approved on `docs/reports/M2-gate.md`. M3 starts from `M2-06/20261206T005738Z/model.pt`. More stage 2 data is wanted and is the single-turn data of M2-04; 1a, 1b and stage 2 run again when it exists.
- **Reason:** the two missed conditions (same content 54.3% of 90%, pauses within one step 72.1% of 85%) have their decisions (0044, 0045) and one cause, 3,364 single turns. The third condition holds: 30 of 30 spoken questions get a spoken answer, Qwen3-ASR hears the text with 5.5% kana errors, and 23 of the 24 questions that the engine hears whole are answered on their subject. Waiting changes nothing before M2-04 fits under the cap, and M3-01 and M3-02 build what every later model needs.
- **What it does not approve:** more money for M2-04 or a higher cap, a deployment, a license. These stay the owner's.
- **Undo:** set M2-08 back to `waiting` in `docs/guide/STATUS.md`; stop a GPU job of M3 with `modal app stop`. A model of M3 trained on this stage 2 is trained again after M2-04 either way.
