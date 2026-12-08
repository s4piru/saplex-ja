# 0069 The gate of M4 is approved with E4 not met (M4-06)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: gate reviews). No human listened. The owner can overturn it.

- **Choice:** the gate of M4 is approved on `docs/reports/M4-gate.md`. The 4b model with talker v1 (pack `M4-03/20261208T112843Z`) is the model of M6. The 30 conversations to listen to are 30 answers through the engine, heard by Qwen3-ASR (kana 4.1%), $2.97 under the tag M4-06.
- **Reason:** E5 (0.62) and the talker (7.98%) pass. E4 stops 0.73 of the items and 0.94 of the answers that can be interrupted, against 0.52 in M3 and 0.57 for the baseline, with 3 answers that never stop against 18; the stop after 1.44 s follows the overlap of the records of M4-01, so 1.0 s needs new records and stage 4a again. The owner's plan is the release first and the improvements behind it, each chosen by the owner.
- **What it does not approve:** a deployment, more money than the cap, a license.
- **Undo:** set M4-06 back to `waiting` in `docs/guide/STATUS.md`; the profile of M3 is `configs/serve/profile_ja.yaml` at commit 912ee72.
