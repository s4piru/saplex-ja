# 0085 Records with a real person's agent channel never train the talker (M7-A9)

- **Choice:** `configs/rights.jsonl` rows get the field `talker`; `basis-conversations-1500-ja` has `false`, the other rows `true`. `scripts/train_talker.py::prepare` reads `saplex.datagen.rights.no_talker()` and raises before any work if a record of a run has such a `rights_id`.
- **Reason:** the agent's channel of these records is a real person's voice; the talker learns voices from that channel. The ear and the thinker may still train on them.
- **Undo:** set `talker` to `true` (only if the owner decides so) or drop the check in `talker_records`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
