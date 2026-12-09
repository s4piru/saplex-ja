# 0080 A session may run on other trained parts of the thinker, or none (M7-A5)

- **Choice:** `PaperJaEngine.start(seed, deltas)` copies a set of trained parts over those in place (`swap_deltas`): None is the profile's, `"bare"` is the profile's with every `lora.*` entry zeroed (the base model's attention), a path is a trainer checkpoint with a LoRA of the same modules and no higher rank. Sets are read once and kept on the device.
- **Reason:** the plan compares a LoRA with none, and later stages swap checkpoints, without opening an engine again (3 minutes each). A swap and a swap back reproduce the tokens.
- **Undo:** do not pass `deltas`; the engine then keeps the profile's parts.
- Decided by the agent under the owner's standing delegation (2026-12-04).
