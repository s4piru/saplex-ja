# 0031 A second hearing by the same aligner instead of MFA (M1-05)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation).

- **Choice:** the Montreal Forced Aligner (plan D8, spec 03) is not used and `src/saplex/align/mfa.py` is not written. Inside a word the time runs evenly over its morae. The check of the timing is a second hearing by Qwen3-ForcedAligner, given the reading in hiragana with a comma between two bunsetsu.
- **Reason:** MFA and `japanese_mfa` are not among the confirmed models, and their terms are the owner's (issue #65). A wrapper that cannot be run cannot be tested against real output. The two hearings agree on 96.7% of 1,808 group heads within one frame (`docs/reports/M1-05-alignment.md`); the gate is 90%.
- **Limit:** one model hears both times, so an error that does not depend on the spelling is not seen. The first independent check is the talker's kana CER in M1-14.
- **Undo:** when the owner confirms the terms, a follow-up task adds `mfa.py`, gives its phone times to `token_onsets` for the inside of words and repeats the measurement with `scripts/tts_bakeoff.py::onsets`.
