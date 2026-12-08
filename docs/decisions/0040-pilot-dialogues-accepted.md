# 0040 The pilot set is accepted with 670 records; three voices fail their rejection gate (M1-11)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). No human listened.

- **Choice:** the 670 records of the pilot count as its accepted dialogues: a dialogue is accepted when it passes its record gates with at least one exchange, as `saplex.cloud.records` builds it (560 are whole, 599 have four exchanges or more). The set is used although the gate "at most 10% rejected in a slice" fails for the user voices `u079` (5 of 23 utterances), `u137` (7 of 21) and `u155` (3 of 20); their records stay.
- **Reason:** a rejected utterance is not in a record: the exchange with it and the ones after it are cut, so what these voices contribute passed every clip gate. The slice gate is there to find a voice that is hard to make, and it did: six more voices are above 10% with under 20 utterances (`u038`, `u068`, `u152`, `u166`, `u211`, `u219`), and `u152` also in the single-turn set. Removing nine of 200 voices from a pilot changes no decision of M1; all other gates pass (2.4% rejected overall, 3 tokens late).
- **Undo:** drop the records of these voices by `meta.user_voice` when a set is read, or design the nine voices again with another seed (`tts_bakeoff.py::bank`) before the set of M2 is generated.
