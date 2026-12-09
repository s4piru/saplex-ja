# 0077 The user side as the pilot built it (M7-A3)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) a dialogue of a recorded speaker is 3 to 6 single exchanges after one another: each reply answers its own sentence, not the dialogue so far. (2) ReazonSpeech clips are single turns only, from archive 0. (3) A reply whose clip fails its gates is not made again; its exchange is left out. (4) Speech bounds come from the forced aligner, and a clip must be heard as its sentence (kana CER <= 0.20). (5) Speed change is for recorded clips only.
- **Reason:** (1) the task asks for no new synthesis; the stream grammar and the timing are those of a dialogue. (2) the corpus names no speaker, and track RS has not named the held-out archives yet (`saplex.cloud.user_side.HELD_ARCHIVES` is empty; archive 0 is one that stage 1a has read). (3) the retry loop of `tts_bakeoff.py::records` is not shared code; the pilot measures the yield of one try. (4) the gate keeps mislabeled clips out and gives the end of the speech to a frame. (5) a finished record cannot change its timing.
- **Undo:** (1) write dialogues with `generate_text.py` around given sentences. (2) fill `HELD_ARCHIVES` from `saplex.cloud.reazon` and raise `ARCHIVE`. (3) reuse the loop of `records` in `user_side.py::real`. (5) recompose synthetic records from their clips.
