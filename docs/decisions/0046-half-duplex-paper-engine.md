# 0046 The paper engine is half-duplex until the thinker is full-duplex, and the engine ends the question (M2-07)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation: a point the plan leaves open). The owner can overturn it.

- **Choice:** `paper_ja` runs the authors' session, codec and talker stepping unchanged and puts a thinker runner of ours in the place of theirs: it reads the user's frames, then the end of the user's turn, then its own tokens, one question and one answer a conversation. The question ends after 12 quiet frames (peak at most `SPEECH_PEAK`) behind a frame with speech.
- **Reason:** the thinker of stage 2 was trained on one stream, not on the fused frames of the authors' runner, which stage 3 brings. 12 frames are the longest wait before SE in the data (spec 03); with 6 a pause of 7 frames inside the first question ended it and the answer missed the question. Cost: the answer starts 0.5 to 0.8 s later than in the data, and the frame at the end of the question takes 215 ms (`docs/reports/M2-07-paper-engine.md`).
- **Undo:** when a thinker of stage 3 or later is served, drop `half_duplex` and `GAP` from `src/saplex/serve/engines/paper_ja.py` and let the authors' `ThinkerRunner` run under the mask; the profile, the talker and `pack` stay.
- **Status:** undone in M3-04, as "Undo" says: the thinker of stage 3a runs under the authors' runner.
