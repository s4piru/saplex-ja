# 0133 Barge-ins drawn in the composer, minimal pairs, pause places, reply gaps (M7-C8)

Decided by Track B of M7-C8 under the owner's order of 2026-12-10 and the lead's amendments, the same day.

- **Choice:** in 4a records whose text planned none, `compose` draws barge-ins at 0.35 of the answers with an
  utterance behind (never before `short`), only on answers whose continuation the judge passed as heard at 35%
  (`generate_text.py::fits`, `fits.json`), the user starting at 0.35-0.70 of the answer, 3 tokens left unsaid, cut
  0.3-0.8 s after the start (table default now); 0.15 open with a stop phrase of the voice's bank; `pair` of the
  dialogues are minimal pairs (yield/keep, same seed and room tone) on the first drawn answer that can be placed;
  pause places drawn, a writer's "…" behind a place always pauses there; reply gaps above 13 frames cut to 13
  (`agent_gap_f`, #279). Planned barge-ins (M4-01, M7-A4) stay as they are.
- **Reason:** the owner's 0.35 per answer, 35-70%, 0.3-0.8 s, pairs and no gap above 1.04 s; App. C.3 fixes u0 in
  the audio and step 5 asks for no continuation built on what was never heard (M4-01: 12.6% did not fit), so every
  stored 4a dialogue whose continuation fits can serve; old barge-ins become the minority.
- **Undo:** `barge_in.prob`, `pair`, `stop` 0, `thinking_pause.drawn` false, `overlap_s` [0.8, 1.3], `agent_gap_f` 0:
  byte for byte as main (tests); then compose again.
