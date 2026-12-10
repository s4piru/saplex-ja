# 0121 The 20 s of silence count from the last speech of either side

- **Choice:** in `saplex.serve.relay` a frame of the agent above `SPEECH_PEAK` moves the clock of `silence`, as a
  mic packet above `MIC_PEAK` does. Spec 07 and the two texts of the page say so.
- **Reason:** review of #244. With the user's speech alone, the owner's 20 s (0120) cut off a visitor who listened:
  a question until 5 s and an answer from 6 s to 21 s closed the session at 25 s. At 45 s that was hard to reach.
  The owner's "20 s without speech" names no side; decided under the owner's standing delegation.
- **Cost:** none in money: the cap of 60 s ends every session, and a lease reserves the whole 60 s. An engine that
  never stops speaking ends with `deadline`, not with `silence`.
- **Undo:** the two lines under `seen["agent"]` in `_paced`, `test_a_user_who_listens_to_the_agent_...`, the wording.
