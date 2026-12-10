# 0134 The agent's echo in a designed user's channel (M7-C8)

Decided by Track B of M7-C8 under the owner's order of 2026-12-10 (item 5, "only if cheap"), the same day.

- **Choice:** 0.20 of the 4a and 4b records of a designed user get the agent's voice in the user's channel,
  0.08-0.40 s behind, 20-35 dB below it, through a 0.1-0.4 s room, 200-7,000 Hz; never a recorded speaker's channel.
- **Reason:** a web call's echo comes after the round trip and the playout buffer, not the design plan's 20-80 ms; a
  real voice's channel takes no designed clip (the data rule), and the echo is the same for any user's voice.
- **Undo:** `echo.share = {}` (no draw: records as before, test), then compose again; for real voices too, drop the
  `not recorded` condition in `records.record`.
