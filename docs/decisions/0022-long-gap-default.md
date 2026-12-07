# 0022 A silence above 13 frames inside a turn stays an `SS ... SE` event by default

## Context

- One pause token covers at most 13 frames without a word piece. For a longer gap inside an agent turn the builder
  has two encodings (`long_gap` of `build_agent_turn`, spec 02): `"ss_se"` ends the turn with SS and takes it again
  with SE and a forced EPAD when a silence of 0.6 s or more precedes the next group; `"chain"` declares several
  pauses in a row. Which one the authors used is not published; spec 02 marked it [Inferred] for M0-11.
- M0-11 read six sessions of the released model (`docs/reports/M0-11-format.md`). They hold no such gap: of 507
  gaps inside a turn the longest has 11 frames, the largest declared pause is one `pause_10` among 512, and the two
  places where the model declared two pauses in a row cover 8 and 2 frames.
- What the sessions do hold: 3 silences of 14, 17 and 24 frames in which nobody spoke and the agent went on by
  itself. All 3 are `SS ... SE`. Each follows a question or a full stop, and the agent then starts a new sentence,
  so they are new turns after an unanswered question and no silence inside an utterance.
- The authors' code speaks of "pause chunks (short) + SS/SE events (long)" and of the state "inside an SS..SE long
  silence" (`state_machine.py`), without saying where short ends.
- In our own timings every gap above 13 frames came after punctuation (0.2 to 0.9% of the gaps, design-plan
  Appendix D).

## Options

1. `"ss_se"`, the default so far.
2. `"chain"`: stay in SPEECH and chain pauses of at most 13 frames.

## Decision

The default stays `"ss_se"`. The convention of the released model is undetermined, and nothing measured speaks for
chains: the model never bridged more than 11 frames with pauses, and whenever it was silent for longer it had said
SS first. During an `SS ... SE` silence the thinker is in SILENCE, the state in which it samples PAD or SE on every
frame and in which it meets every turn of the user; inside chained pauses up to 12 frames in 13 are forced and
nothing is decided on them.

## Consequences

- A reply with a long silence between two sentences reads as two turns to everything that counts SS and SE.
- `cut_for_barge_in` already ends a turn at the SS that opens such a silence.
- The item stays "still unknown" for the gate review of M0. It needs a session in which the released model stops
  for more than a second inside a sentence; the three demo recordings do not produce one.

## How to undo

Pass `long_gap="chain"` to `build_agent_turn` where the data pipeline calls it (both values are tested in
`tests/stream/`), change the default and spec 02, and build the streams again. Shards built before stay legal for
`replay`, so mixing is possible but teaches two encodings.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
