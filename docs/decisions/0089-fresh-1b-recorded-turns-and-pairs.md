# 0089 Recorded turns, pairs and dev in the data of stage 1b

- **Choice.** Recorded turns are sentences of training speakers with one to three details
  (`real_sets.details`: a number with a counter, a time, a proper name), heard as written by the recognizer
  (`user_side.gather`), answered by the teacher; they have no minimal pair (a recording cannot change one detail), so
  pairs are synthetic only. The recorded share is the `[mix]` real share (0.45) at most, as many as the supply and
  the answer check allow; ReazonSpeech is archive 0 only (as A3). 2% of the units are a `dev` split with the same
  voices (for the gap between the loss on seen and unseen questions). 0.3 s of silence stand before and behind each
  utterance so that a chain has room. A chain is not heard again (A3: 1.2% kana CER).
- **Reason.** Details of a recording cannot be edited; the plan wants the real share and a dev loss.
- **Undo.** `--real 0` for synthetic only; `--dev 0` for no dev split; `fresh.PAD` for the pad.
