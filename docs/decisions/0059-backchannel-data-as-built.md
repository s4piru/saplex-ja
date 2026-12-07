# 0059 Backchannel data: sentences as clips, 920 monologues, no pairs, E2 and E5 with M4-03

- **Choice:** a monologue is spoken sentence by sentence, behind an ordinary exchange; the SE of an agent
  backchannel is 0.1 to 0.5 s behind the clause end (its sound 0.4 s later); 920 monologue dialogues x 3 variants
  (893 give records), not 2,000 x 3; no minimal pairs as pairs, no two-channel dialogue TTS; E2 and E5 are measured in M4-03.
- **Reason:** the recognizer of the gates hears 128 tokens, and a reply to a monologue that opens a dialogue
  breaks the reply rules six times in seven; the sound lies in the window that E2 scores (0.2 to 1.0 s); the task
  has $20 and a dialogue costs about $0.015; the records of 4b have the user's "うん" over answers that go on,
  those of 4a the barge-ins; no model has been trained on backchannels yet.
- **Undo:** `generate --monologues <n> --seed 1` and `records --stage 4b --variants 3` for more monologues; for
  pairs, a simulator prompt that opens a barge-in with "うん、" in `textgen.dialogues`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
