# 0076 The frozen thinker writes the reply to a recorded clip (M7-A3)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** in records whose user is a recorded clip, the reply is the frozen thinker's answer to the sentence of the clip, with its token ids saved (`textgen.given`). Plan v2 (A3) says "replies written by Gemma 4".
- **Reason:** it is how every other record is made and the paper's way: the agent stream must be the thinker's own tokens (spec 03, "Text generation"). A reply by Gemma would have to be tokenized again and would teach the LoRA another writer's text. Gemma still fixes the readings.
- **Cost:** none in money (one H200 job either way).
- **Undo:** give `textgen.dialogues` an `agent` step that asks Gemma, and pass its text through the thinker's tokenizer and `accept_reply`.
