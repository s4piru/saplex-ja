# 0072 A nudge to take the floor behind the user's turn (M6-06)

Proposed by the coding agent; the owner merged it on 2026-12-08 (pull request #149).

- **Choice:** the paper engine adds 4 to the logit of SE from the 8th to the 25th quiet frame (0.64 to 2 s) behind 6 or more loud frames of the user, while the agent is silent (`Ear`, `nudged` in `paper_ja.py`).
- **Reason:** in a voice the thinker has not heard SE loses to PAD by 1 to 2 logits and the agent never answers: 12 of 30 questions in Open JTalk offline, 3 of 15 turns in the owner's session. With the nudge 38 of 40 (`docs/reports/M6-06-turns.md`).
- **Cost:** it takes the floor in pauses of 0.64 s or more: E1 0.25 (was 0.15), turns inside the speech of E3 9 of 40 (was 4 of 50), and answers of the other voice start 1.04 s behind the question (0.56 s without).
- **Undo:** `Ear.bias = 0.0`. The cure is training with other voices on the user's side (the plan in the report, about $70); the nudge goes when E11 passes without it in a held-out voice.
