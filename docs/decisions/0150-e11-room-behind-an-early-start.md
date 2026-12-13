# 0150 E11's closed loop gives room behind an early start (M7-C2)

Lead; owner's delegation, 2026-12-10.
**Choice:** in `chain.due` only the agent's sound behind the question's last frame ends the wait; a start inside the
question that stops before its end leaves the 7 s of a question without an answer (as `eval.live` already does).
**Reason:** at 4a's end 7 of 200 Common Voice turns were followed by the next question within 2 frames and 4 more
within 0.8 s, because the agent had started early and stopped when the user went on (what 4a trains, E4); none at 3b's
end. They count as not answered, and gate 4 asks 0.9 at every turn. Earlier E11 numbers stay as measured.
**Undo:** revert this pull request; `range(start, now)` in `due`.
