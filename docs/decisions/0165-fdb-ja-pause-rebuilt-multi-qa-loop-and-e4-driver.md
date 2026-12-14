# 0165 fdb-ja: the pause scenario rebuilt, multi_qa's texts and loop, and E4's driver (M7-E3)

**Choice:** (B3) the 150 + 2 pause items are built again: the designed pause replaces the synthesis's own longest
silence in the middle half of the speech (else the aligner's place), faded 10 ms each side; spans are the VAD's on the
noisy input; no other silence of 0.3 s or more may lie in the turn. multi_qa: the lead reads Gemma's dialogues that
pass the checks and strikes wrong or ambiguous golds, changing facts, trivial chains and repeated topics; a question not
heard as designed is made again with the next seed, and a text whose audio failed may be tried again; "spoke" is 0.25 s
of 20 ms windows at -40 dBFS or more, a turn 60 s at most. (B4) `fdb_ja.py::run`: 1-8 containers, GPT-Live in waves
of 10 halved after a rate limit, stopped before `--usd` (40), resumable. **Reason:** A5 (78 of 150 pauses had another
silence); four voices dropped 29 of 56 dialogues. **Undo:** pauses from `*-pause-before-rebuild.jsonl` with #352's code.
