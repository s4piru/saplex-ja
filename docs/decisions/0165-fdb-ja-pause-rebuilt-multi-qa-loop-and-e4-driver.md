# 0165 fdb-ja: the pause scenario rebuilt, multi_qa's texts and loop, and E4's driver (M7-E3)

**Choice:** (B3) the 150 + 2 pause items are built again: the designed pause replaces the synthesis's own longest
silence in the middle half of the speech (else the aligner's place), faded 10 ms each side; spans are the VAD's on the
noisy input; no other silence of 0.3 s or more may lie in the turn. multi_qa: the lead reads Gemma's dialogues and
strikes wrong or ambiguous golds, changing facts, trivial chains and repeated topics; a question not heard as designed
is made again; in the loop the turn is taken by a run of 1.0 s or more (the scoring's backchannel bound; runs joined
across quiet under 0.5 s), so a filler or a short answer does not start the 1.5 s. (B4) `fdb_ja.py::run`: 1-8
containers, GPT-Live in waves of 10 halved after a rate limit, stopped before `--usd`. **Reason:** A5 (78 of 150 pauses
had another silence); review of #359. **Undo:** pauses from `*-pause-before-rebuild.jsonl`; `protocol.Loop` at a9a24493.
