# 0156 The numbers the owner's text left open in fdb-ja (M7-E2)

Lead; owner's delegation, 2026-12-10. Frozen in `configs/eval/fdb_ja.json` at main 4aa7e7b (PR #340), before any run.
**Choice:** kana CER at most 0.20 (the repo's gate for user voices); Silero-VAD at 16 kHz with its defaults, least
silence 0.1 s on inputs and 0.5 s on outputs; a span is confirmed within 0.1 s of its design; near-duplicates by
character 3-grams, Jaccard 0.5 or more; the pause at the end of a particle or filler in the middle half of the speech;
the 3-5 s offset from the first utterance's end to the second's start; a take-over counts from the user's end on; a
question Gemma answers otherwise is dropped; every system is paired with ours (mouth + head); seeds 20261213 (set), 0
(runs, bootstrap); the persona 「あなたは質問に答える、丁寧な日本語の会話相手です。」; 10 female and 10 male voices.
**Reason:** each follows how the repository already measures the same thing; none is tuned on fdb-ja.
**Undo:** only for a bug that affects every system, with a new record (the owner's rule); pins are filled in M7-E3.
