# 0164 fdb-ja: safe spellings, GPT-Live as a listener hears it, and the turn and pause rules (M7-E3)

**Choice:** (A1) a spelling is kept only where no reply can hold it by chance (`texts.safe`: no placeholder, no kana
under 3 characters, no single character but a numeral, a number not in kana); 30 items left without one were refilled
and 80 rewritten. (B1) GPT-Live's audio plays in the order it came, a chunk from its arrival or the end of the one
before; the loop judges that; every other event is kept with its arrival. Nothing is cut: the primary WebSocket has no
event to stop playback, and its audio comes in real time (smoke: at most 0.17 s queued, 0.03 s at an overlap's start).
(B2) A turn is taken by the first take-over that ends after the user's end, its latency that start less the end (below
0 if it began over the user); a pause by a take-over that overlaps it. **Reason:** the coordinator's reviews of #352
and #359 (2026-12-14). **Undo:** revert `texts.safe`, `adapters.converse`, `score.outcomes`.
