# 0167 C5's levels 2 and 3 below 0.9 per turn are a known limit of gate 4; Lemon waits 180 s and 240 s (M7-C5, M7-L2)

**Choice:** no rerun of levels 2 and 3: answered 78/80 head on, 76/80 head off, 14 of 16 at one turn each, below the bar
of 0.9 per turn; each miss is one conversation and p50 passes in every way (`docs/reports/M7-C5-release.md`). D5 carries
it as a known limit of gate 4. Lemon's `prepareDirectSeconds` 180: the worst call to ready of four cold starts, 102 s,
plus 60 s not measured (H200 scheduling in `us-west`, a host without the image), rounded up; `prepareSmartSeconds` 240
adds the head's wait and press (60 + 15 s); both under a lease's 300 s. A start without the compiler's cache (about 378
s) is outside both: `scripts/precompile.py` runs before every deploy of the worker.
**Reason:** stage C is final; another run changes neither the model nor a decision. **Undo:** rerun the levels of
`scripts/check_live.py` with more conversations; set other times in Lemon's `config/operations.json`.
