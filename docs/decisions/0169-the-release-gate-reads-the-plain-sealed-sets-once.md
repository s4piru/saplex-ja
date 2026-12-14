# 0169 The release gate reads the plain sealed sets, once (M7-D5)

**Choice** (the lead's, before any sealed read): every row of gate 4 is on the plain sets (E11, facts, E4, E2; the
mouth, M4-03, the head; native mode on `facts-common-voice-sealed`, 45 items); no `-opus16` or `-ns` sealed row.
The head's copy errors on numbers and names stay under 0.20 of the scripts that hold the fact, on sealed Common Voice.
**Reason:** the page and Lemon send the microphone as PCM16 (no codec; decision 0161 only turns noise suppression
off), and the gate's bars and C4's limits were read on the plain sets. 0.20: native mode (A7) is the head's best case
and the gate asks 80% of it, so a fifth lost in copying would spend the whole margin; dev: 2/25 Common Voice, 7/29 voices.
**Restarts:** a dead plan reruns only the entries missing from its `result.json`, from a file outside `configs/eval`
named by path; an item's first result counts, a finished sealed run is never sampled twice. **Undo:** none once read.
