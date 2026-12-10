# 0116 The safety net reads the head's script, by a rule without a dictionary (M7-D3)

- **Choice:** with `tune(net=True)` the mouth may only delegate, where it may, while the head's script of the whole turn so far has a number, a time or a name (`script.must`, `script.FACT`: a digit, two numerals, a numeral before a counter, two katakana, a title behind two characters). Off by default.
- **Reason:** the plan names the head's transcript of the turn, and the runtime has none: the head writes an answer, not what it heard, and a second pass for a transcript costs the head's slices twice. The answer to a question about a fact carries the fact. The engine's Python has no morphological dictionary, so the rule is a pattern; it takes loan words in katakana too, which delegates too often and never too seldom.
- **Limit:** the head starts its script behind 3 quiet frames; a mouth that takes the floor before the script has the fact is not caught. The measures run with the net on and off.
- **Undo:** `net` is a setting; the pattern is `script.FACT`.
- Decided by the agent under the owner's standing delegation (2026-12-04).
