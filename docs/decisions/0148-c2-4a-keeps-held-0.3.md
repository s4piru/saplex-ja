# 0148 C2's 4a keeps `held` 0.3 (M7-C2)

Lead, owner's delegation, 2026-12-13. **Choice:** stage 4a runs with `held` 0.3, as configured; no Fable judge (no
clause is mixed). **Reason:** decision 0143 raises it to 0.5 only if every clause holds at 3b's end (T1.0, no nudge),
and three do not: take-overs on e1-jchat-dev-v2 are 13% (39 of 300; the clause needs 30% or more), at synthetic
sentence ends 29 of 61 (48%; needs 50% or more), and the silenced copies take over 34 points more than their plain
copies (72 against 21 of 150; at most 5). E11 holds (dev 197 of 200, early 3, p50 0.72 s; Common Voice 187, early 35).
3b's end is better than the second C1 arm's 4b pack on every row (`docs/reports/M7-C2-run.md`). Open: a pause sent as
digital silence is taken over far more often, and the page asks the browser for noise suppression (`web/site/app.js`):
measure the silenced set again at 4a's and 4b's end and decide the page's microphone settings at C4.
**Undo:** `held` in `configs/stages/4a.toml`, before 4a's run `M7-C2/20261213T180107Z` ends, or run 4a again.
