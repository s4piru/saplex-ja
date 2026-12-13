# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-13, C2's 4b started

**State**
- 3b done: `M7-C2/20261213T104533Z`, pack `M7-C2/20261213T150044Z`. 4a done: `M7-C2/20261213T181646Z` (1,263 updates,
  loss 0.588), pack `M7-C2/20261213T194623Z`, end check `M7-C2/20261213T194731Z`; both ends are in
  `docs/reports/M7-C2-run.md`; decisions 0148 (`held` 0.3) and 0149 (4b's manifest stands).
- 4b runs: `M7-C2/20261213T225858Z` (H200, `--minutes 150`, ceiling $15.34, 1,000 updates), launched from main at
  fb55223 (checkout `wt/C2EV`): `scripts/train_thinker.py::train --stage 4b --data
  configs/data/user_side_mix.json:4b --v2 --start M7-C2/20261213T181646Z --minutes 150`. Stages 4a and 4b take no
  `--anchor`, `--asked`, `--dev` or `--heard`. Resume: the same command plus `--run 20261213T225858Z` from fb55223; no
  `clean` and no change of `left_out.json` meanwhile.
- #317 (the word-loss weight that `--basis` runs read) is merged; #334 changes E11's closed loop (decision 0150).
- Basis: 2,659 records in `basis/records/<five runs>` (16.0 h), gate of 0141 passed, decisions 0146 and 0147, #316
  merged. Not read by any run yet.
- Month's Modal total: $1,532.36 of $2,000 (2026-12-13 23:11 UTC).

**Open**
- At 4b's end: pack; measure with `configs/eval/c2_4a_end.json` from a checkout of main that has #334, split the
  silenced set, compare with 4a's end (4a's pack measured again on Common Voice with the changed loop). Then decide
  Basis 4b (`--stage 4b --basis <the five record folders>`, `--start` 4a's run), then C4.
- E11 on recorded voices counts an answer begun in the clip's quiet tail as early and not answered (9 of 200 turns at
  4a's end): decide at C4 how gate 4 reads it.
- A pause sent as digital silence is taken over far more often (72 against 21 of 150 at 3b's end) and the page asks
  the browser for noise suppression; 38 against 14 at 4a's end: measure again at 4b's end, decide the microphone
  settings at C4.
- Delete `/data/read-windows/common-voice/` at the end of stage C and record it (#166).
- Waiting for the owner, never merged by the agent: #37, #47; the public page's text; the release.

**Decisions since the last note** (records in `docs/decisions/`)
- 0145: 4a and 4b (merged, #329); the real share is above the owner's "about 0.25-0.30" by records, inside by hours.
- 0146, 0147: Basis loses a turn with a silent clip or no sound under its tokens as `alignment`, and refuses a record
  that answers a silent user turn.
- 0148: 4a keeps `held` 0.3. 0149: 4b reads its manifest unchanged. 0150: E11's closed loop gives room behind an
  early start that stopped.
- Real barge-in onsets lead their labels by 1-2 frames in about 0.15 of the sampled cases: data unchanged; compare
  stop delays on real and designed voices at C4.
- Open recommendations of the lead: drop the C3 control run; decide Basis 4b at the plain 4b's end.
