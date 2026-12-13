# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-13, C2's 4a started

**State**
- 3b done: `M7-C2/20261213T104533Z` (3,188 updates, loss 0.620), pack `M7-C2/20261213T150044Z`; its end check is in
  `docs/reports/M7-C2-run.md`; decision 0148: `held` stays 0.3.
- 4a runs: `M7-C2/20261213T181646Z` (H200, `--minutes 130`, ceiling $13.30, 1,263 updates, about 100 min), launched
  from main at b5f22ee (checkout `wt/C2RUN4`): `scripts/train_thinker.py::train --stage 4a --data
  configs/data/user_side_mix.json:4a --v2 --start M7-C2/20261213T104533Z --minutes 130`. Stages 4a and 4b take no
  `--anchor`, `--asked`, `--dev` or `--heard` (their `[v2]` tables have no `ear`; the first start with them,
  `20261213T180107Z`, was refused before any update). Resume: the same command plus `--run 20261213T181646Z` from
  b5f22ee; no `clean` and no change of `left_out.json` meanwhile.
- Basis: 2,659 records in `basis/records/<five runs>` (16.0 h), gate of 0141 passed, decisions 0146 and 0147, #316
  merged. Not read by any run yet.
- Month's Modal total: $1,502.24 of $2,000 (2026-12-13 18:13 UTC).

**Open**
- At 4a's end: pack; measure E11 on both sets, E1, the silenced set and E4, and compare with 3b's end before 4b
  (decision 0143's clauses for 4b; 0145: 4b's manifest may be rewritten with a lower real share). Then plain 4b
  (`--stage 4b`, `--start` 4a's run), then Basis 4b; merge #317 only after the plain 4b is launched.
- A pause sent as digital silence is taken over far more often (72 against 21 of 150 at 3b's end) and the page asks
  the browser for noise suppression: measure again at 4a's and 4b's end, decide the microphone settings at C4.
- Delete `/data/read-windows/common-voice/` at the end of stage C and record it (#166).
- Waiting for the owner, never merged by the agent: #37, #47; the public page's text; the release.

**Decisions since the last note** (records in `docs/decisions/`)
- 0145: 4a and 4b (merged, #329); the real share is above the owner's "about 0.25-0.30" by records, inside by hours.
- 0146, 0147: Basis loses a turn with a silent clip or no sound under its tokens as `alignment`, and refuses a record
  that answers a silent user turn.
- 0148: 4a keeps `held` 0.3.
- Real barge-in onsets lead their labels by 1-2 frames in about 0.15 of the sampled cases: data unchanged; compare
  stop delays on real and designed voices at C4.
- Open recommendations of the lead: drop the C3 control run; decide Basis 4b after the plain 4b is launched.
