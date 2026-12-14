# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-14, C2 done, C4 next

**State**
- C2 is done. Runs: 3b `M7-C2/20261213T104533Z`, 4a `M7-C2/20261213T181646Z`, 4b `M7-C2/20261213T225858Z` (loss
  0.541). **C2's pack: `M7-C2/20261214T000634Z`** (decision 0151); its end check `M7-C2/20261214T000730Z`. The 4b with
  the real conversations (`M7-C2/20261214T001304Z`, pack `M7-C2/20261214T011928Z`) is worse on every measure and is
  not used. All ends are in `docs/reports/M7-C2-run.md` (temperature 1.0, no nudge).
- #317 (the word-loss weight of `--basis` runs) and #334 (E11's closed loop, decision 0150) are merged. Launch from a
  checkout of main (`wt/C2EV2` is at 82664d5).
- Basis: 2,659 records in `basis/records/<five runs>` (16.0 h), gate of 0141 passed, decisions 0146 and 0147, #316
  merged. Read by the second 4b only.
- Month's Modal total: $1,587.38 of $2,000 (2026-12-14 04:28 UTC).

**Open**
- C4 on C2's pack: the four baseline plans of A2 (`configs/eval/baseline_*.json`) at the decoding chosen there, the
  nudge on and off; the mouth's conditions of gate 4 (plan v2, section 7). At 4b's end without the nudge: E1 0.35
  (gate 0.30), E4 42 of 46 with p50 1.20 s (gate 1.0 s), Common Voice turn 2 answered 30 of 40 (gate 0.9).
- At 4b's end 7 of 200 Common Voice turns get a backchannel and no answer (they are read sentences, not questions):
  read E2 and E11 together at C4.
- E11 on recorded voices counts an answer begun in the clip's quiet tail as early and not answered (9 of 200 turns at
  4a's end): decide at C4 how gate 4 reads it.
- A pause sent as digital silence is taken over far more often (72 against 21 of 150 at 3b's end) and the page asks
  the browser for noise suppression; 38 against 14 at 4a's end, 33 against 10 at 4b's: decide the microphone
  settings at C4.
- Delete `/data/read-windows/common-voice/` at the end of stage C and record it (#166).
- Waiting for the owner, never merged by the agent: #37, #47; the public page's text; the release.

**Decisions since the last note** (records in `docs/decisions/`)
- 0145: 4a and 4b (merged, #329); the real share is above the owner's "about 0.25-0.30" by records, inside by hours.
- 0146, 0147: Basis loses a turn with a silent clip or no sound under its tokens as `alignment`, and refuses a record
  that answers a silent user turn.
- 0148: 4a keeps `held` 0.3. 0149: 4b reads its manifest unchanged. 0150: E11's closed loop gives room behind an
  early start that stopped. 0151: C2's pack is the 4b without the real conversations. 0152: no C3.
- Real barge-in onsets lead their labels by 1-2 frames in about 0.15 of the sampled cases: data unchanged; compare
  stop delays on real and designed voices at C4.
