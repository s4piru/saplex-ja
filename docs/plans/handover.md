# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-13, C2's 3b started

**State**
- C2 stage 3b runs: `M7-C2/20261213T104533Z` (H200, started 10:45Z, `--minutes 330`, ceiling $33.75; expected about
  4.4 h). Launched from main at 1030ddf with the command of `docs/guide/M7.md` (M7-C2); start pack
  `M7-C2/20261210T072211Z` (C2's own 3a). A checkpoint every 250 steps; resume with the same command plus
  `--run 20261213T104533Z` from a checkout of 1030ddf (the smoke run `20261213T102610Z` resumed 47 -> 111 steps).
- Checked before the start: the training path is identical to the commit the pre-flight verified (1d8b496); every
  record of 3b read once through the trainer's reader (10,237 read, 0 refused, 0 flagged); smoke run at 4.5 s a step,
  90.8-94.0 GiB, settings as decided (3,188 steps, `held` 0.3, 29 folders).
- Month's Modal total before 3b: $1,448.39 of $2,000.
- 4a and 4b: pull request #329 (decision 0145: `late_real` 0.50 by records, eight real sets once, `late_backchannel`
  0.17 on two new draws). 4a 12,752 records, 4b 12,553; every record of both read through the trainer's reader, none
  refused. Waiting for its one independent review, then merge.

**Open**
- At 3b's end: pack, then decision 0143's check with `configs/eval/c2_3b_end.json` (command in `docs/guide/M7.md`,
  M7-C2 step 3); it sets 4a's `held` (0.3 or 0.5). Readout needs the place table and the pooled p50 script kept in
  `outputs/handover-20261211/scratch/c1/` (`e1place.json`, `rep.py`).
- 4a (`--minutes 110-120`, steps 1,263), then compare 4a's end with 3b's end (E11 on both sets, E4, reply p50) before
  4b; 4b's manifest may be rewritten with a lower real share. Then plain 4b, Basis 4b; merge #317 only after the
  plain 4b is launched.
- The loudness flag of the reader in the processed backchannel parts of 4b (about 12% of 1,061 records): being
  checked by #329's reviewer; expected to be the designed gain of `process`.
- Basis: the audit of real records decides whether `build` runs (#316's head 655cbd6; no build started).
- Delete `/data/read-windows/common-voice/` at the end of stage C and record it (#166).
- Waiting for the owner, never merged by the agent: #37, #47; the public page's text; the release.

**Decisions since the last note** (records in `docs/decisions/`)
- 0144: thinking pauses composed at 0.10; 3b reads `real_3b` 0.62 so that 0.515 of its pause turns are real voices.
- 0145: 4a and 4b as above; the real share is above the owner's "about 0.25-0.30" by records, inside it by hours.
- Real barge-in onsets lead their labels by 1-2 frames in about 0.15 of the sampled cases: data unchanged; compare
  stop delays on real and designed voices at C4.
- Open recommendations of the lead: drop the C3 control run; decide Basis for this release after the audit.
