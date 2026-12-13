# M7-A9 Real conversations (reader, conversion, gate)

**Status.** Access granted; `ja/` is on the private volume (`/data/basis/`, 220 files, `index.json`). Held out:
pieces 0, 20, 26, 31, 32, 40 and the persons bs-01, -20, -25, -26, -33, -39, -47, -50, -52, -56, -58, -59, -61
(`configs/eval/heldout.json`). Decision 0141: the records feed a second 4b only.

## Layout (counted on the volume; no content)
| Item | Value |
|---|---|
| Tracks, pieces, persons | 216 FLAC tracks `<stem>.spk_<key>.flac`, 66 pieces (`_c<k>`: groups of one range), 62 persons; 42.7 h, 40.7 h in training pieces |
| `ja/segments.jsonl` | one row per piece: `tracks` (speaker to path, all 216 in the index) and `transcript` rows (speaker, start, end, text, words with times): automatic recognition on each person's own track, one clock for every track of a piece |
| Labels | none: 0 machine labels, 0 human judgments in the 66 pieces; turns are the rows' times (`read`) |
| Training pieces | 60; 52 with two usable speakers (30 s or more, not held), 23 of them with exactly two; 4,020 stretches, 30.0 h of records with both agent choices |
| Echo (`echo`, 0.3 s) | 6 of 408 ordered training pairs over 5% (pieces 3, 17, 21, 36): left out; 989 echo rows of the other pairs are `cuts` (778 of two words or more): 29.34 h of stretches with them, 29.44 h with only the longer ones, 30.03 h with none |

## Built
| Part | Where | Tests |
|---|---|---|
| `index`: the 6 folders that share a person with the fewest others are held out (6 pieces, 13 persons; 55 of 60 training pieces keep two persons not held out); `refuse` raises in `conversation()`, held persons are never agent or user (0097) | `saplex.datagen.basis` | `tests/datagen/test_basis.py` |
| Turns, two-party stretches, `lay` (stream of a stretch: SE/SS/pauses from `build_stream`, backchannels, barge-in cut by `barge_in.cut`, weights) | same | same, grammar checker passes |
| `asked`, `place` (aligner and `token_onsets`), `convert` (records of the schema, `check_record`) with the models as functions | `saplex.cloud.basis` | `tests/cloud/test_basis_convert.py` |
| Fetch (writable cache), explore, turns (CPU), four jobs (clips CPU, hear H200, place L4, build L4, the longest clips first), shard on `/data/basis/records/<run>/` | `scripts/basis.py` (app `saplex-basis`) | plumbing test below; pilot open (Open 1) |
| Reader `read` (turns files, no text; echo rows as `cuts`), `echo`, `echoed`; `pairs` leaves echoed pairs out; `place` does not place a partial transcript (`coverage`) nor words timed past the clip, a silent clip or tokens over silence (`alignment`); `convert` refuses a record that would lose a long agent turn or talk over the user; a short answer to a long user turn that was not placed ends the stretch; `kept` ends a record before the SE of the agent turn behind it or of a short one over its end, and one frame behind its last user turn when no agent event follows | `saplex.datagen.basis`, `saplex.cloud.basis` | both test files |
| Rights row `basis-conversations-1500-ja` with new field `talker: false`; `prepare` refuses it | `configs/rights.jsonl`, `saplex.datagen.rights`, `scripts/train_talker.py::talker_records` | `tests/train/test_talker_train.py` |

## Full set (placed at e36cf04, built at 0478fc5; `heldout.check` passed in all five builds)
No human listened: the agent's text is the thinker's transcript, placed by the aligner (issue #51).
| Run (pieces) | Heard / placed | Records / seconds | Refused: over the user, dropped, at an edge; silent user | Not heard in stretches |
|---|---|---|---|---|
| 20261210T212935Z (10) | 3,361 / 2,758 | 447 / 9,504 | 109, 35, 22; 21 | 4 |
| 20261210T212941Z (10) | 3,499 / 2,969 | 579 / 12,611 | 93, 29, 12; 22 | 8 |
| 20261210T213017Z (10) | 3,277 / 2,698 | 508 / 11,444 | 89, 34, 11; 22 (1 channel) | 13 |
| 20261210T214013Z (11) | 3,579 / 3,057 | 537 / 11,663 | 92, 34, 18; 18 (1 channel) | 6 |
| 20261210T214016Z (11) | 3,689 / 3,191 | 588 / 12,232 | 75, 57, 32; 22 | 2 |
| Total | 17,405 / 14,673 (0.843) | 2,659 / 57,453 (16.0 h) | 458, 189, 95 (0 empty); 105 | 33 |
Lost: coverage 1,144, characters 856, alignment 722, unended 10; within records 269 short turns dropped as too close.
`place`'s rules after the first build (decision 0146), counted on the placed turns of 4d6e58c: words timed past the
clip 304 (66 long), silent clip 246 (21 long; 197 below -60 dBFS, 102 between -60 and -40), sound but none under
the tokens 30 (the review's count). Silent user (decision 0147): 103 records answer a silent user turn, 2 have a
silent user channel throughout; per run equal to the review's count, all 74 of its example ids among them.

## Audit of the built records (each against the tracks and `placed.json`)
| Class | Count |
|---|---|
| Records audited (start found from the user channel) | 2,659 of 2,659 |
| Held agent turns: long / short / cut by a barge-in | 5,251 / 3,915 / 124 |
| Faults: (a) labels, events, agent channel, silent held clip; (b) incl. long; (c); (d); (e) | 0 |
| Accepted: short lost non-answer or silent / short placed dropped by `lay` as too close | 263 / 2 |
| Accepted: tokens over silence only in the record (it ends before the turn's sound; the clip has sound) | 1 |

## Gate (decision 0141)
| Item | Value | Passes |
|---|---|---|
| Heard agent turns placed | 0.843 (0.8 needed) | yes |
| Erased long agent turn (audit (b) long) | 0 | yes |
| Echo pairs over 5% left out | 6 of 408 pairs | yes |
| Records | 2,659 (1,800 needed) | yes |
| `heldout.check` | passed in all five builds | yes |

## Cost
| Run | Machine | Cost |
|---|---|---|
| Probes, plumbing test (made-up conversation), pilot (built twice) | CPU, H200, L4 | about $0.7 |
| Full set: clips, hear, place (five runs) | H200, L4, CPU | $4.48 |
| 2026-12-13: place again, three builds of the five runs (L4), audits and checks (CPU) | L4, CPU | about $5 |
