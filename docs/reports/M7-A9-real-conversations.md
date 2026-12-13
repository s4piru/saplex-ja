# M7-A9 Real conversations (reader, pilot, conversion)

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
| Long agent turn over a stretch's edge | the 805 and 308 counted before the review were mostly lost or forbidden turns that start in a stretch's last frame (rounding); decision 0142 ends such records before their SE: the pilot refuses 0 and 1 |
| Agent start over the user (`TALK_OVER`) | long agent turns starting more than 0.8 s before a long user turn ends: 742 of 4,013 stretches hold one (refused) |

## Built
| Part | Where | Tests |
|---|---|---|
| `index`: the 6 folders that share a person with the fewest others are held out (6 pieces, 13 persons; 55 of 60 training pieces keep two persons not held out); `refuse` raises in `conversation()`, held persons are never agent or user (0097) | `saplex.datagen.basis` | `tests/datagen/test_basis.py` |
| Turns, two-party stretches, `lay` (stream of a stretch: SE/SS/pauses from `build_stream`, backchannels, barge-in cut by `barge_in.cut`, weights) | same | same, grammar checker passes |
| `asked`, `place` (aligner and `token_onsets`), `convert` (records of the schema, `check_record`) with the models as functions | `saplex.cloud.basis` | `tests/cloud/test_basis_convert.py` |
| Fetch (writable cache), explore, turns (CPU), four jobs (clips CPU, hear H200, place L4, build L4, the longest clips first), shard on `/data/basis/records/<run>/` | `scripts/basis.py` (app `saplex-basis`) | plumbing test below; pilot open (Open 1) |
| Reader `read` (turns files, no text; echo rows as `cuts`), `echo`, `echoed`; `pairs` leaves echoed pairs out; `place` does not place a partial transcript (`coverage`) nor words timed past the clip, a silent clip or tokens over silence (`alignment`); `convert` refuses a record that would lose a long agent turn or talk over the user; a short answer to a long user turn that was not placed ends the stretch; `kept` ends a record before the SE of the agent turn behind it or of a short one over its end, and one frame behind its last user turn when no agent event follows | `saplex.datagen.basis`, `saplex.cloud.basis` | both test files |
| Rights row `basis-conversations-1500-ja` with new field `talker: false`; `prepare` refuses it | `configs/rights.jsonl`, `saplex.datagen.rights`, `scripts/train_talker.py::talker_records` | `tests/train/test_talker_train.py` |

Weight rule: 1 up to 8 tokens, 8 / tokens above, floor 0.1; in the event of every agent turn.

## Pilot (piece 1 two speakers, 26.5 min | piece 46 three speakers, 29.4 min; all rules; run 20261210T202152Z)
No human listened: the agent's text is the thinker's transcript, placed by the aligner (issue #51).
| Item | Piece 1 | Piece 46 |
|---|---|---|
| Agent turns heard / placed (share) | 212 / 179 (0.844) | 190 / 169 (0.889) |
| Lost: coverage, characters, alignment | 23, 9, 1 | 15, 5, 1 |
| Stretch seconds used / skipped (three speakers, overlap or cut; too short or one-sided) | 1,198 / 1,663; 200 | 1,235 / 4,731; 887 |
| Echo pairs over 5% (left out) | 0 of 2 | 0 of 6 |
| Stretches / records / refused: long turn dropped, at an edge, over the user | 58 / 42 / 6, 0, 10 | 59 / 48 / 3, 1, 7 |
| Short agent turns lost inside kept records | 1 | 0 |
| Records, seconds in records per hour of source | 95, 1,780 | 98, 1,818 |
| Agent backchannels per minute; barge-ins | 0.84; 1 | 0.94; 2 |
| Reply gap, user end to agent turn SE (s): p10 / p50 / p90 (replies) | -1.04 / 0.40 / 1.92 (52) | -0.24 / 0.56 / 2.56 (52) |
| Share of those gaps over 1.5 s / under 0 | 0.19 / 0.38 | 0.25 / 0.17 |
| User turn ends: agent turn SE within 1.5 s / 3 s / none in the record | 0.45 / 0.54 / 0.34 of 105 | 0.40 / 0.51 / 0.32 of 124 |

## Full set (heard and placed at 4d6e58c: 15,257 of 17,405 agent turns placed, 0.877)
| Item | Value |
|---|---|
| Built at 655cbd6 | run 20261210T212935Z (10 pieces): 464 records, 9,971 s; refused: long turn over the user 115, dropped 38, at an edge 22; turns not heard in stretches 4 |
| Audit of its records (start found: 464 of 464) | (a), (c), (d), (e), (b) long: 0; (b) placed short inside: 4 (1 a short answer); accepted: short lost non-answer or silent 21, short dropped as too close 1 |
| Cause of the 4 and of the pilot's bs-046-08-18-002 | the aligner timed words past the clip's end (to 0.96 s in 0.43 s); `lay` dropped the turn (3+ tokens not heard) |
| Placed turns timed past their clip, five runs (real clip lengths) | 304 (238 short, 66 long; a dropped long one refuses its record); `place` now gives `alignment`: 0.859 placed |
| Placed turns with a silent clip (loudest 10 ms below -50 dBFS), the rest | 246 (225 short, 21 long; 197 below -60, 102 between -60 and -40; short turns' median -13.5); `alignment` (decision 0146): 0.845 placed |
| Placed turns with sound but none under their tokens (SE to SS, 3 frames later), the rest | 30 by the review (27 short, 3 long); `alignment` (decision 0146): 0.843 placed, records unchanged |

## Cost
| Run | Machine | Cost |
|---|---|---|
| Probes, plumbing test (made-up conversation), pilot (built twice) | CPU, H200, L4 | about $0.7 |
| Full set: clips, hear, place (five runs) | H200, L4, CPU | $4.48 |
| Build of run 20261210T212935Z (L4, 9 min), its audit (CPU, 17 min), checks | L4, CPU | about $0.5 |

## Open
1. Place the five runs again (both rules of `place`), build and audit them, then the gate (decision 0141).
