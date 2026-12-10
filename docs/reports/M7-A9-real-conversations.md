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
| Reader `read` (turns files, no text; echo rows as `cuts`), `echo`, `echoed`; `pairs` leaves echoed pairs out; `place` does not place a partial transcript (`coverage`); `convert` refuses a record that would lose a long agent turn or talk over the user; a short answer to a long user turn that was not placed ends the stretch; `kept` ends a record before the SE of the agent turn behind it or of a short one over its end, and one frame behind its last user turn when no agent event follows | `saplex.datagen.basis`, `saplex.cloud.basis` | both test files |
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
| None: record ends behind it (`kept`) / the user's next turn (gap p50, p90) / other | 22 / 14 (0.96, 2.32) / 0 | 24 / 14 (0.96, 2.24) / 2 |
| Start later than 1.5 s: the user's next turn first / other | 16 / 6 | 27 / 7 |
| Tokens per second of placed agent clip | 3.53 | 3.27 |
Full set projected from the pilot (records per stretch 0.66, seconds 0.55, the higher talk-over rate of the full
set): about 2,500 records and 15-16 h of 29.3 h of stretches, above the 1,800 of decision 0141.

## Cost
| Run | Machine | Cost |
|---|---|---|
| Probes and plumbing test (made-up conversation) | CPU, H200, L4 | about $0.4 |
| Pilot: clips, hear (H200 112 s, load 55 s), place, build; place and build again after the review | H200, L4, CPU | $0.30 billed |
| Full set, estimated from the pilot (17,947 clips, 49,844 s) | H200, L4, CPU | $8 to $14 |

## Open
1. The full conversion on the lead's word, then the gate (decision 0141): records, hours, refusals, leak check.
2. The pilot predates the second review of #316 (short answers cut, coverage from the turn, inward frames at cuts):
   about 1% fewer records on made-up layouts. Run `turns` again first: the turns files now carry `tracks`.
