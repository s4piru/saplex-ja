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
| Echo (`echo`, 0.3 s) | 6 of 408 ordered training pairs over 5% (pieces 3, 17, 21, 36): their pairs are left out; the echo rows of the other pairs are `cuts` (not counted yet) |
| Long agent turn over a stretch's edge | 805 stretches at the end, 308 at the start (most at the 60 s cut): refused; counted before #316's review (a turn that starts in the last frame now ends the record before its SE, one that ends in the first frame refuses nothing): recount at the pilot |

## Built
| Part | Where | Tests |
|---|---|---|
| `index`: the 6 folders that share a person with the fewest others are held out (6 pieces, 13 persons; 55 of 60 training pieces keep two persons not held out); `refuse` raises in `conversation()`, held persons are never agent or user (0097) | `saplex.datagen.basis` | `tests/datagen/test_basis.py` |
| Turns, two-party stretches, `lay` (stream of a stretch: SE/SS/pauses from `build_stream`, backchannels, barge-in cut by `barge_in.cut`, weights) | same | same, grammar checker passes |
| `asked`, `place` (aligner and `token_onsets`), `convert` (records of the schema, `check_record`) with the models as functions | `saplex.cloud.basis` | `tests/cloud/test_basis_convert.py` |
| Fetch (writable cache), explore, turns (CPU), four jobs (clips CPU, hear H200, place L4, build L4, the longest clips first), shard on `/data/basis/records/<run>/` | `scripts/basis.py` (app `saplex-basis`) | plumbing test below; pilot open (Open 1) |
| Reader `read` (turns files, no text; echo rows as `cuts`), `echo`, `echoed`; `pairs` leaves echoed pairs out; `place` does not place a partial transcript (`coverage`); `convert` refuses a record that would lose a long agent turn and ends a record before the SE of the agent turn behind it | `saplex.datagen.basis`, `saplex.cloud.basis` | both test files |
| Rights row `basis-conversations-1500-ja` with new field `talker: false`; `prepare` refuses it | `configs/rights.jsonl`, `saplex.datagen.rights`, `scripts/train_talker.py::talker_records` | `tests/train/test_talker_train.py` |

Weight rule: 1 up to 8 tokens, 8 / tokens above, floor 0.1; in the event of every agent turn.

## Plumbing test (not Basis: a made-up conversation of 26 Common Voice clips, two tracks, 0.5 s overlaps)
Run through the four jobs with the real models (Qwen3-Omni transcript, Qwen3-ForcedAligner, Mimi).
| Item | Value |
|---|---|
| Agent turns heard, placed, lost | 25, 24, 1 (a character the scripts do not allow) |
| Records, seconds in records | 6, 262 s of 270 s of source |
| Agent turns, backchannels, barge-ins | 23, 1, 0 (no real overlap in the made-up data) |
| Records refused by the grammar checker | 0 |
| H200 job (load 55 s, 25 clips in 8 s) | 14 s of audio per second |
These numbers say the code runs end to end; they are no pilot numbers (share placed, backchannels per second,
overlaps) of the real data.

## Cost (list price, estimated from the jobs' seconds)
| Run | Machine | About |
|---|---|---|
| 5 listing and access probes | CPU | $0.01 |
| Plumbing test: clips, hear, place, build | H200 about 2 min, L4 about 4 min, CPU | $0.35 |
| Total | | about $0.4 of the $5 ceiling |

Estimate for the 60 training pieces (40.7 h), extrapolated from the plumbing test and not from Basis: agent audio
about 20 h (73,000 s) heard at 14 s per s is 1.5 h of H200, so $10 for the thinker, about $3.5 for the aligner and
Mimi on L4, one load of the thinker $0.2: about $14 to $23.

## Open
1. The pilot on piece 1 (two speakers) and piece 46 (three), then the gate (decision 0141) and the full conversion;
   read `short turns lost in records` there (make them cuts only if their share is material).
2. Before it, rerun `turns`: the turns files on the volume have no `cuts` yet, and the builder raises without them.
