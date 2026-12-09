# M7-A9 Real conversations (phase 1: fetch, converter, plumbing test)

**Status.** Access to `basis-ai/basis-conversations-1500` is not granted yet: the Hugging Face API answers
"your request ... is awaiting a review from the repo authors" (403 on every file, 2026-12-09, three tries).
The owner accepted the license; the authors have not approved the request. Nothing of the data was read, so
the layout below is from the file listing (metadata only) and the label format and the pilot on two real
conversations are open.

## Layout (from the listing; no content)
| Item | Value |
|---|---|
| Repository | `ja/` has 218 files, 6.76 GB: `ja/metadata.jsonl` (195 KB), `ja/segments.jsonl` (43.6 MB), `ja/audio/<conversation>/<file>.flac` |
| Conversations | 66 pieces in 51 folders under `ja/audio/` (10 folders with 2 to 4 pieces); 216 FLAC tracks named `<stem>.spk_<key>.flac`, one per person and piece (the files of a folder with one stem); 62 persons, 26 in several folders |
| Root documents | `ANNOTATIONS.md` (6 KB) and `FIELDS.md` (9 KB) define the labels; `explore` prints them and the type of every field of the two `.jsonl` files, no strings that could be an id, a speaker or a text |
| Other languages | 13,500 more files (es, ar, hi, en, ...): never downloaded |

## Built
| Part | Where | Tests |
|---|---|---|
| `index`: the 6 folders that share a person with the fewest others are held out (6 pieces, 13 persons; 55 of 60 training pieces keep two persons not held out); `refuse` raises in `conversation()`, held persons are never agent or user (0097) | `saplex.datagen.basis` | `tests/datagen/test_basis.py` |
| Turns, two-party stretches, `lay` (stream of a stretch: SE/SS/pauses from `build_stream`, backchannels, barge-in cut by `barge_in.cut`, weights) | same | same, grammar checker passes |
| `asked`, `place` (aligner and `token_onsets`), `convert` (records of the schema, `check_record`) with the models as functions | `saplex.cloud.basis` | `tests/cloud/test_basis_convert.py` |
| Fetch, explore, four jobs (clips CPU, hear H200, place L4, build L4), shard on `/data/basis/records/<run>/` | `scripts/basis.py` (app `saplex-basis`) | not run on the dataset |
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

Estimate for 45 training conversations (about 36 h), extrapolated from the plumbing test and not from Basis:
agent audio about 18 h (65,000 s) heard at 14 s per s is 1.3 h of H200, so $9 for the thinker, about $3 for the
aligner and Mimi on L4, one load of the thinker $0.2: about $12 to $20.

## Open
1. Access (the owner or the authors). Then: `fetch`, `explore`, a function that turns `segments.jsonl` into
   `/data/basis/turns/<number>.json` (the contract of `scripts/basis.py`), the pilot on conversations 0 and 1.
2. The pilot table (stretches used and skipped, agent turns, backchannels per second, overlaps, share placed,
   seconds in records per hour of source, cost per hour) and the full estimate wait for it.
