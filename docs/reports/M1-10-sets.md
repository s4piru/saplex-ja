# M1-10 Single-turn set and coverage sentences

Both sets are on the volume of the runs below `M1-10/<run id>/shards/000000.tar`, one shard a run, with
`records.json` beside it. The tables are `python scripts/quality_report.py <records.json ...>` over the runs of a
set and `python scripts/make_coverage.py <text folder> <records.json ...>`. No human listened (decision 0035,
issue #51).

## Sets

| | Single turns (`1b,2,3a`) | Coverage sentences (`talker`) |
| --- | --- | --- |
| Text runs (their folders lie below `M1-02/`, see the log) | `20261204T173627Z` (seed 0), `20261204T182844Z` (seed 1) | `M1-10/20261204T174413Z` |
| Scripts written, of those asked for | 5,024 of 6,300 questions | 1,869 scripts, 14,952 sentences of 15,000 |
| Audio runs | `20261204T183509Z`, `…183544Z`, `…183619Z`, `…183654Z`, `…185023Z`, `…185058Z` | `20261204T180004Z`, `…180007Z`, `…180145Z`, `…180023Z` |
| Records | 4,865 | 1,869 |
| Records in train, dev, sealed | 4,139, 163, 563 | 1,482, 90, 297 |
| Utterances, rejected after three tries | 10,048, 163 (1.6%) | 14,952, 2,878 (19.2%) |
| Rejected of the agent, of the user voices | 152 (3.0%), 11 (0.2%) | 2,878 (19.2%), none speak |
| Utterances whose first clip has a finding | 1,244 (12.4%), 968 of them not made by the run that was cut | 4,076 (27.3%) |
| Exchanges or sentences in the records | 4,865 (96.8%) | 12,074 (80.8%) |
| Tokens more than one frame late | 1 | 2 |
| Hours of audio, both channels of a record counted once | 23.8 | 23.5 |
| Set gates that fail | none | rejections above 5% and 10% (decision 0038) |

A single-turn record is one question and the answer that the thinker wrote to its text (decision 0036). Its text
run keeps 31% of the agent's answers (51% of the answers have the wrong number of sentences), so 6,300 questions
gave 5,024 scripts. The splits are 157, 10 and 33 voices, not 180, 10 and 10 (decision 0039).

## Coverage of the targets

The targets are tokens of the thinker (decision 0037). The text run kept 14,952 sentences of 16,259 written
(285 lost for a reading, 563 without their target, 447 twice, 12 for a character).

| Tokens of the thinker | Tokens | In a sentence written | In three | In a sentence of the records | In three |
| --- | --- | --- | --- | --- | --- |
| Kanji of the first level | 2,310 | 2,232 (96.6%) | 2,160 (93.5%) | 2,187 (94.7%) | 1,988 (86.1%) |
| Words with a kanji | 3,254 | 3,239 (99.5%) | 3,201 (98.4%) | 3,144 (96.6%) | 2,874 (88.3%) |
| All Japanese tokens | 14,460 | 6,848 (47.4%) | 6,409 (44.3%) | 6,649 (46.0%) | 5,862 (40.5%) |

1,556 (67.4%) of the kanji are heard in words with two readings or more.

## Time and cost

| | |
| --- | --- |
| Text of the single turns, one H200, both models | $8.10 billed for the 5,024 scripts |
| Text of the coverage sentences, one H200, Gemma alone | 894 s, $1.52 at list price |
| Audio of a single-turn run (about 840 questions, `--each 23`) | 6,600 to 8,500 s of L4 over 10 jobs, $1.93 to $2.48 at list price |
| Audio of a coverage run (468 scripts) | 8,300 to 10,000 s, $2.43 to $2.92 |
| First synthesis | 2.4 s a clip for the single turns (cells of 23 clips), 1.05 s for the coverage sentences (one voice) |
| Billed for the task | $35.04 of 40: audio 25.30, text of the single turns 8.10, coverage text 1.64 |
| Billed for a record, the audio shared by its seconds | $0.0045 for a single turn, $0.0071 for a coverage script, $0.0011 for a sentence in it |

On 2026-12-04 at 19:44 UTC Modal took the containers of all ten audio runs away at once (preemption; a job that
is started again refuses to run). The clips were on the volume: `records --resume <run id>` went on from them,
and the 968 clips that the single-turn runs had not reached were made in the second try. Later code: launch
long audio work as several runs and resume a run that ends early; a restarted third job needs its marker
`attempt-second` removed from the volume first.
