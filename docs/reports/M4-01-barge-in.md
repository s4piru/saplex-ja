# M4-01 Barge-in data of stage 4a

Issue #120, decision 0058. The dialogues of the two text runs of M2-04 (`M2-04/20261206T070409Z`,
`M2-04/20261206T072858Z`) with barge-ins planned in the text, spoken anew as stage 4a. Reviewed by a script over
every record (stream replay, events, levels of the two channels); `scripts/export_viewer.py` opens the shards.
No human listened.

## Runs (volume `saplex-runs`, below `M4-01/`)

| | Text run | Records (`shards/000000.tar`) |
| --- | --- | --- |
| Source 1 | `20261207T032450Z` | `20261207T033302Z`, `20261207T033342Z` |
| Source 2 | `20261207T032530Z` | `20261207T033422Z`, `20261207T033502Z` |

## Text: the plan, the judge, the regeneration

| | Source 1 | Source 2 | Both |
| --- | --- | --- | --- |
| Dialogues started, finished | 370, 352 | 369, 354 | 739, 706 |
| Answers spoken over (planned) | 481 | 513 | 994 |
| Stop phrase, written again unjudged | 82 | 97 | 179 |
| Judged by Gemma: kept, written again | 306, 48 | 327, 43 | 633, 91 |
| Answer itself new, what follows written | 45 | 46 | 91 |
| **Regeneration rate (written again, of the judged)** | 13.6% | 11.6% | **12.6%** |
| Planned barge-ins in the finished dialogues, of them stop phrases | 446, 63 | 486, 82 | 932, 145 (15.6%) |

## Records: 757 barge-ins reviewed

| | Source 1 | Source 2 | Both |
| --- | --- | --- | --- |
| Dialogues, records | 352, 334 | 354, 341 | 706, 675 (15.5 h) |
| Records whose streams do not replay | 0 | 0 | 0 |
| Planned barge-ins whose answer is in a record | 395 | 418 | 813 |
| Barge-ins made (the rest: the answer is said to its end and the dialogue ends) | 371 | 386 | 757 (93.1%) |
| Records with a barge-in | 230 | 230 | 460 |
| Tokens fed and not heard: 0, 1, more | 369, 2, 0 | 384, 2, 0 | 753, 4, 0 |
| Tokens fed beyond the plan (to the group boundary): 0, 1, 2, 3 to 6 | 157, 136, 56, 22 | 167, 133, 58, 28 | 324, 269, 114, 50 |
| Overlap, s: lowest, median, highest | 0.88, 1.12, 1.36 | 0.88, 1.04, 1.36 | 0.88 to 1.36 |
| Agent's channel silent from the cut to the next SE | 370 | 386 | 756 |
| Agent audible in the 0.5 s before the cut | 350 | 363 | 713 |
| User audible in the overlap | 371 | 386 | 757 |
| Stop phrases among the barge-ins | 57 | 69 | 126 (16.6%) |
| Stop phrases as spoken, s: median, longest | 1.84, 3.28 | 1.76, 3.52 | |
| User utterances under 1 s | 2 | 8 | 10 (1.3%) |

- The one record that is not silent behind the cut (`d4a-000379`) has the first samples of the next reply, one
  frame before its SE (level 0.0002): the clip of a turn starts where its stream says, as in stage 3b.
- A stop phrase is "あ、ちょっと待ってください。" and the like: 16.6% of the barge-ins, but about 1.8 s as
  spoken, not under 1 s as the table of spec 03 had it (the row is changed).
- A first pass (`20261206T233836Z`, `20261206T235541Z`; 352 records, 418 barge-ins reviewed, the same findings)
  had a stop phrase only where the judge asked for a new utterance: 34 of 1,019 planned (regeneration rate
  131 of 973, 13.5%). The rule was changed and both sources were run again; its records are not the set.
- Record ids (`d4a-00NNNN`) are unique within a source, as in M2-04; a record keeps the user voice and the
  split of its stage 3b record (`--each 3`).

## Cost

$25.05 billed under the tag `M4-01` (planned 40): text about $5 (smoke runs, two passes, one pass lost to two
runs started in the same second), records about $20 (7 finished runs of about $2.4 to $3.3, one preempted).
