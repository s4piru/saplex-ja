# M1-09 Quality gates

`SAPLEX_TASK=M1-09 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 100 --minutes 180`
on one L4: the first 100 dialogues of the 117 scripts of the text runs `M1-02/20261204T095217Z`, `…143024Z` and
`…143029Z`, numbered in that order. Run `20261204T145008Z`, 8,808 s for 10 jobs; the shard is
`M1-09/20261204T145008Z/shards/000000.tar` on the volume of the runs. The tables are
`python scripts/quality_report.py records.json` (9 voices on one row). No human listened (decision 0035, issue #51).

## Results

| Rejected (a slice under 20 is not judged) | Utterances | Rejected |
| --- | --- | --- |
| all | 1244 | 32 (2.6%) |
| ordinary | 1244 | 32 (2.6%) |
| backchannel | 0 | - |
| stop phrase | 0 | - |
| a000 | 622 | 19 (3.1%) |
| the user voices | 622 | 13 (2.1%) |
| u039 | 7 | 4 (57.1%) |
| 9 other user voices with one rejection each | 55 | 9 (16.4%) |

| Finding, over all clips | Clips |
| --- | --- |
| kana CER above the gate | 64 |
| sound before its first word | 48 |
| its end is not heard | 10 |

| Of the run |  |
| --- | --- |
| Utterances, and clips made in up to 3 tries | 1244, 1333 |
| Utterances whose first clip has a finding | 52 (4.2%) |
| Dialogues, records, records dropped by their gates | 100, 94, 0 |
| Exchanges in the records, of those of the scripts | 520 (83.6%) |
| Tokens more than one frame late | 0 (0.0%) |
| Gates of the set that fail | none |
| Seconds and list price of an accepted utterance | 7.3 s, $0.0021 |


| Tries of an utterance | Utterances |
| --- | --- |
| Passed on try 1, 2, 3 | 1192, 15, 5 |
| Rejected after 3 tries | 32: kana CER 18, sound before its first word 11, its end is not heard 3 |
| Dialogues whole, cut short, without a usable exchange | 78, 16, 6 |

## What later tasks need

- Every gate of the set passes: 2.6% rejected (gate 5%), no judged slice above 10%, no late token, no leak.
- The first 100 dialogues hold no backchannel and no stop phrase, and no user voice has 20 utterances: these
  slices are not judged here. `u039` lost 4 of 7 utterances; M1-11 judges voices over more dialogues.
- The second and third try save 20 of the 52 utterances whose first clip has a finding. A rejected utterance
  still cuts its dialogue there: 520 of 622 exchanges stay, and 6 dialogues give no record. For 600 accepted
  dialogues M1-11 plans about 640 scripts.
- Cost at list price: $0.0021 and 7.3 s an accepted utterance, $0.028 a record, $0.017 a minute of dialogue;
  600 dialogues of this length are about $17 on an L4.
- No recognizer that writes kana is confirmed (issue #74): the kana-direct error is not logged, and the kana CER
  comes from the transcript of Qwen3-ASR read by the dictionary.
- Billed for the task: $3.89 of the planned $10 (`docs/reports/costs.md`).
