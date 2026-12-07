# M1-11 Pilot dialogues

690 dialogues of 4 to 8 exchanges went through text generation, synthesis, the gates and the encoding: 670
records on the volume of the runs, `M1-11/<run id>/shards/000000.tar` with `records.json`, stage `3b`. The tables
are `python scripts/quality_report.py <records.json ...>` over the four runs. 20 dialogues of the first run are in
the viewer (`scripts/export_viewer.py`). No human listened (decisions 0035 and 0040, issue #51).

`scripts/make_dialogues.py` is not added: `generate_text.py::generate --count` and `tts_bakeoff.py::records
--each 3` do it.

## Yields

| Step | Count | Share |
| --- | --- | --- |
| Scripts asked for, in two text runs (`20261205T022635Z` seed 3, `…022711Z` seed 4) | 950 | |
| Dialogues finished by the text runs (the agent's answers kept: 67% and 68%) | 710 | 74.7% |
| Dialogues given to the audio runs (`20261205T025246Z`, `…025318Z`, `…025638Z`, `…033830Z`) | 690 | |
| Utterances, rejected after three tries | 8,212, 193 | 2.4% |
| Utterances whose first clip has a finding | 337 | 4.1% |
| Records (a dialogue with a usable exchange), accepted | 670 | 97.1% |
| Whole dialogues | 560 | 81.2% |
| Records with four exchanges or more | 599 | 86.8% |
| Exchanges in the records, of those of the scripts | 3,607 of 4,106 | 87.8% |
| Records in train, dev, sealed | 545, 28, 97 | |
| Tokens more than one frame late | 3 | 0.0% |
| Set gates that fail | 3 user voices above 10% rejected (decision 0040) | |

Findings over all 8,772 clips: 455 sound before the first word, 293 kana CER above the gate, 42 end not heard.

## Timing

| | |
| --- | --- |
| Audio in the records | 17.5 hours |
| Length of a record: mean, median | 94 s, 93 s |
| Length of a record: shortest, 5%, 95%, longest | 11 s, 28 s, 156 s, 195 s |
| Exchanges in a record: mean | 5.4 |
| Records with 1, 2, 3, 4, 5, 6, 7, 8 exchanges | 28, 27, 16, 156, 116, 123, 97, 107 |
| Text: 475 scripts on one H200, both models | 25 minutes a run |
| Audio: a run of about 172 dialogues on one L4, 10 jobs | 8,500 to 9,500 s |
| Audio: seconds of L4 for a record | 54 |

The plan asks for about 120 s a dialogue; a whole dialogue of the scripts is shorter, and a cut one shorter still.

## Cost

| | USD billed |
| --- | --- |
| Two text runs that finished | 5.15 |
| Four audio runs | 10.72 |
| An accepted dialogue, of these | 0.024 |
| Two text runs that were lost (870 dialogues out of GPU memory in the fourth exchange; 950 preempted) | 6.88 |
| The task, of 30 planned | 22.74 |
| An accepted dialogue, with the lost runs | 0.034 |

Later code: a text run keeps nothing until it ends, so 475 scripts a run (25 minutes) bound what a preemption
costs; `japanese.batched` now halves a batch that the GPU memory does not hold.
