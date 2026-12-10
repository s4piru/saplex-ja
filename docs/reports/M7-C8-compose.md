# M7-C8: the compositions to launch (Track B)

What every composition command of M7-C8 takes, mapped from the runs' `records.json` and `synthesis.json` (the try
runs of 11 commands by their retried `(row, voice)` pairs, exact matches; the other 15 from C1's map). `--draw k`
names the composition (spec 03): 0 the first 3b one, 1 the one of 4a and 4b, 2 a second 3b one to process. No
stage may list two compositions of one source dialogue with the same `draw` (`draw` of records.json, `gen.draw`).
M2-04 runs are of 20261206T and take `--each 3`. No M1-11 run is composed (its text runs do not match).

## M2-04 dialogues: the 26 commands of `[sets].dialogues` (4,532 records a composition)

    SAPLEX_SOURCE=M2-04 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records \
        --scripts <copy of M2-04/<text run>> --first F --count N --each 3 --resume <first run>,<try runs> \
        --gpu L4 --minutes 40 --stage S --draw k --into <first run>-<name>

| `--stage`, `--draw`, `--into` | What for |
| --- | --- |
| `3b`, 0, `<first>-3b` | the plain 3b pool: only the 11 commands that C1's arms did not compose |
| `3b`, 2, `<first>-3b2` | a second 3b composition, then `process`: the processed 3b pool |
| `4a,4b`, 1, `<first>-4a` | 4a and 4b, drawn barge-ins and backchannels; part of it then `process` |

| Text run | Commands: first run, `--first`+`--count`: try runs |
| --- | --- |
| `070409Z` | `073125Z` 0+185: `132813Z`, `142243Z`, `143648Z`; `073136Z` (new 3b) 185+185: `132716Z`, `142345Z`, `143400Z` |
| `072858Z` | `132713Z` 0+185: `145251Z`, `150639Z`; `075453Z` 185+184: `131926Z`, `142933Z`, `144505Z` |
| `072918Z` | `133005Z` (new 3b) 0+178: `144430Z`, `145836Z`; `133030Z` (new 3b) 178+177: `144701Z`, `145740Z` |
| `072938Z` | `134203Z` 0+178: `150044Z`, `151419Z`; `145122Z` 178+177: `162638Z`, `163941Z` |
| `072958Z` | `145450Z` 0+185: `162025Z`, `163636Z`; `150120Z` 185+184: `162827Z`, `164122Z` |
| `073018Z` | `075514Z` 0+183: `131931Z`, `143846Z`, `145155Z`; `132839Z` (new 3b) 183+182: `145152Z`, `151120Z` |
| `073038Z` | `151455Z` 0+183: `163728Z`, `164851Z`; `151520Z` (new 3b) 183+182: `164336Z`, `165713Z` |
| `075149Z` | `152049Z` (new 3b) 0+180: `164022Z`, `165359Z`; `152415Z` 180+179: `164942Z`, `170420Z` |
| `113349Z` | `153045Z` (new 3b) 0+180: `165309Z`, `171334Z`; `153110Z` 180+180: `164803Z`, `165814Z` |
| `121138Z` | `165737Z` 0+182: `182052Z`, `183340Z`; `170104Z` (new 3b) 182+181: `181409Z`, `182533Z` |
| `130201Z` | `171035Z` (new 3b) 0+181: `182834Z`, `184145Z`; `171201Z` 181+181: `190239Z`, `192224Z` |
| `130428Z` | `171327Z` (new 3b) 0+177: `182838Z`, `184046Z`; `172057Z` (new 3b) 177+177: `183455Z`, `184727Z` |
| `130453Z` | `172727Z` 0+178: `184652Z`, `185849Z`; `172853Z` 178+178: `184429Z`, `185929Z` |

C1's arms composed all but the 11 marked "new 3b" as `M7-C1/<first>` and `M7-C1/<first>-wide` (draw 0). A copy of a
text run is its `scripts` and `readings.jsonl` (`modal volume get saplex-runs M2-04/<text run>/...`). One
composition of all 26 is 4,532 records, less than the 4,644 processed that the 3b target named: accepted by the lead
(no extra build, nothing read twice); the mix (`stages`) takes what the pools hold.

## M4-01 barge-ins (the commands of M7-A4): planned barge-ins kept, the overlap of the table (0.3-0.8 s)

    SAPLEX_SOURCE=M4-01 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records --scripts <copy of M4-01/<text run>> \
        --first F --count N --each 3 --stage 4a,4b --draw 1 --resume <first run>,<try runs> --gpu L4 --minutes 40 --into <first>-c8

| First run | Text run | `--first` | `--count` | Try runs |
| --- | --- | --- | --- | --- |
| `20261207T033302Z` | `20261207T032450Z` | 0 | 185 | `050312Z`, `052527Z` |
| `20261207T033342Z` | `20261207T032450Z` | 185 | 167 | `052443Z`, `053439Z` |
| `20261207T033422Z` | `20261207T032530Z` | 0 | 185 | `051348Z`, `053553Z` |
| `20261207T033502Z` | `20261207T032530Z` | 185 | 169 | `053049Z`, `055447Z` |

## M4-02 monologues: one recomposition each (no `--variants`), text run `20261207T070444Z`, `--each 1`

    SAPLEX_SOURCE=M4-02 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records --scripts <copy of M4-02/20261207T070444Z> \
        --first F --count 230 --each 1 --stage 4b --draw 1 --resume <first run>,<try runs> --gpu L4 --minutes 40 --into <first>-c8

| First run | `--first` | Try runs |
| --- | --- | --- |
| `20261207T073633Z` | 0 | `094749Z`, `101908Z`, `103521Z` |
| `20261207T073713Z` | 230 | `100500Z`, `102451Z` |
| `20261207T073753Z` | 460 | `095805Z`, `101531Z` |
| `20261207T073833Z` | 690 | `095837Z`, `101712Z` |

## Common Voice replies (real voices: no bank, so no backchannels and no pairs)

    SAPLEX_SOURCE=M7-A3 SAPLEX_TASK=M7-C8 modal run --detach scripts/user_side.py::real --scripts <copy of the reply text run> \
        --again <run> --times 2 --seed 0 --stage 4a,4b --draw 1 --minutes 40

`--again` (reply text run): `20261210T005137Z` (`004032Z`), `005141Z` (`004035Z`), `005152Z` (`004050Z`),
`20261209T210743Z` (`204039Z`), `212245Z` (`035016Z`).
