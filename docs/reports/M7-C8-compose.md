# M7-C8: the compositions to launch (Track B)

Each command's options, mapped from the runs' `records.json` and `synthesis.json` (try runs of 11 commands by retried
`(row, voice)` pairs; 15 from C1's map). `--draw k` (spec 03): 0 the first 3b one, 1 that of 4a and 4b, 2 a second 3b
one to process. M2-04 runs are of 20261206T, `--each 3`; no M1-11 run is composed. A text copy (`modal volume get`)
is `scripts`, `readings.jsonl`, `result.json` and, for 4a, `fits.json` of `generate_text.py::fits --folder M2-04/<text
run>`: without it 4a draws no barge-in.

## M2-04 dialogues: the 26 commands of `[sets].dialogues` (4,532 records a composition)

    SAPLEX_SOURCE=M2-04 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records \
        --scripts <copy of M2-04/<text run>> --first F --count N --each 3 --resume <first run>,<try runs> \
        --gpu L4 --minutes 90 --stage S --draw k --into <first run>-<name>

`--stage 3b --draw 0 --into <first>-3b`: the plain 3b pool, only the 11 commands that C1's arms did not compose;
`--stage 3b --draw 2 --into <first>-3b2`, then `process`: the processed 3b pool; `--stage 4a,4b --draw 1 --into
<first>-4a`: 4a and 4b, drawn barge-ins and backchannels, part of it then `process`.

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

C1's arms composed all but the 11 "new 3b" as `M7-C1/<first>` and `-wide` (draw 0, main before M7-C8). M7-C8 draws
the pause place: 23 of 54 local 3b records of `172853Z` (draw 0) differ from main before it, so a "new 3b" folder is
not composed as the arms were. One composition of all 26 is 4,532 records, under the 4,644 processed of the 3b target:
accepted by the lead (no extra build, nothing read twice).

## M4-01 barge-ins (the commands of M7-A4): planned barge-ins kept, no drawn one, the table's overlap in `gen`

    SAPLEX_SOURCE=M4-01 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records --scripts <copy of M4-01/<text run>> \
        --first F --count N --each 3 --stage 4a,4b --draw 1 --resume <first run>,<try runs> --gpu L4 --minutes 90 --into <first>-c8

First run (text run, `--first`+`--count`): try runs: `20261207T033302Z` (`032450Z`, 0+185): `050312Z`, `052527Z`;
`033342Z` (`032450Z`, 185+167): `052443Z`, `053439Z`; `033422Z` (`032530Z`, 0+185): `051348Z`, `053553Z`;
`033502Z` (`032530Z`, 185+169): `053049Z`, `055447Z`.

## M4-02 monologues: one recomposition each (no `--variants`), text run `20261207T070444Z`, `--each 1`

    SAPLEX_SOURCE=M4-02 SAPLEX_TASK=M7-C8 modal run --detach scripts/tts_bakeoff.py::records --scripts <copy of M4-02/20261207T070444Z> \
        --first F --count 230 --each 1 --stage 4b --draw 1 --resume <first run>,<try runs> --gpu L4 --minutes 90 --into <first>-c8

First run (`--first`): try runs: `20261207T073633Z` (0): `094749Z`, `101908Z`, `103521Z`; `073713Z` (230): `100500Z`,
`102451Z`; `073753Z` (460): `095805Z`, `101531Z`; `073833Z` (690): `095837Z`, `101712Z`.

## Common Voice replies (real voices: no bank, so no backchannels and no pairs)

    SAPLEX_SOURCE=M7-A3 SAPLEX_TASK=M7-C8 modal run --detach scripts/user_side.py::real --scripts <copy of the reply text run> \
        --again <run> --times 2 --seed 0 --stage 4a,4b --draw 1 --minutes 90

`--again` (reply text run): `20261210T005137Z` (`004032Z`), `005141Z` (`004035Z`), `005152Z` (`004050Z`),
`20261209T210743Z` (`204039Z`), `212245Z` (`035016Z`).

## Order (at most 3 L4 at once, the command with the longest dialogue first, `--minutes 90` for the queue)

Step 6: the 11 `-3b`, the 26 `-3b2`, `real --again <run> --times 2 --seed 0 --stage 3b --draw 0` for `005137Z`,
`005141Z`, `005152Z` (`210743Z`, `212245Z`: C1's recompositions where its adopted arm has them), then
`SAPLEX_TASK=M7-C8 modal run --detach scripts/user_side.py::process --data M7-C8/<first>-3b2,... --count 0 --jobs 3
--minutes 90`. Step 7, after `fits` of the 13 text runs: the 26 `-4a`, the 8 `-c8`, the 5 `real`, then `process` of
the 26 `-4a` and 8 `-c8` folders (real ones are not processed); a dialogue is listed plain or processed, not both.

Bank (`backs` run `M7-C8/20261210T115500Z`): 152 of 157 train voices have backchannels of their own, 151 stop
phrases. u075, u094, u116, u133 and u152 failed every clip at the fixed seed: the second `backs` run is dropped
(undo: a `--seed` option of `backs`, about $0.05).
