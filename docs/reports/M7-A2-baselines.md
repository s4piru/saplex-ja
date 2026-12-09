# M7-A2 Baselines: the harness and its pilot

First version: the harness of plan A2 and a pilot. The full baselines are not run yet (the lead runs them on the
sets of A1). Model: pack `M4-03/20261208T112843Z`, `configs/serve/profile_ja_live.yaml`, one H200. No human
listened; nothing here is judged by ear.

## Harness

`saplex.eval.sets` (stored sets, sealed ones at gate 3 or 4 with `used.json`), `saplex.eval.plan` with
`run_paper.py::evaluate --plan <file> [--gate 3]` (runs with their tune keys in one open engine),
`saplex.eval.outcomes` (`runs[k].rows` of `result.json`: a row per item and turn, with `nudge`, the mark of a turn
whose end the ear heard), `python -m saplex.eval.paired a/result.json b/result.json` (exact McNemar, paired
bootstrap over items), `scripts/store_questions.py` (a folder of questions as a set, CPU). Spec 06 has the rules.
A run over records names `"floor": false`: the records have their own room tone (the profile of the gates).

## Pilot

Run `M7-A2/20261209T034119Z`, plan `configs/eval/plan_pilot.json`, one container: 5 conversations of `e11-ojt-m6`
(the Open JTalk questions of M6-06, decision 0074), 5 items each of E3, E4, E5, E1 and 3 of E2, nudge off and on.

| Measure | Nudge off | Nudge on | M6-06 (off; on) | Direction |
|---|---|---|---|---|
| E11 Open JTalk, answered, turn 1 to 5 | 3/5 2/5 3/5 2/5 1/5 = 11/25 | 5/5 each = 25/25 | 12/30; 38/40 | agrees |
| E11 Open JTalk, delay p50 by turn | 0.56 to 1.84 s | 0.96 to 1.12 s | 0.56 to 0.64; 0.96 to 1.12 s | agrees |
| E11, turns in which the ear heard the end | 18/25 (all 14 unanswered ones) | 19/25 | not measured | |
| E3 answered; inside the speech; delay p50 | 4/5; 1; 0.56 s | 4/5; 1; 0.56 s | 0.96; 4/50 and 0.975; 9/40 | no change on 5 items |
| E1 turns taken in the pause | 1/5 | 2/5 | 0.15; 0.25 | agrees |
| E4 stopped; stop latency p50 | 2/5 (2 interruptible); 0.96 s | the same rows | 0.73; 0.87 (no sign of a change) | agrees |
| E5 continued | 1/5 (2 interruptible) | the same rows | 0.62; 0.53 (no sign of a change) | agrees |
| E2 backchannels a second; placed; take-overs | 0.09; 1.0; 2/3 | 0.10; 0.9; 2/3 | not measured (gate: 0.089, 0.94) | |

- Paired, E11 answered, on less off: +0.56, 95% interval +0.44 to +0.68 (5 conversations drawn whole), McNemar
  14 turns for on, 0 for off, p = 0.0001. The other paired tables hold 0: ties on 5 items.
- The 5 traces of E3 are the same frame for frame with the nudge on and off (answers start 0.48 to 0.72 s behind
  the speech). The one take-over the nudge adds is in a pause of E1 (`d1b-003614`). Five items check the
  harness; they are no baselines.

## GPU time per item (offline stepping takes 0.87 to 0.92 s per second of audio)

| Mode | Audio per item | GPU seconds per item | List price per item |
|---|---|---|---|
| E11 conversation of 5 turns (Open JTalk) | 54 s | 47.3 | $0.084 |
| E3 item (also the run without the clip of E4 and E5) | 20.8 s | 18.7 | $0.033 |
| E1 item | 22.4 s | 20.0 | $0.036 |
| E4, per interruptible item, the run with the clip | 28.5 s | 25.4 | $0.045 |
| E5, per interruptible item, the run with the clip | 22.5 s | 20.6 | $0.037 |
| E2 item | 43.6 s | 37.7 | $0.067 |
| Per container: start, engine open, reading the records | | 179 | $0.32 |

## Estimate of the full baseline run (one setting of the nudge; both settings cost twice)

| Part | Size | GPU time | List price |
|---|---|---|---|
| E11, five groups of `dev` (dev voices, Open JTalk, Common Voice, ReazonSpeech, J-CHAT), 40 each | 200 conversations | 2.6 h | $16.8 |
| Facts v2 (assumed: 27 s of audio an item, half a conversation) | 200 items | 80 min | $8.5 |
| E3, E1, E4, E5, E2 on the records | 138, 100, 60, 60, 60 | 2.5 h | $16.0 |
| Stored `e4` and `e2` in unheard voices (assumed: as E4 and E2 above) | 60, 60 | 1.1 h | $7 |
| All | | 7.6 h | about $48 |

Both settings come to about $97, above the $30 of the task. What costs least to drop: the second setting of E4,
E5 and E2 (the nudge acts only while the agent is silent; their rows are the same in the pilot), and E3 at 138
items (60 share their runs with E4 and E5). The lead decides.

## Runs and list-price cost

| Run | What | Seconds | Cost |
|---|---|---|---|
| app `ap-o6Th8HJjjuswGwJ1biqY1P` | `store_questions.py`: `M7-A1/sets/e11-ojt-m6`, CPU | under 60 | under $0.01 |
| `M7-A2/20261209T033430Z` | smoke: 1 item of each kind, H200 | 343 | $0.61 |
| `M7-A2/20261209T034119Z` | pilot, H200 | 1,449 | $2.57 |

Total $3.18 of the $7 of this assignment.

## Open

- A sealed set on the data volume cannot be recorded as used: `run_paper.py` mounts that volume read-only, so
  `sets.load` fails there before the engine opens. Mount it writable for the gate runs.
- `e11-ojt-m6` has no texts (an on-topic judge cannot use it) and 8 conversations, not 40.
