# M7-A2 Baselines of the served model (ear D, the nudge of decision 0072)

Four containers on 2026-12-09, engine as served after M7-A5, `dev` sets only (no sealed set was read). Plans:
`configs/eval/baseline_chains.json`, `baseline_facts.json`, `baseline_records.json`, `baseline_off.json`; record
modes over `--data` of M1-10 (six folders) and, for E2, of M4-02. Runs under `/runs/M7-A2/`: `20261209T071119Z`
(chains), `071122Z` (facts, e4, e2), `071255Z` (records), `071137Z` (nudge off). Every later model is run on the
same plans and compared paired on the rows (`python -m saplex.eval.paired`).

## E11: turns answered (40 conversations of 5 turns for each set; delay p50 0.96 s in every set with the nudge)

| Set | Nudge | Turn 1 to 5 | All turns | Conversations answered whole |
|---|---|---|---|---|
| `e11-dev-voices` | on | 0.97 0.93 0.97 0.93 0.97 | 191/200 = 0.955 | 32/40 |
| `e11-ojt-dev` | on | 1.00 0.93 0.97 0.90 0.97 | 191/200 = 0.955 | 32/40 |
| `e11-common-voice-dev` | on | 0.95 0.85 0.72 0.68 0.85 | 162/200 = 0.810 | 16/40 |
| `e11-dev-voices-opus16` | on | 1.00 0.97 1.00 1.00 0.95 | 197/200 = 0.985 | 37/40 |
| `e11-dev-voices-ns` | on | 1.00 0.93 1.00 0.97 0.93 | 193/200 = 0.965 | 33/40 |
| `e11-common-voice-dev-opus16` | on | 0.95 0.82 0.82 0.80 0.85 | 170/200 = 0.850 | 19/40 |
| `e11-common-voice-dev-ns` | on | 0.93 0.80 0.78 0.70 0.85 | 162/200 = 0.810 | 14/40 |
| `e11-dev-voices` | off | 0.47 0.50 0.30 0.33 0.25 | 74/200 = 0.370 | 0/40 |
| `e11-ojt-dev` | off | 0.40 0.42 0.40 0.35 0.25 | 73/200 = 0.365 | 0/40 |
| `e11-common-voice-dev` | off | 0.23 0.45 0.25 0.12 0.25 | 52/200 = 0.260 | 1/40 |

- Target (plan section 2): at least 0.9 in every turn in unheard voices. With the nudge the designed voices and
  Open JTalk meet it in every turn; real speakers do not (0.68 to 0.95). Without the nudge nothing does.
- Paired, nudge on less off, all turns: Common Voice +0.550 [0.445, 0.640] (117 turns only with it, 7 only
  without, McNemar p < 0.0001); the other two sets likewise (+0.585, +0.590).
- The browser path (Opus at 16 kbit/s, room tone with a gate) costs nothing measurable on these sets.

## Facts (fact test v2, nudge on; right = the reply to the checked turn holds an accepted answer)

| Set | Right | Number | Time | Name | Topic |
|---|---|---|---|---|---|
| `facts-dev-voices` | 12/120 | 4/30 | 3/30 | 4/30 | 1/30 |
| `facts-ojt-dev` | 1/120 | 0/30 | 0/30 | 0/30 | 1/30 |
| `facts-common-voice-dev` | 0/51 | 0/23 | 0/10 | 0/18 | |

Counts recounted from the stored replies after the recheck of the sets (pull requests #195, #198): scorer on main, real-speech set pruned to 51 items.

The replies are on the persona and off the content ("私の名前は「サプ」です。"); the turns are answered (268 of
279 clips of `facts-dev-voices`). The mouth does not carry what the user said. Gate 1 is in
`docs/reports/M7-A7-gate-1-decision.md`.

## Turn taking, barge-in, backchannels

| Measure | Nudge on | Nudge off | Target |
|---|---|---|---|
| E3 take-overs; early; delay p50 / p90 (138 records) | 0.978; 15; 0.56 / 1.04 s | 0.978; 6; 0.56 / 0.80 s | at least 0.95 |
| E1 turns taken in a pause (100 records) | 0.32 | 0.16 | at most 0.30 |
| E4 stopped of interrupted; stop p50 (60 records) | 46/49 of 60 = 0.77; 1.44 s | not run | 0.90 within 1.0 s |
| E5 continued of interrupted (60 records) | 38/49 of 60 = 0.63 | not run | at least 0.50 |
| E2 backchannels a second; placed; take-overs (60 records) | 0.089; 0.89; 41 | not run | |
| `e4-dev-voices`: stopped; stop p50; in time (60) | 45/55 of 60 = 0.75; 1.28 s; 16 | not run | 0.90 within 1.0 s |
| `e4-ojt-dev`: stopped; stop p50; in time (60) | 34/41 of 60 = 0.57; 1.12 s; 13 | not run | |
| `e2-dev-voices` / `e2-ojt-dev`: backchannels a second; placed | 0.127; 0.85 / 0.125; 0.70 | not run | |

The nudge doubles the turns taken in a pause (E1 0.16 to 0.32, over the target) and the early take-overs of E3.

## Cost

GPU time 9.2 h in four containers (a conversation of E11 takes 35 s, a fact item 9 to 18 s); billed under the tag
M7-A2: $60.8 for these four runs ($63.97 with the pilot), against $30 planned for the task: both settings of the
nudge and the browser-path sets were kept because every later comparison is paired on these rows.
