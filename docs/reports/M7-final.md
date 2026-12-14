# M7-E1 Final comparison from the logs

What each change bought, from logged `result.json` files only (`python -m saplex.eval.paired a b --runs i,j`;
second less first, the changed system second; 95% interval by the paired bootstrap over items). No new run, no
other model. Each system at its own served decoding: M4-03 greedy with the nudge (4.0), the mouth at T1.0 without
it (decision 0160); the head and net rows at the mouth's decoding on both sides. No human listened.

## Paired differences (cell: diff [95% CI] first-run:index / second-run:index)

| Change | E11 answered: dev voices; Open JTalk; Common Voice | E3 answered | E1 taken | E4 stopped: records; dev voices; Open JTalk | E5 continued | E2 take-over: records; dev voices; Open JTalk | Facts right: Common Voice; dev voices; Open JTalk |
|---|---|---|---|---|---|---|---|
| M4-03 → stage-C mouth | no comparable log (a) | -0.007 [-0.043, +0.029] A2r:0/C4r:0 | +0.030 [-0.080, +0.130] A2r:3/C2b:0 | -0.067 [-0.200, +0.067] A2r:1/C2b:6; +0.083 [-0.033, +0.217] A2f:3/C4f:3; +0.233 [+0.083, +0.383] A2f:4/C4f:4 | +0.017 [-0.150, +0.167] A2r:2/C4r:1 | +0.200 [+0.083, +0.317] A2r:4/C4r:2; +0.400 [+0.200, +0.600] A2f:5/C4f:5; +0.600 [+0.450, +0.725] A2f:6/C4f:6 | +0.196 [+0.098, +0.314] A2f:0/C4f:0 (51 items); +0.508 [+0.408, +0.600] A2f:1/C4f:1; +0.517 [+0.425, +0.608] A2f:2/C4f:2 (f) |
| Nudge on → off (mouth) | -0.005 [-0.030, +0.015] C4n:0/C2b:1; +0.005 [0.000, +0.015] C4n:1/C4c:0; +0.010 [-0.020, +0.040] C4n:2/C2b:2 | -0.022 [-0.051, 0.000] C4n:3/C4r:0 | -0.250 [-0.340, -0.150] C4n:4/C2b:0 | 0.000 [-0.117, +0.100] C4m:0/C2b:6; -0.050 [-0.133, +0.017] C4m:1/C4f:3; -0.050 [-0.117, +0.017] C4m:2/C4f:4 | no comparable log (b) | no comparable log (b) | no comparable log (b) |
| Head off → on | waits for D5 (c) | no comparable log (d) | no comparable log (d) | records and dev sets: no comparable log (d); sealed sets wait for D5 (c) | no comparable log (d) | no comparable log (d) | +0.431 [+0.275, +0.588] D3c:0/D3c:1 (51 items); +0.100 [-0.050, +0.250] D3v:0/D3v:1 (60); Open JTalk: no comparable log (e) |
| Safety net off → on (head on) | no comparable log (e) | no comparable log (e) | no comparable log (e) | no comparable log (e) | no comparable log (e) | no comparable log (e) | -0.059 [-0.137, +0.020] D3c:1/D3c:4; 0.000 [-0.100, +0.100] D3v:1/D3v:2; Open JTalk: no comparable log (e) |

Lower is better for E1 and E2 take-over; higher for the rest. Delays (p50, s, same pairs): E3 +0.16 [+0.08, +0.16]
M4-03 → mouth, +0.08 [0.00, +0.08] nudge on → off; facts +0.08 [0.00, +0.24] (Common Voice) and [0.00, +0.16] (dev
voices) head off → on, net on +0.08 [0.00, +0.16] and 0.00 [-0.08, +0.08]. E4 stop delay M4-03 → mouth: records
-0.48 [-0.96, +0.32], dev voices -0.56 [-0.80, -0.16], Open JTalk -0.08 [-0.40, +0.24].

## Why a cell is empty

- (a) M4-03's E11 runs (`A2e`, 2026-12-09) score the loop before decision 0150 (2026-12-13), the mouth's after it;
  no M4-03 E11 run after 0150 exists, and D5 runs M4-03 on the sealed fact sets only. The same holds for the Opus
  16 kbit/s and spectral-gate variants.
- (b) No mouth run with the nudge on for E5, E2 or the fact sets (C4's nudge plan held E11, E3, E1 and E4 only;
  `c4_nudge.json`, `C4m`); nor for the E11 variants.
- (c) D5 runs the head on E11 in the three sealed groups and on the sealed E4 sets beside the mouth on the same
  items (`d5_head.json`, `d5_mouth.json`); its rows are added once its report is merged.
- (d) No head run on E3, E1, E5, E2 or the E4 records and dev sets: D3 ran the head on the fact sets only and D5
  on facts, E11 and sealed E4.
- (e) The safety net was run on the Common Voice and dev-voice fact sets only (D3), the head on no Open JTalk fact
  set; D5 runs no net.
- (f) M4-03's fact rows were scored before the scorer fixes of 2026-12-09 (katakana as hiragana, no numeral inside a
  longer number); M7-A1 recounted M4-03 from its stored replies with the scorer on main and kept 0/51 and 12/120;
  Open JTalk's stored replies, rescored here against `M7-A1/sets/facts-ojt-dev/index.json`, keep 1/120 (no row
  changed; the mouth's 63/120 too). The 9 Common Voice items pruned later (M7-A1) are left out of the pair.

## Runs (`saplex-runs:/<task>/<run>/result.json`)

| Key | Run | System, decoding | Runs used (index: set or mode) |
|---|---|---|---|
| A2e | `M7-A2/20261209T071119Z` | M4-03, greedy, nudge 4.0 | E11 (not compared, a) |
| A2f | `M7-A2/20261209T071122Z` | M4-03, greedy, nudge 4.0 | 0-2 facts CV, dev voices, Open JTalk; 3-4 e4; 5-6 e2 |
| A2r | `M7-A2/20261209T071255Z` | M4-03, greedy, nudge 4.0 | 0 E3, 1 E4, 2 E5, 3 E1, 4 E2 (records) |
| C2b | `M7-C2/20261214T000730Z` | C2 pack (4b's end), T1.0, nudge 0 | 0 E1, 1 e11 dev voices, 2 e11 Common Voice, 6 E4 |
| C4c | `M7-C4/20261214T044509Z` | C2 pack, T1.0, nudge 0 | 0 e11 Open JTalk |
| C4f | `M7-C4/20261214T044524Z` | C2 pack, T1.0, nudge 0 | as A2f |
| C4r | `M7-C4/20261214T044544Z` | C2 pack, T1.0, nudge 0 | 0 E3, 1 E5, 2 E2 |
| C4n | `M7-C4/20261214T044604Z` | C2 pack, T1.0, nudge 4.0 | 0-2 e11 dev voices, Open JTalk, CV; 3 E3; 4 E1 |
| C4m | `M7-C4/20261214T072036Z` | C2 pack, T1.0, nudge 4.0 | 0 E4 records, 1-2 e4 dev voices, Open JTalk |
| D3c | `M7-D3/20261214T072846Z` | C2 pack, T1.0, nudge 0 | facts CV: 0 head off, 1 head bias 0, 4 net on |
| D3v | `M7-D3/20261214T072852Z` | C2 pack, T1.0, nudge 0 | facts dev voices: 0 head off, 1 head bias 0, 2 net on |
