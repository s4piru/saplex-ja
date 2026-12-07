# M1 gate review

Written on 2026-12-05 (UTC) by the coding agent; no cloud job ran for it. **Verdict: approved by the coding agent
under the owner's delegation (`docs/decisions/0041-m1-gate-approved.md`); the owner can overturn it.** No human
listened to any set or to the talker (issue #51).

## The four gate conditions (`docs/guide/M1.md`)

| # | Condition | Value | Result | Next step |
|---|---|---|---|---|
| 1 | Tokens more than 1 frame late <= 1% on real TTS timings; rejection rate and advance distribution reported | late: 3 tokens of the pilot set, 1 of the single turns, 2 of the coverage sentences, each 0.0%; rejected after three tries: 2.4%, 1.6% and 19.2% of the utterances; advance on 189 replies: median 0, p90 6, p99 9, at most 15 frames (`M1-06-units.md`, `M1-10-sets.md`, `M1-11-pilot.md`) | pass | none; the 19.2% of the coverage sentences are kept by decision 0038 |
| 2 | All quality gates of spec 03 pass on the pilot set | 2.4% rejected (gate 5%), 0.0% late (gate 1%); the slice gate fails for 3 of 200 user voices above 10% (`M1-11-pilot.md`) | pass with decision 0040 | the nine voices it names are designed again before M2-04, or their records dropped |
| 3 | Talker v0 kana CER <= 15% on held-out pilot data, with the curve still falling | candidate D: 11.2% on 121 turns of 24 dev dialogues after 6,000 steps, 24.3% after 1,000; the records' own audio 0.7% (`M1-14-talker-v0.md`, decision 0002) | pass | talker v1 on the production data (M4-05) |
| 4 | Cost per accepted dialogue measured from the first 100 items | $0.028 a record at list price for the audio of the first 100 (`M1-09-quality.md`); $0.024 billed for an accepted dialogue of the pilot with its text, $0.034 with the two lost text runs (`M1-11-pilot.md`) | pass | the estimate below |

## What M1 made

| | |
|---|---|
| Pilot dialogues | 670 records, 17.5 hours, train / dev / sealed 545 / 28 / 97 |
| Single turns | 4,865 records, 23.8 hours, 4,139 / 163 / 563 |
| Coverage sentences | 12,074 sentences in 1,869 records, 23.5 hours; 94.7% of the kanji targets and 96.6% of the word targets once |
| Talker v0 | D, `M1-14/20261205T163435Z`: step 14.5 ms, 17.9 GB; first sound 3 frames after the first token |
| Billed under the tags of M1 | $93.93 of the planned $185; December so far $98.24 of the cap of $240 |

## Cost estimate from the measured unit costs

| Item | Planned | Measured | Estimate now |
|---|---|---|---|
| M2-04, 12,000 dialogues | $180 | $0.024 an accepted dialogue (text 0.008 on an H200, audio 0.016 on L4s), $0.034 with the loss of M1-11; 70.5% of the scripts become records, 94 s each | $288, or $408 at the loss rate of M1-11. $180 buy about 7,500 dialogues (5,300) |
| A single turn, a coverage sentence | - | $0.005 a record, $0.001 a sentence (M1-10, the audio divided evenly over its ten runs) | the 4,865 single turns of M1-10 cost $23 |
| M4-05, talker v1 | $80 | D: $7.02 for 6,500 steps, 4.2 passes over 53 hours; an evaluation $1.2 to $1.5 | about $50 a candidate for the same passes over 366 hours |
| M2-05, M2-06, M2-07 | $50, $40, $10 | nothing yet | unchanged |

The expected total of spec 08 rises by $130 to about $1,990 ((288 - 180) x 1.2, all of it in tranche 2, about
$930). This is the estimate and authorizes nothing: the planned amount of M2-04 stays $180 and only the owner
raises it, so M2-04 makes what $180 buy unless the owner decides otherwise.

## Carried into M2

| Point | Where it is settled |
|---|---|
| D's step of 14.5 ms misses the frame budget of the gate of M6; A has 7.2 ms and 25.5% kana CER (R15) | M2-07 measures D with the thinker; M4-05 trains A on the production data |
| The kit trained the talker's weights in bf16; fixed in M1-14 | the thinker's trainer (M2-03) uses the same loop and must hold its trained weights in float32 |
| Splits by voice are 157 / 10 / 33 voices, not 180 / 10 / 10 (decision 0039) | kept; the dev sets are small (28 dialogues) until M2-04 |
| Kana-direct error not measured (decision 0035); MFA and a frequency list not used | issues #74, #65, #81, the owner's |
| M2-04 does not fit under the cap in December (98.24 + 180 > 240) | it starts in a month in which it fits; M2-05 to M2-07 ($100) fit now |
| Tranche 2 | open for M2-04 with this approval (`CLAUDE.md`, "Money"), within the planned amounts and the cap |
