# M7-A7 Gate 1: is the head worth it? Yes

Plan A7: go on to the head (stage D) only if the native-mode thinker beats the mouth on numbers, times and names
on the real-speech part of fact test v2, in a paired test. Decision 0082.

Same items for both, `dev` sets only. Native mode: the frozen thinker with its own ear, no LoRA, the persona as
the system message (`scripts/native_facts.py`, run `M7-A7/20261209T070833Z`). Mouth: the served engine with the
nudge (run `M7-A2/20261209T071122Z`). Right = the reply to the checked turn holds an accepted answer
(`saplex.eval.sets.right`). McNemar, exact, two-sided.

| Set | Type | Native mode | Mouth | Only native / only mouth | p |
|---|---|---|---|---|---|
| `facts-common-voice-dev` (real speech) | number | 21/25 | 0/25 | 21 / 0 | 1e-6 |
| | time | 8/10 | 0/10 | 8 / 0 | 0.008 |
| | name | 13/25 | 0/25 | 13 / 0 | 0.0002 |
| | all | 42/60 | 0/60 | 42 / 0 | 5e-13 |
| `facts-dev-voices` (designed voices) | number | 28/30 | 4/30 | 24 / 0 | 1e-7 |
| | time | 29/30 | 3/30 | 26 / 0 | 3e-8 |
| | name | 29/30 | 4/30 | 25 / 0 | 6e-8 |
| | topic | 24/30 | 1/30 | 23 / 0 | 2e-7 |
| | all | 110/120 | 12/120 | 98 / 0 | 6e-30 |

- Native mode on real speech by distance: same turn 25/30, next turn 17/30. Its CER on `cer-common-voice-dev` is
  12.9% (200 clips).
- The mouth answers the turns (268 of 279 clips in designed voices) but on the persona, not on the content.
- The real-speech items were rebuilt once before this run (pull request #191): number items need a counter and
  accept the bare numeral, name items are persons and places, and the question names its subject. On the first
  version native mode had 30/60. Names in real speech stay the hardest (13/25): several failures are spellings of
  a proper name that differ from the sentence's.
- No human listened. Sealed sets were not read.

Consequences: stage D stays in the plan; M7-A6 (the head beside the mouth on one GPU) is needed and starts; the
fact accuracy of native mode (0.70 on real speech, 0.92 in designed voices) is what the head can reach at best
with this thinker.
