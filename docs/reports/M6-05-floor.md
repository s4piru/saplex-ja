# M6-05 Room tone under the served microphone

The engine as it is served (`PaperJaEngine`, pack `M4-03/20261208T112843Z`, H200), offline, 50 questions of the
split `dev` in the voices of the generator, one question per conversation. No human listened.

| Way | Run | Answered | Delay p50 / p90 | Takes the floor inside the question |
|---|---|---|---|---|
| (a) clean clips, digital silence around them, no floor | `M6-05/20261208T172046Z` | 50 / 50 | 0.56 / 0.64 s | 1 |
| (b) the same with the floor of -78 to -63 dBFS | `M6-05/20261208T172103Z` | 50 / 50 | 0.56 / 0.64 s | 2 |
| (c) the records of E3 with their own room tone, no floor | `M4-03/20261208T112957Z` (stored traces, the same 50) | 48 / 50 | 0.56 / 0.72 s | 4 |

- **The hypothesis does not hold.** With digital silence and no floor the engine answers every question, as it
  does with the floor. The missing floor is not why the served engine seldom takes the floor.
- The frame logs agree: SE comes 1 to 3 frames behind the end of the question in (a) and in (b); before the
  question the logit of SE lies 6.1 (a) and 8.3 (b) below that of PAD at the most.
- In conversations of several turns the floor changes nothing either (`docs/reports/M6-06-turns.md`): 5 of 5
  with it, 5 of 5 without, and in another voice 5 of 10 with it, 6 of 10 without.
- The cause that was found is the voice, not the silence (`docs/reports/M6-06-turns.md`).

## What the branch holds

The served profile `configs/serve/profile_ja_live.yaml` with `frontend.floor_bands: [[-78.0, -63.0, 1.0]]`: what
stage 4 trained on and the authors' default. On these numbers it is harmless and not needed
(`docs/decisions/0071-room-tone-under-the-served-microphone.md`). The page's microphone constraints are unchanged.

Later, not done here: training with digital silence and with wider floors, so that the model does not depend on
either.

Cost: $3.35 at list price (two jobs of 50 conversations; they should have been one container).
