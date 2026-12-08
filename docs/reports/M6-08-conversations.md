# M6-08 Conversations of several turns through the served stack

`scripts/check_live.py`, app `saplex-check-live` in the runs workspace, 2026-12-08 19:39 and 19:49 UTC: one H200
container starts the worker as a deployment does (`profile_ja_live.yaml` with its floor, the nudge of decision
0072, `SAPLEX_RECORD=1`, no `SAPLEX_OPEN`), reached over the loopback interface only; stopped when the run ended.
5 questions per conversation, scored from the debug recordings. "Other voice" is Open JTalk, which the model has
not heard. The texts and the recordings: `M6-08-texts.md`. No human listened.

| Level, way | Conv. | Answered, turn 1 to 5 | Inside the question | Delay p50 / p90 | On the subject |
|---|---|---|---|---|---|
| 1 offline, dev voice (M6-06) | 6 | 5/6 4/6 5/6 5/6 6/6 | 4 of 30 | 0.56 to 0.64 s by turn | |
| 1 offline, other voice (M6-06) | 8 | 8/8 7/8 8/8 7/8 8/8 | 0 | 0.96 to 1.12 s by turn | |
| 2 client, dev voice, room noise at -68 dBFS | 6 | 6/6 6/6 6/6 6/6 6/6 | 2 of 30 | 0.48 / 0.96 s | 30 of 30 |
| 2 client, dev voice, digital silence | 3 | 3/3 3/3 3/3 3/3 3/3 | 2 of 15 | 0.48 / 0.88 s | 15 of 15 |
| 2 client, other voice, room noise | 5 | 5/5 5/5 5/5 5/5 5/5 | 0 | 0.96 / 1.12 s | 9 of 25, 4 partly |
| 2 client, other voice, digital silence | 2 | 2/2 2/2 2/2 2/2 2/2 | 0 | 0.96 / 1.20 s | 3 of 10, 3 partly |
| 3 page as served, questions 6 s apart | 4 | 4/4 4/4 4/4 4/4 4/4 | 3 of 20 | 0.48 / 0.64 s | 20 of 20 |
| 3 page without noise suppression | 3 | 3/3 3/3 3/3 3/3 3/3 | 3 of 15 | 0.48 / 1.60 s | 15 of 15 |

- Level 2 is a client of the worker that sends 20 ms mic packets in real time, the next question 1.5 s behind
  the agent's audio or 7 s behind the question (16 conversations). Level 3 is `web/site` unchanged in headless
  Chromium with `--use-fake-device-for-media-stream` and a WAV as the microphone, through a gateway on the
  loopback interface (a ledger in memory, no bot check); the comparison turns `noiseSuppression` off.
- **What the engine heard** (the left channel of the recordings): between two questions -62 to -68 dBFS with
  the room noise, -65 to -76 dBFS with digital silence and through the page (the floor alone), in both page
  modes; the questions peak at -2.5 to -10.5 dBFS. The floor of each conversation is in the worker's line
  `turns:`.
- **The target (0.9 at every turn, p50 <= 1.0 s) is met at levels 2 and 3, with the nudge**, on 3 to 6
  conversations per way. Without the nudge the other voice was answered 12 of 30 times offline.
- What remains: in the dev voices the agent takes the floor inside 10 of 80 questions, and one answer in five
  starts with the pieces of such a turn ("宅宅", "はんです"). In the other voice it answers every question but is on
  its subject in 12 of 35: it seldom hears the words of a voice it does not know. Both need the training of
  `M6-06-turns.md`.
- **Not covered:** a real microphone, a room, loudspeakers, a person. The fake microphone is a clean file, so the
  browser's processing changes nothing here. The owner's session on a closed deployment with `SAPLEX_RECORD=1`
  is that check; `scripts/fetch_recording.py` fetches what the engine heard.
- The relay's line `turns:` ends a turn of the user at 0.5 s of quiet, so it counts more turns than questions
  ("11 of the user" for 5 questions with pauses): a monitor, not this score.

Cost: $3.66 (a pilot of 5 conversations, $0.98; 18 conversations, $2.66).
