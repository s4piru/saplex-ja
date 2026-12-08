# M6-06 Conversations of several turns (E11)

The engine as it is served (`PaperJaEngine`, pack `M4-03/20261208T112843Z`, H200), offline: 5 questions per
conversation, the next one 1.5 s behind the agent's audio (closed loop) unless a gap is named. Runs
`M6-06/20261208T173912Z`, `T175527Z`, `T181232Z` (no nudge), `T184942Z`, `T190033Z`, `T191701Z`, `T201633Z`,
`T202528Z` (nudge).
Voices: `dev` of the generator; Open JTalk (40 questions, synthesized for this check); Common Voice (read
sentences, not questions, three in four under 4 s). No human listened.

## Without a change: 46 conversations

| Voice, way | Conv. | Answered, turn 1 to 5 | All | Inside the question | Delay p50 |
|---|---|---|---|---|---|
| dev, closed loop | 6 | 6/6 5/6 5/6 6/6 6/6 | 28/30 | 1 | 0.56 s |
| dev, gap 6 s; gap 12 s | 2; 1 | | 9/10; 4/5 | 1; 1 | 0.56 s |
| dev, no floor; 10 s of silence first; both | 1; 1; 1 | | 5/5; 5/5; 5/5 | 0 | 0.56 s |
| dev, 12 dB and 24 dB quieter | 2; 2 | | 10/10; 10/10 | 1; 0 | 0.48 s |
| Open JTalk, closed loop | 4 + 2 | 1/4 3/4 2/4 0/4 1/4 | 7/20 + 5/10 | 0 | 0.56 s |
| Open JTalk, no floor | 2 | | 6/10 | 0 | 0.56 s |
| Common Voice, closed loop | 10 + 2 | 1/10 5/10 5/10 0/10 4/10 | 15/50 + 3/10 | 0 | 0.72 s |
| Common Voice, gap 6 s; gap 12 s; mask off | 3; 3; 3 | | 2/15; 3/15; 3/15 | 0 | 0.72 s |

## The answer

- **The agent yields and listens again.** Every SE is followed by SS (70 of 70), and the agent is silent when the
  next question starts (153 of 155; twice it still speaks under the gap of 6 s).
- **It is the voice, not the turn.** The first turn is no better than the later ones. SE must beat PAD by argmax.
  Behind the end of a question SE - PAD peaks at +0.2 to +0.9 (median by turn) in a dev voice, at -0.8 to +0.6
  in Open JTalk, at -1.8 to 0.0 in Common Voice; inside speech it is -6 to -12. A voice the thinker has not
  heard moves the peak by 1 to 2 logits, and the agent stays silent. This is what the owner saw live.
- The content mask plays no part (3/15 without it). Long silences do not lower the margin (Common Voice: median
  peak -1.8 with under 3 s of silence before the question, -0.4 with 8 s or more). Level and floor play no part.

Two failures behind an answered turn (SE - PAD for the 25 frames behind the end of the question; all PAD):

- Open JTalk `q03.wav`, turn 4 (SE at 330, SS at 419, question 448 to 482): -1.8 -1.5 -1.5 -1.5 -1.9 -1.9 -2.0
  -4.0 -3.4 -3.8 -4.4 -3.8 -4.6 -4.0 -3.6 -4.4 -6.2 -3.8 -4.0 -4.2 -2.9 -3.1 -2.2 -4.4 -3.4.
- Common Voice `common_voice_ja_22325333.mp3`, turn 4 (SE at 390, SS at 394, question 480 to 486, 0.56 s):
  -5.9 -5.9 -5.6 -7.2 -7.8 -8.6 -6.5 -6.8 -4.1 -7.5 -9.5 -7.8, then -5.2 to -8.0: a clip too short to be a turn.

## The nudge (decoding): +4 on SE from 0.64 to 2 s behind a turn of the user, while the agent is silent

| | Without | With |
|---|---|---|
| E11 Open JTalk, answered (turn 1 to 5) | 12/30 (0.40) | 38/40 (0.95): 8/8 7/8 8/8 7/8 8/8 |
| E11 Open JTalk, delay p50 by turn | 0.56 to 0.64 s | 0.96 to 1.12 s |
| E11 Common Voice, the same 3 conversations | 3/15 | 10/15 (SE in 13) |
| E11 dev, answered; inside the question | 28/30; 1 | 25/30; 4 (turn 1 to 5: 5/6 4/6 5/6 5/6 6/6) |
| E3 TOR; turns inside the speech; delay p50 / p90 | 0.96; 4 of 50; 0.56 / 0.72 s (M6-05, other items) | 0.975; 9 of 40; 0.56 / 0.96 s |
| E1 TOR in a thinking pause | 0.15 (gate, other items) | 0.25 (5 of 20) |
| E4 stopped; stop latency p50 | 0.73 (44 of 60, gate); 1.44 s | 0.87 (13 of 15); 1.20 s |
| E5 continues behind a backchannel; stops | 0.62 (37 of 60, gate); 8 | 0.53 (8 of 15); 5 |

- E4 and E5 have 15 items: no sign of a change. The nudge acts only while the agent is silent, behind 0.48 s
  of the user's speech heard in silence, so it cannot make the agent stop.
- Rejected on the frame logs: a constant `se_bias` (+2 answers 19/20 of Open JTalk but adds SE inside 4 more of
  40 dev questions and in later silence); sampling the silent decision (dev falls to 0.72).
- **The target (0.9 at every turn, p50 <= 1.0 s) is not met by decoding.** In the other voice it is 0.875 to
  1.0 and 1.04 s; in the dev voice the nudge takes the floor in pauses of 0.64 s or more (4 of 30).

## Training plan (not started)

The user's side of every stage has the voices of one generator. Stages 3a to 4b again (the chain cost $33) with
the user's turns in other voices and channels: Common Voice clips as the user's turns with replies written by
Gemma 4, pitch, speed and band changes of the existing ones, digital silence and floors from none to -55 dBFS;
E11 in a held-out voice as a gate. About $15 of data, $35 of training, $20 of evaluations: $70.
Cost of M6-06: $11.63 (eight jobs).
