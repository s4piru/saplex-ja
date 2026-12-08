# Model card: saplex-ja

A Japanese full-duplex spoken dialogue model after "An LLM Is All You Need" (arXiv:2611.14774): a thinker that
reads the user's audio and writes one token for every 80 ms frame (speak, pause, yield, take the floor), and a
talker that voices those tokens. It is a research demo. **No human listened to its answers**: every number below
is scored by code or by a second recognizer (issue #51).

| | |
|---|---|
| Name and revision | `saplex-ja`, revision `M4-03/20261208T112843Z` (the page shows both) |
| Thinker | Qwen3-Omni-30B-A3B-Instruct (revision `26291f79`), its weights frozen; trained: an audio adapter for the frames of Mimi, a LoRA, the rows of the tokens that the stream adds and the projection of the two channels, in the stages 1a to 4b of `docs/spec/04-thinker-training.md` (run `M4-03/20261208T103018Z`) |
| Talker | talker v1 (`M4-05/20261207T134237Z`), started from LLM-jp-Moshi-v1 (revision `1b5ccfae`), codec Mimi |
| Language, audio | Japanese; 24 kHz, a frame of 80 ms |
| Weights | not published |
| Code | this repository (Apache-2.0); the authors' inference code as the submodule `third_party/awaken` (Apache-2.0) |

## Training data

| Data | Used for |
|---|---|
| Synthetic dialogues of this project: texts by Qwen3-Omni and Gemma 4, voices by Qwen3-TTS (no recording of a person): 8,952 single turns, 5,077 dialogues, the 675 records of the barge-in set (757 barge-ins), the 2,133 records of the monologue and backchannel set | the thinker's stages 2 to 4b; the user's turns of these records (22,469) are also heard by the ear (stage 1a) |
| The agent's side of the synthetic records, and sentences that cover dates, counters and names in the agent's voice: 19,094 records, 239 hours | the talker |
| Common Voice Japanese 27.0 (CC0), 266,508 clips | the thinker's ear (stage 1a) |
| ReazonSpeech, Reazon Human Interaction Laboratory, subset `medium` (CDLA-Sharing-1.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act), 569,486 utterances | the thinker's ear (stage 1a) |

Stage 1b has no data of its own: 16,000 utterances of the ear's data with the answers that the model writes when
it reads them. ReazonSpeech: Yin, Mori and Fujimoto, "ReazonSpeech: A Free and Massive Corpus for Japanese ASR"
(2023).

## Measured (split `dev` of the synthetic records, the engine offline on an H200; `docs/reports/M4-gate.md`)

| | Target | saplex-ja | LLM-jp-Moshi-v1, same evaluator | The paper, English (other tasks and units) |
|---|---|---|---|---|
| E3 turns taken behind the user's speech | >= 0.95 | 0.978 | 0.928 | 0.997 |
| E3 audible response delay, median | <= 1.0 s | 0.56 s | 1.04 s | 0.44 s |
| E1 turns taken in a thinking pause | <= 0.30 | 0.15 | 0.47 | 0.170 |
| E4 stops when the user speaks into the answer | >= 0.90 | 0.73 | 0.57 | no comparable value |
| E4 stop latency, median | <= 1.0 s | 1.44 s | 0.88 s | 0.75 s (a mean) |
| E5 goes on behind a user's backchannel | >= 0.50 | 0.62 | not measured | 0.24 |
| E8 kana CER of the talker | <= 0.08 | 0.0798 | | |
| Facts stated only in the user's audio, in the answers | | 4 of 28 | | |
| Step of the engine behind its worker, p95 (gate 68 ms) | | 65.6 to 71.8 ms | | |

## Limits

- **It hears the subject of a sentence, seldom its words.** Numbers, names and places that the user says are
  mostly lost (4 of 28 facts; the ear's character error rate on Common Voice is 50.9%, that of the base model's own ear with the same LoRA
  24.1%).
  Answers can be beside the question or wrong.
- It stops 1.4 s after the user starts to speak into its answer, and not always.
- Measured on synthetic speech of the generator it was trained on: no sealed test set, no recorded
  conversations, no listening test, no E7 (content) for this revision. Real microphones, rooms and accents are
  untested.
- The demo lays a room tone of -78 to -63 dBFS under the microphone before the model hears it, as in its
  training. Offline the model answers as often without it (`docs/reports/M6-05-floor.md`).
- It knows the voices of its generator. For another voice the demo helps it to take the floor 0.64 s behind
  the user's turn; it then answers 38 of 40 questions of a synthetic voice, and takes the floor in one of four
  thinking pauses (`docs/reports/M6-06-turns.md`).
- Japanese only, conversations of 3 minutes. Not for advice of any kind, and not a product.
- The demo records and stores no audio.
