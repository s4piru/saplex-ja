# M1-04 Voices and backchannel bank

Qwen3-TTS on one L4, heard by Qwen3-ASR and the forced aligner (the gates of `docs/reports/M1-03-tts.md`: kana
CER at most 0.10 for the agent and 0.20 for a user). The texts are the first 50 kept replies and the first 50 user
utterances of text generation run `M1-02/20261204T095217Z`. Decision:
`docs/decisions/0030-agent-voice-and-backchannel-bank.md`. No human listened. The clips:
`modal volume get saplex-runs M1-04/20261204T111537Z/ <folder>`.

## The agent's voice

Smoke run `20261204T110251Z`: five seeds for the reference clip, 20 replies and 20 backchannels each.

| Candidate (seed) | Replies that pass | Morae a second | Longest tail s | Backchannels that pass |
|---|---|---|---|---|
| a000 (0) | 100% | 6.90 | 0.32 | 85% |
| a001 (1) | 100% | 7.95 | 0.80 | 80% |
| a002 (2) | 100% | 8.26 | 0.40 | 85% |
| a003 (3) | 100% | 8.39 | 0.40 | 80% |
| a004 (4) | 100% | 7.54 | 0.72 | 85% |

No seed is inside 7.0 to 7.5 morae a second with every tail at most 0.5 s. `a000` is kept.

## Results

Run `20261204T111537Z`: 1,281 clips in 124 batches, 4,627 s of synthesis and 488 s of recognition.

| What the run leaves | |
|---|---|
| The agent | `a000`: 50 replies, 47 pass (94.0%), 6.97 morae a second, longest tail 0.48 s |
| User voices designed | 230 |
| Reference heard as written | 225 |
| Of these inside 6.5 to 9.5 morae a second | 201 |
| User voices registered (`configs/voices.jsonl`, with the agent) | 200 |
| User utterances, one each for the first 50 voices; of the 39 registered | 38 pass (97.4%) |
| Agent backchannels that pass (20 items, 10 clips each) | 167 of 200 (83.5%) |
| User backchannels that pass (15 items, the 39 registered voices) | 424 of 585 (72.5%) |

`configs/backchannels.json` holds the clips that pass:

| Role | Items with clips | Clips an item | Items the recognizer did not hear as written |
|---|---|---|---|
| Agent | 17 of 20 | 10 (ええ: 7) | ああ, おお, ええええ: no clip |
| User | 14 of 15 | 20 to 39 | ほんと: no clip; ああ: 1; ふうん: 2 |

The code that places backchannels takes an item only if it has clips. Whether the short vowels failed in the
engine or in the recognizer is not known.

## Cost

$1.71 billed under the tag `M1-04` (the smoke run $0.21, the run $1.50 at list price); the month stands at $7.85.
