# saplex-ja

A Japanese full-duplex spoken dialogue model after "An LLM Is All You Need" (arXiv:2611.14774). A frozen
Qwen3-Omni-30B-A3B-Instruct thinker hears the user and writes one token for every 80 ms frame: it speaks, pauses,
yields or takes the floor by itself. A talker started from LLM-jp-Moshi-v1 voices those tokens with the Mimi codec,
3 frames later. It is a research demo and not a product. **No human listened to its answers**: every number below is
scored by code or by a second recognizer (issue #51).

| | |
|---|---|
| Mouth | the C2 pack `M7-C2/20261214T000634Z`, sampled at temperature 1.0 while the agent is silent, without the nudge (decision 0160) |
| Ear | a streaming student of Qwen3-Omni's own audio encoder, after D2 (arXiv:2610.17124, Stage I), in the place of the paper's Mimi-code adapter |
| Head (smart mode) | the D3 head `M7-D3/20261214T062358Z`, behind a switch: the same thinker without the mouth's LoRA writes the answers that the mouth delegates, and the mouth says them (the idea after KAME, arXiv:2510.02327); bias 0, safety net off (decision 0162) |
| Language, audio | Japanese only; mono 24 kHz, a frame of 80 ms; a session of at most 180 s |
| Code | https://github.com/s4piru/saplex-ja (Apache-2.0), with the authors' inference code as the submodule `third_party/awaken` (Apache-2.0) |

## Files

The files keep their paths below the volume `saplex-runs` (mounted at `/runs`), so that this repository's commands and
`configs/serve/profile_ja_live.yaml`, which pins each file's MD5, read them unchanged.

| File | Content |
|---|---|
| `M7-C2/20261214T000634Z/checkpoints/thinker/model.pt` (1.46 GB) | the thinker's trained parts: the streaming ear, the LoRA, the rows of the timing tokens, the projection of the two channels |
| `M7-C2/20261214T000634Z/checkpoints/thinker/persona_ja.txt` | the system message of the thinker |
| `M7-C2/20261214T000634Z/checkpoints/talker/model.safetensors` (93 MB) | the talker's trained parts |
| `M7-C2/20261214T000634Z/data/` `talker_ja.yaml`, `vp_codes_ja.npy`, `vp_text_ja.npy`, `talker_canon_ja.json` | the talker's configuration, its voice prompt (codes and text) and the table of its canonicalizer |
| `M7-D3/20261214T062358Z/pack.pt` (1.46 GB) | the head pack: the thinker's trained parts with the head LoRA in the place of the mouth's |

The frozen bases are not here: Qwen3-Omni-30B-A3B-Instruct, LLM-jp-Moshi-v1 and Mimi come from their own repositories.
`model.pt` and `pack.pt` are PyTorch pickles, which can run code when they are loaded: load them only through this
repository's code and only from this repository.

## How to run

README.md of the code repository, "Run the released model": one H200 on Modal, three commands (fetch the base models,
pull these files, talk to the model with a WAV file).

## Training data

| Data | Terms | What it trained |
|---|---|---|
| Synthetic conversations of this project: texts by Qwen3-Omni-30B-A3B-Instruct and Gemma 4 31B, speech by Qwen3-TTS (one designed agent voice, 200 designed user voices), checked and aligned by Qwen3-ASR and Qwen3-ForcedAligner | made here with Apache-2.0 models | the thinker's LoRA, token rows and channel projection in every stage; the head LoRA; the talker (the agent's side and coverage sentences, 239 h) |
| Common Voice Japanese 27.0, Mozilla | CC0 | the user's side of the single turns of stages 2 and 3a; the user's side of records of stage C (1,962 records, 27.02 h; 884 of its 5,404 user voices) and of the head LoRA |
| ReazonSpeech `medium`, Reazon Human Interaction Laboratory | CDLA-Sharing-1.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act | the ear in stages 1a and 1b (read speech: windows, and recorded questions in 1b); the user's side of the single turns of stages 2 and 3a; the head LoRA's sets draw on the stage 2 records too |
| J-CHAT, Nakata et al. (arXiv:2407.15828) | CC BY-NC 4.0, for the purposes of Article 30-4 of the Japanese Copyright Act | the streaming ear's distillation (400 h of windows) and the ear's windows in stages 1a and 1b; the user's side of records of stage C, among them 2,655 one-voice dialogues (22.69 h; 4,363 of its 5,404 user voices), which the head LoRA's training also read in stage 4b's folders |
| Qwen3-Omni-30B-A3B-Instruct, the Qwen team | Apache-2.0 | the frozen base of the thinker and the head; the teacher of the ear |
| LLM-jp-Moshi-v1, LLM-jp | Apache-2.0 | the start of the talker |
| Mimi, Kyutai | CC BY 4.0 | the codec of the talker (not trained) |

The thinker files (`model.pt`, `pack.pt`) were trained in sequence, each stage on the one before, so every dataset
of this table influenced them; the talker file (`model.safetensors`) was trained only on this project's synthetic
speech, from LLM-jp-Moshi-v1. Real voices never trained the talker (decision 0085): its voice is the one designed
synthetic voice. Basis Conversations 1500 was tried and dropped (decision 0151) and Emilia was never used: neither
is in this release. No audio of any dataset is re-hosted.

**Licence:** Apache-2.0, as far as the authors' own rights go. The code may be used commercially without limits. For
the weights, look at the list of training data used above and, in the end, use them at your own responsibility.
Some of that data has non-commercial or purpose-limited terms. The authors are not lawyers.

## Measured

Gate 4 of this release (`docs/reports/M7-release-gate.md`; sealed sets read once; head off = fast mode, head on =
smart mode):

| Measure (set) | Head off | Head on |
|---|---|---|
| E11 turns answered, lowest turn; reply p50 (sealed designed voices) | 0.925; 0.72 s | 0.925; 0.72 s |
| E11 answered (sealed Common Voice, with the measurement items) | 172/200 0.860 | 181/200 0.905 |
| E3 turns taken behind the user (logged; head on: dev) | 0.971 | 0.983 |
| E1 taken inside a thinking pause, bar <= 0.30 (logged; head on: dev) | 0.35 | 0.35 |
| E4 stopped when the user speaks in, median stop (sealed designed voices) | 0.817, 0.96 s | 0.750, 1.36 s |
| E5 talks on through a user's backchannel (logged; head on: dev) | 0.65 | 0.75 |
| Facts said only in the user's audio, right (sealed Common Voice; native mode 35/45) | 12/45 | 24/45 |
| Copy errors on numbers and names (head on) | | 6/30 = 0.200 |
| The mouth's step p99 with the head running, frame of 80 ms | | 57.0, 55.1, 55.9, 54.6 ms |

fdb-ja, this project's Japanese full-duplex benchmark (150 items of each kind, 20 designed voices, scored by code;
`docs/reports/M7-fdb-ja.md`; shares in %, latencies median s):

| System | Turn taken | Turn latency | Taken inside a pause (lower better) | Stopped in 2 s | Kept through a backchannel | QA right | multi_qa right |
|---|---|---|---|---|---|---|---|
| saplex-ja, head on | 100.0 | 0.79 | 40.0 | 86.2 | 44.4 | 33.3 | 17.0 |
| saplex-ja, head off | 100.0 | 0.77 | 25.3 | 88.0 | 41.4 | 32.7 | 18.0 |
| llm-jp-moshi-v1 | 88.7 | 1.95 | 0.0 | 57.3 | 75.0 | 0.7 | 1.0 |

## Limits

- **Kanji readings:** the talker's kana CER is 7.98% on dialogue turns but 26.2% on sentences of dates, counters and
  names (`docs/reports/M4-05-talker-v1.md`); numbers and names are misread most.
- **Robotic voice:** one designed synthetic voice; naturalness was never measured.
- **Stops on a mere backchannel:** it talks on through one in 44.4% (head on) and 41.4% (head off) of fdb-ja items.
- **Starts inside the user's pause:** E1 0.35 against the bar 0.30; fdb-ja 40.0% (head on) and 25.3% (head off).
- **Smart mode copies wrongly:** 6 of 30 scripts with a number or a name; facts are often wrong in both modes.
- **Late or missing stops:** E4 below its bar 0.90 in every set; with the head it stops later after a delegation.
- Japanese only. A research demo: not for advice of any kind, not a product.
