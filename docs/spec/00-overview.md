# 00 Overview

## What is being built

A Japanese spoken-dialogue system that listens and speaks at the same time, following the method of
"An LLM Is All You Need" (arXiv:2611.14774).

- **Thinker**: the frozen Qwen3-Omni-30B-A3B text decoder plus about 97.4M trained parameters. Every 80 ms it
  reads one frame of the user's audio and its own previous token and emits one token: a word piece, a pause
  declaration, "take the floor" (SE) or "yield the floor" (SS).
- **Talker**: a Moshi-style model, initialized from LLM-jp-Moshi-v1, that voices the thinker's token stream
  through the Mimi codec.
- **Demo**: a public web page where anyone can talk to it, behind admission control and hard budget caps.

Nothing is fine-tuned from the authors' English weights (their license is undecided). Training data are
synthesized with open models; a small amount of CC0 read speech hardens the audio adapter.

## System at a glance

```mermaid
flowchart LR
    subgraph Browser
      MIC[Microphone 24 kHz] --> WS1[WebSocket]
      WS2[WebSocket] --> SPK[Speaker]
    end
    subgraph CPU
      ADM[Admission + ledger] --- REL[Relay]
    end
    subgraph GPU worker
      ENC[Mimi encoder] --> TH[Thinker<br/>frozen LLM + adapters]
      TH -->|one token per frame| FEED[Ch0 feeder<br/>pause -> PAD]
      FEED --> TK[Talker]
      TK --> DEC[Mimi decoder]
      TH -->|fed token, next frame| TH
    end
    WS1 --> REL --> ENC
    DEC --> REL --> WS2
    Browser -. ticket .-> ADM
```

## Milestones

```mermaid
flowchart LR
    M0[M0 Verification<br/>CPU contract tests first] --> M1[M1 Data pipeline pilot<br/>talker v0]
    M0 --> M1b[M1b Demo stack<br/>on a baseline model]
    M1 --> M2[M2 Thinker stages 1-2<br/>half-duplex]
    M2 --> M3[M3 Stage 3<br/>full duplex]
    M3 --> M4[M4 Stage 4<br/>barge-in, backchannel<br/>talker v1]
    M4 --> M5[M5 Evaluation<br/>baseline comparison]
    M5 --> M6[M6 Switch demo to<br/>paper engine, release]
    M1b --> M6
```

| Milestone | Gate (all must hold) | Days |
|---|---|---|
| M0 | CPU frame-contract tests all match; English demo runs in real time on an H200 (if terms allow); measured values replace the [Inferred] items | 3-4 |
| M1 | Tokens more than 1 frame late <= 1% on real TTS; talker v0 kana CER <= 15% and still improving | 11-15 |
| M1b | 3-minute Japanese conversation with the baseline; a request without a ticket does not start the GPU; failure paths reproduced without a GPU | 6-8 |
| M2 | New ear keeps >= 90% of the original ear's QA agreement; pause within +-1 frame >= 85% | 6-8 |
| M3 | Turn-taking TOR >= 0.95; thinking-pause TOR <= 0.35 | 6-8 |
| M4 | Stops on barge-in >= 0.90 with median stop latency <= 1.0 s; continues after a user backchannel >= 0.50; talker kana CER <= 8% | 6-8 |
| M5 | Content accuracy above LLM-jp-Moshi-v1 on the same evaluator; no breakdown on the recorded subset | 5-6 |
| M6 | 20 consecutive sessions with dropouts <= 2%; the service stops at the cap; frame time p95 <= 68 ms, p99 < 80 ms | 3-5 |

Thresholds are starting values chosen by this project, not values from the paper.

## Key numbers

| Item | Value | Source |
|---|---|---|
| Frame | 80 ms, 12.5 Hz, 1,920 samples at 24 kHz | Paper |
| Added tokens | 17: PAD, EPAD, pause_0..pause_12, SS, SE (IDs from 151676) | Code |
| Trainable parameters (thinker) | 97.4M: audio adapter 75.5M, fusion 8.4M, LoRA 13.4M, token rows 0.07M | Paper |
| Text lead | 3 frames (240 ms) | Paper |
| Japanese token density | 0.58 tokens per mora (official tokenizer, 91 hand-written sentences) | Measured (`docs/reports/M0-07-density.md`) |
| Reference serving | H200 141 GB, peak 112 GB, p90 52.6 ms per frame | Code (authors' measurement) |
| Reference serving, measured | H200 at Modal: peak 127.4 GiB on the device (111.6 GiB allocated), p90 65.4 to 72.3 ms per frame at real-time pace, cold start 159 to 210 s | Measured (`docs/reports/M0-10-english-baseline.md`) |
| Talker candidate D on an H200 | step 14.4 ms at p50 and 14.5 ms at p99 with LoRA merged; peak 16.2 GiB; 129.2 of the device's 139.8 GiB in use next to 112 GiB that stand for the thinker | Measured (`docs/reports/M0-13-talker-keys.md`) |
| Development budget | about $1,860 expected ($1,170 to $2,670), in three tranches | Plan v1.2, recomputed with the measured host of the H200 (`docs/reports/M0-gate.md`) |

## Evidence tags used in the specs

`[Paper]` stated in the paper. `[Code]` read from the authors' inference code (commit a83ed75).
`[Measured]` measured by this project. `[Ext]` an extension chosen by this project.
`[Inferred]` a guess of this project; `docs/reports/M0-gate.md` lists every one with what M0 measured, with the
task that settles it, or with the reason why no task can. `[Hypothesis]` a claim to be tested.

## Glossary

| Term | Meaning |
|---|---|
| Frame / tick | One 80 ms step. Both models run on every frame, including silence |
| label[t] | The token the thinker should emit at frame t (loss target; -100 = ignored) |
| fed[t] | The token fed back as the thinker's input at t+1 and given to the talker at t |
| PAD / EPAD | Silence filler / the marker of the last frame before a word |
| pause_m | Declares that the next group starts m+1 frames later |
| SE / SS | Silence end (take the floor) / silence start (yield the floor) |
| Group | A run of tokens emitted on consecutive frames, followed by one declared gap. Candidates are bunsetsu starts |
| Bunsetsu | A Japanese phrase unit: a content word plus the particles attached to it |
| Mora | The Japanese timing unit (roughly one kana) |
| LEAD | The 3-frame offset between a token and the start of its sound |
| Ear | The audio adapter that lets the frozen LLM read Mimi codes |
| TOR | Take-over rate: the share of cases in which the model takes the turn |
| Kana CER | Character error rate after converting both texts to kana |
| Mouth / head | The served full-duplex thinker / the same thinker without its LoRA, behind its own offline ear, which writes the answers that the mouth delegates (plan v2, stage D) |
| delegate | The token with which the mouth asks the head for an answer: `<tool_call>` (151657), a word piece of its own channel |
| script-start / confirmed | `<tool_response>` (151665) and `</tool_response>` (151666): the head's answer (the script) is fed to the mouth between them, as text between two frames. The mouth reads only a script that ends with confirmed (`docs/decisions/0101-the-script-as-text-between-two-frames.md`) |
