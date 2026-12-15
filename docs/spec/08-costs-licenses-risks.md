# 08 Costs, licenses, risks, human checkpoints

## Spending tranches (expected case, 20% contingency included)

| Tranche | Scope | Allowance |
|---|---|---|
| 1 | M0 to M2: verification, pilot data, talker v0, stages 1 and 2, baseline demo stack | about $470 |
| 2 | Production data, first run of stages 3 and 4, talker v1, one evaluation pass | about $800 |
| 3 | Second full training run, re-evaluation, switch-over tests | about $590 |

Total about $1,860 expected ($1,170 to $2,670). GPU hours are projections from the paper, not measurements.
The gate review of M1 puts the expected total at about $1,990 and tranche 2 at about $930: 12,000 dialogues cost
$288 at the measured $0.024 an accepted dialogue, where $180 are planned (`docs/reports/M1-gate.md`).
Hourly prices used (GPU + CPU + memory, no region): H200 $6.39 (8 cores, 128 GiB), B200 $8.89, A100-80 $3.58,
H100 $5.18, RTX PRO 6000 $4.28, L40S $2.44, L4 $1.06, A10 $1.31 (on the host of the L4, 4 cores and 16 GiB;
M1b-02 measured the baseline on both, `docs/reports/M1b-02-baseline.md`).
Each is 3600 times the per-second unit prices of `locks/prices.json` summed over the host (one GPU with the cores
and memory given in `design-plan.md` section 10.2), rounded to the cent.

The host of the H200 is measured (`docs/reports/M0-10-english-baseline.md`): 8 cores and 128 GiB, $6.39 an hour.
Loading the thinker holds 119.5 to 120.2 GiB of host memory at its peak, 54.9 to 55.6 GiB of it anonymous, and
keeps about 8 cores busy; a host with less memory was not tried. A job that loads the thinker alone with
`from_pretrained` had a resident set of 119.9 GiB at its peak (`docs/reports/M0-12-japanese.md`). An H200 job
that does not load the thinker (the talker alone, M0-13) runs on 8 cores and 64 GiB, $5.88 an hour. With 192 GiB,
which no measured load needs, an H200 costs $6.90.

The totals were recomputed in the gate review of M0 (`docs/reports/M0-gate.md`, "Cost model") with the measured
host of the H200 and with the A10 for the 20 hours of the baseline demo
(`docs/decisions/0014-baseline-demo-gpu.md`). Before, with an H200 at $5.88 and those hours on the L4, they were
about $1,830 expected ($1,140 to $2,630) in tranches of about $460, $790 and $580: the 32 to 57 H200 hours of
the plan cost $16 to $29 more, the 20 hours on the A10 $5 more, and the contingency of 20% is added to both. The
cold start is no input of these totals; it prices a visit of the demo (spec 07, "Cost model"). The planned
amounts of the tasks (`tasks/tasks.json`) did not change with the recomputation: a task still stops at its own.
The recomputed tranche figures are the estimate of the cost model and no permission to spend: work in tranche 1
stops at the earlier about $460 (`docs/decisions/0025-m0-gate-approved.md`), and the owner sets the amounts of
tranches 2 and 3 when approving the gate before each.

## Licenses (recheck on the model card of the revision actually used)

| Asset | Terms | Use here |
|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct | Apache-2.0 | frozen base, reply generation, teacher |
| Mimi | weights CC-BY 4.0 | codec |
| Authors' inference code | Apache-2.0 | vendored read-only, small patches |
| Authors' English weights and voice prompt | license undecided; research is the stated intended use | private verification in M0 only, if no term rules it out; never an initialization, never redistributed |
| LLM-jp-Moshi-v1 | Apache-2.0 | talker initialization, baseline engine |
| Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner | Apache-2.0 | data generation and checks |
| Gemma 4 | Apache-2.0 | user simulator, judges |
| Common Voice Japanese 27.0 | CC0; no speaker identification, no re-hosting | M0-12 probe, stage 1a real speech and, by plan v2, the held-out evaluation sets of task A1 (the speakers of `dev.tsv` and `test.tsv`, `saplex.cloud.real_sets`) and (A3) clips of speakers outside `test.tsv` and `dev.tsv` as user turns of training records (audio on the private volume only); the repository keeps clip names, sentence ids, hashes and durations only (`docs/decisions/0010-common-voice-clips.md`) |
| ReazonSpeech (the subset `medium`, about 1,000 hours; more only as the owner's rule of 2026-12-07 allows) | CDLA-Sharing-1.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act; the owner accepted the terms on Hugging Face and confirmed the use on 2026-12-07 | non-commercial research: real speech for stage 1a (the ear) and, by plan v2 (A3), clips as user turns of training records (`configs/rights.jsonl`, `reazonspeech-v2-medium`); only what a run needs is downloaded, inside Modal functions with the owner's token, from the copy `litagin/reazon-speech-v2-clone` on Hugging Face (same data and terms; the owner allowed it on 2026-12-07 because the server of the corpus did not answer); training has read every archive of `medium`, so task A1 builds no ReazonSpeech evaluation set until the owner allows archives beyond it (`docs/decisions/0075-no-reazonspeech-evaluation-set.md`); never hosted again, no audio in the repository. A release names "ReazonSpeech, Reazon Human Interaction Laboratory, CDLA-Sharing-1.0" and cites Yin, Mori and Fujimoto, "ReazonSpeech: A Free and Massive Corpus for Japanese ASR" (2023) |
| J-CHAT (`sarulab-speech/J-CHAT`) | CC BY-NC 4.0, to be used for the purposes of Article 30-4 of the Japanese Copyright Act; the owner approved the use under these terms on 2026-12-08 (`docs/plans/plan-v2.md`) | non-commercial research: real speech for the ear and the user's side (plan v2, stages A to C); shows held out for evaluation never enter training; downloaded inside Modal functions only, never hosted again, no audio in the repository; the demo stays non-commercial |
| Basis Conversations 1500 (`basis-ai/basis-conversations-1500`) | gated, `basis-data-license-1.0`; the owner accepted the license on 2026-12-09 (access on Hugging Face is granted by the dataset's authors) | only the Japanese part (plan v2, task A9): downloaded inside Modal functions to the private volume, never hosted again, no audio, transcript or speaker field in the repository; speakers get opaque labels and are never identified, contacted or imitated; its records (`configs/rights.jsonl`, `basis-conversations-1500-ja`) never train the talker, because the agent's channel is a real person's voice (`talker: false`; `scripts/train_talker.py::prepare` refuses them); 6 of the 51 conversations are held out for evaluation |
| Emilia, Emilia-YODAS | clause 6 of the access terms binds the user's employer | never used |
| Haru-4B, KABURI-TTS | Apache-2.0 (code and weights) | optional baseline; optional overlap data |
| M3-DuplexBench code | LICENCE.pdf unread | not used until confirmed |

This project's authors are not lawyers. The human confirms every license before a public release.

## Top risks

| # | Risk | First signal | Response |
|---|---|---|---|
| R1 | Stream format misread (training code unpublished) | M0-02..05 replay tests, M0-11 diagnosis | fix the convention; stay self-consistent. After M0: the grammar is the authors' (I12, and the six sessions of the released model are legal for `replay`); the conventions of spec 02 hold in their streams except three that are not copied (`docs/decisions/0023-timing-not-copied.md`); a gap above 13 frames was not seen (`0022-long-gap-default.md`); the round trip of the plan's P0-5 gave 41.2% where about 90% was expected, and it measures their talker and the aligner, not the format (`docs/reports/M0-11-format.md`). Next signals: late tokens on real TTS (M1-06), the frames from the first token of a turn to its first sound on talker v0 (M1-14) |
| R2 | Pause prediction is harder in Japanese | stage 2 +-1 accuracy | more stage 2 data; talker jitter training |
| R3 | Talker misreads kanji | talker v0 kana CER and listening | coverage sentences; longer lead; canonicalizer |
| R4 | Ear trained on synthetic speech degrades on real microphones | stage 1a CER on Common Voice; the original ear has 15.89% on the 193 reference clips, with an interval of 11.9% to 20.6% (`docs/reports/M0-12-japanese.md`, `docs/decisions/0017-clips-too-short-for-their-sentence.md`) | more real speech; noise augmentation |
| R5 | Memory and cold start make the demo expensive | measured in M0-10: 127.4 of 140.4 GiB on the GPU, a host of 128 GiB, a cold start of 159 to 210 s, $1.01 per isolated visit | opening hours; reduction experiments; keep the baseline demo |
| R10 | Version mismatch of dependencies (LLM-jp-Moshi-v1 asks for `moshi<=0.2.2`, the project pins 0.2.13; transformers 5.x) | M1b-02: the baseline on a GPU; M0-13: every key of the talker accounted for | pin versions; key mapping table. Closed for the baseline of the demo stack (`docs/decisions/0013-baseline-moshi-version.md`): it loads and answers under 0.2.13, the owner understood both replies, and a recognizer writes the model's text back from the audio (`docs/reports/M1b-02-baseline.md`). M3-04 compared the two versions on 30 items and reports the baseline under 0.2.13 (`docs/decisions/0052-baseline-scores-under-moshi-0.2.13.md`) |
| R11 | Cost attacks on the demo | ledger jump; a start without a ticket | proxy auth, relay, layered limits |
| R13 | Effort overrun | M1 takes more than 6 weeks | ship M1b, then the M2 half-duplex demo |
| R15 | Our engine with talker candidate D misses the frame time of M6 or does not fit the H200 | M0-10 and M0-13: the authors' engine has a p95 of 67.5 to 73.4 ms at real-time pace (gate: 68 ms); with D's step of 14.5 ms in the place of their talker's 7.4 to 7.6 ms the derived p95 is 74.5 to 80.2 ms; D with the Japanese persona needs 128.3 of 150.1 GB by the accounting of M0-10 | M2-07 measures our engine (`docs/decisions/0018-frame-time-gate.md`, `0019-talker-d-memory.md`); then a shorter persona, the prefill in chunks of tokens, or the best of candidates A to C |

## Human checkpoints (only the owner; handed over as `docs/guide/AUTOPILOT.md` says)

1. Before M0-09: provider account, tokens, workspace budgets; confirm the terms of every model to download.
2. M0-10, M1-03, M1-14, M2-08 and every gate review: listening. M0-10 is closed: the owner decided not to listen,
   and a recognizer stands in (`docs/reports/M0-10-english-baseline.md`).
3. Before each tranche: approve the gate review and the planned spend.
4. Before any public deployment (M1b-05, M1b-08, M6-01, M6-04): approve the page text, limits and the model named on it.
5. Any recording of volunteers: written consent with scope (training, evaluation, public playback).
6. Decisions left open in `design-plan.md` section 15 (agent name and voice, monthly cap, region). The weights are
   released on Hugging Face under Apache-2.0 with the owner's notice (decision 0174).
