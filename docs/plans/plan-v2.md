# saplex-ja Plan v2: robustness to voices, the ear, and the head

Owner: Saki (s4piru). Written 2026-12-08. The owner keeps the same plan in Japanese ("saplex-ja 改善計画 v2").
This plan replaces the "Plan for after M6" and the retraining plan in `docs/reports/M6-06-turns.md`.

## 0. How to run this plan

**Work on your own judgment and keep moving.** The durations in this plan are rough guides, not deadlines: ignore
them. When a task is done, start the next one. Run independent tasks in parallel. Do not wait for the owner except
for the items listed under "Owner only" below, and never let one of those block other work.

**Budget.** Set by the owner on 2026-12-10: the plan's own total of $800 is lifted; the one cap is **$2,000 for the
month's total in the Modal runs workspace**, this plan and all other work together (the public demo's serving cost
is separate: $100 a month since 2026-12-14, the ledger's month cap `SAPLEX_MONTH_CENTS=10000`; the day cap stays the
gateway's default, 60 GPU-minutes of the worker's host). The stage estimates in section 9 are a guide: move money between stages as the
results call for. Before each job, estimate its cost; after it, record the billed cost in `docs/reports/costs.md`.
Stop and ask the owner only when the month's total would pass $2,000, which is also the workspace's limit
(then say how much you need). Keep jobs lean: load the engine once per container and run every conversation of a
task in it; pilot with a small set before scaling up; do on CPU everything that does not load the engine; stop
every temporary app when its run ends.

**Decide and go on** (the owner, 2026-12-10; where this differs from earlier text of this plan, this wins). Do not
wait for the owner: decide, go ahead with the recommendation, and state each decision in the progress message
(what, why, how to undo). A task's amount (a ceiling or cap anywhere below) is a guide: go past it when the results
call for it, as long as the month's total stays within $2,000 with room for the rest of the plan by the lead's
forecast, recorded in `docs/reports/costs.md`. Where this plan says "the owner decides" or "nothing passes", the
lead decides with a Fable helper, records it in `docs/decisions` and goes on; the owner can revert. Standing rules:
no rule-based decoding fixes; Opus 5.5 with the effort matched to the task as `CLAUDE.md` says (never below medium),
Fable for hard judgments, never Sonnet or Haiku.

**Decide these yourself** (record each in the task's report, and in `docs/decisions` when it departs from the
paper): gates 1 and 2; recipes, data mixes and hyperparameters; the fallbacks listed under each task; whether to
go to 16,000 h of J-CHAT; the GPU layout for experiments; whether to drop the nudge (C4); whether to mix the Basis
records into 4b (C1); how to split work into PRs.

**Owner only** (report what you need and carry on with everything else):

- accepting the terms of a dataset (Basis Conversations 1500; J-CHAT is already approved, see below);
- recordings of her own voice (optional) and an OpenAI API key for M3-DuplexBench (optional);
- the text of the public page (until she rewrites it at the redesign, the lead's shortest drafts stand where she
  gave no wording);
- anything public: deploying or publishing the release (there is one, after stage D), and the demo's GPU layout;
- the $2,000 cap and provider budgets; licenses and terms not already approved; recordings of real people (her own
  hands-on check); secrets and payments; repository settings.

**Process.**

- A new milestone file with one issue per task (A1 to E1). Branches and PRs; merge your own PR into main once CI
  is green and its report is in the PR (nothing deploys from main by itself; the owner can revert). Stack
  branches when needed.
- A report per task in `docs/reports/` with every run ID and its billed cost; a decision in `docs/decisions` for
  every departure from the paper; the design in `docs/spec`. Keep the Notion track in Japanese and the repo in
  English.
- Never deploy the public demo, and never touch the Modal app or profile `saplex-demo`. Use temporary servers in
  the runs workspace (for example `modal serve` of the app under another name).
- Report to the owner at the end of each stage and at each gate, and whenever a result changes the direction of
  the plan. Otherwise keep going.

**Data and licenses.**

- J-CHAT: approved by the owner on 2026-12-08 under its terms (CC BY-NC 4.0, use for the purposes of Article
  30-4 of the Japanese Copyright Act). Record this in spec 08 and keep the demo non-commercial.
- Basis Conversations 1500: gated, custom license (`basis-data-license-1.0`). Use it only after the owner has
  accepted it (A9). Never identify, contact or imitate a speaker.
- Never use Emilia or Emilia-YODAS from the amphion repository: clause 6 of its access terms binds the user's
  employer. YODAS2 (`espnet/yodas2`, CC BY 3.0, not gated) could stand in later; it is not in this plan.
- Never re-host a dataset, never commit audio, and keep the owner's recordings local.
- Recordings in the volume `saplex-debug` of the runs workspace are not pruned there: delete each one 14 days
  after it was made.

## 1. What we know

- **The engine seldom takes the floor in voices it has not heard** (M6-06). Every user voice in training comes
  from one generator: Qwen3-TTS, 200 designed voices (157 train, 10 dev, 33 sealed). In another voice, SE loses to
  PAD by 1 to 2 logits. E11 offline, no nudge: dev voices 28/30, Open JTalk 12/30, Common Voice 18/60. It is not
  the room-tone floor (M6-05) and not the number of turns.
- **The nudge** (decision 0072, +4 on SE from 0.64 s to 2 s behind the user's turn while silent) is a stopgap: Open
  JTalk 38/40, but p50 latency rises to about 1.0 s, E1 to 0.25 and E3 turns inside the speech to 9 of 40.
- **Conversation checks with the nudge** (M6-08): every turn answered at levels 2 and 3, p50 0.48 to 0.96 s. Answers
  on topic: dev voices 45/45, unheard voices 12/35 (7 more partly). Interruptions mid-question in dev voices: 10 of
  80. A real microphone, room, loudspeakers and human voices are still untested.
- **The ear is the limit on real speech.** Common Voice CER: our ear (D, after 1b) 50.9%, the native ear 15.9%.
  Facts of the 28-item probe: the engine 4/28 (8/28 after stage 2), the native-mode thinker 19 to 23 of 28.
- **Barge-in** (E4): 44 of 60 stopped (0.73), median stop latency 1.44 s, because the 4a records cut the answer
  after 0.88 to 1.36 s of overlap (`overlap_s = [0.8, 1.3]` in `configs/data/timeline.toml`). With the nudge: 13/15.
- **1b.** The 1b of M2-05 went 2.8 passes over 3,364 questions and reached a loss of 0.08 (memorization is
  suspected). The 1b of M4-03 is one pass over 16,000 `teach` utterances (1,000 updates of 16).
- **Timing data.** ReazonSpeech and Common Voice (one speaker per clip) and J-CHAT (mixed, not separated by
  speaker) widen the voices but teach no timing. LLM-jp-Moshi finished on 344 h of two-channel Japanese dialogue
  for that reason (arXiv 2506.02979).
- **Serving.** The mouth's step: p50 63 to 69 ms, p99 about 70 to 72 ms, frame 80 ms. The M6-03 load test passed
  18 of 20 sessions; the two failures were network jitter (an uplink gap of 0.93 s; a downlink packet 1.3 s late).

## 2. Targets

| Measure | Now (M4-03) | Target | Judged in |
| --- | --- | --- | --- |
| E11 in unheard voices (5 turns), answered | Open JTalk 12/30, Common Voice 18/60 (nudge: 38/40, 10/15) | >= 0.9 at every turn | C |
| E11 in dev voices | 28/30 | >= 0.9 | C |
| Response latency p50 | 0.56 s (nudge: about 1.0 s) | <= 1.0 s | C |
| E3 turns taken behind the speech | 0.978 | >= 0.95 | C |
| E1 turns taken in a thinking pause | 0.15 (nudge: 0.25) | <= 0.30 | C |
| E4 stopped; median stop latency | 0.73; 1.44 s | >= 0.90; <= 1.0 s | C |
| E5 continued behind a backchannel | 0.62 | >= 0.50 | C |
| E2 backchannels | dev voices: 0.089 a second, 0.94 of them 0.2-1.0 s behind a clause end; unheard voices not measured | unheard voices: at least half the rate, >= 0.9 placed | C |
| Answers on topic, level 2 | dev 45/45, unheard 12/35 | unheard: clearly above 12/35 (paired) | C |
| Common Voice CER | ours 50.9%, native 15.9% | at least 5 points lower after 1,000 h | B |
| Facts (fact test v2) | to be measured in A | C: not worse than M4-03; D: numbers, times and names >= 80% of native | A, C, D |
| Mouth step p99 (frame 80 ms) | about 70-72 ms | < 64 ms alone; < 80 ms with the head running | A, D |
| Load test (20 sessions; 60 s each in M6-03, 50 s under the cap of 60 s, decision 0120) | 18/20 | 20/20 | C |

## 3. Stage A: preparation (in parallel; about $70-150)

### A1 Evaluation sets

- **E11** (5-turn conversations): 40 conversations (200 turns) per voice group: dev voices; the 33 sealed voices
  (used only at gates 3 and 4); Open JTalk; held-out speakers of Common Voice, ReazonSpeech and J-CHAT (J-CHAT held
  out by show); the owner's recordings if she makes them. For her recordings, write a script of about 80 lines
  (questions, and sentences with numbers, times and names); keep the audio local.
- **Fact test v2**: about 200 items, tagged by type (topic word, number, time, name) and by distance (right after
  the fact, 10-60 s later, next turn), in synthetic and real voices.
- **Real speech**: CER and facts on the held-out real speakers.
- **Browser-path variants** of each set: Opus at 12-32 kbps and noise-suppression-like processing.
- **E4 items**: rebuild the 13 of 60 that have no interruptible answer and so count as failures.
- **E2 in unheard voices**: backchannel rate and placement.
- **Real timing** (reported, not gated): the model's gaps, overlaps and backchannels against the humans' on the 6
  held-out Japanese conversations of A9 (once Basis is available).
- **Leak check**: held-out voices are split by speaker (by show for J-CHAT) and never enter training. Add a check
  that fails a data build if one does, and run it at every build.

### A2 Baselines

M4-03 with the nudge on and off, on all of A1 and on E1, E3, E4 and E5. Every later comparison is paired against
these.

### A3 A voice-diverse user side

A reusable part of the data pipeline: the 1b data of B4, stage C and the head data of D all use it.

- **Real speech as user turns**: Common Voice, ReazonSpeech, J-CHAT (J-CHAT transcribed by the native-ear
  Qwen3-Omni and filtered by confidence), with replies written by Gemma 4.
- **Processed synthetic voices**: the Qwen3-TTS voices with pitch, speed and band changes (phone band included) and
  Opus at 12-32 kbps.
- **Backgrounds**: from digital silence to -55 dBFS, noise-suppression-like processing, levels of -35 to -10 dBFS.
- **Starting mix**: real 40-50%, processed synthetic 30%, plain synthetic 20-30%; settle it in C1.

### A4 Barge-in data

Cut the agent's answer 0.3-0.8 s after the user starts (now 0.8-1.3 s). Keep the backchannel records of M4-02 so
that E5 does not suffer.

### A5 Mouth speed-up (no training)

1. Profile the step: time per part, host-device syncs, the share of the step the GPU sits idle, and why paced runs
   are slower than unpaced ones.
2. Remove per-step host syncs (`.item()`, CPU-side token checks), preallocate tensors, disable Python GC in the loop.
3. CUDA Graphs for Mimi's streaming encode and decode.
4. A fused MoE kernel in place of the per-expert loop; then a static KV cache and CUDA Graphs (or `torch.compile`,
   reduce-overhead) for the thinker step and the talker's depth loop.
5. Thinker and talker on separate CUDA streams (the talker reads text 3 frames behind).
6. Only if still short: a lighter talker, then FP8 weights.

After each change, the outputs (timing tokens and words) must match on a fixed set of sessions. Build it so that a
LoRA can be attached or removed per session (the head switch needs it). Target: p99 under 64 ms with the mouth
alone. Do not change GPUs before the profile shows the step is bound by kernel time.

### A6 Co-location

The head (the same weights, LoRA off, native ear) on the GPU of the sped-up mouth. Measure the mouth's p50, p90 and
p99 and the memory while the head writes. If p99 reaches 80 ms, report the options for the demo (2 GPUs, open hours)
with their costs, and carry on with whatever layout works for the experiments.
Done (M7-A6, decision 0100): head and mouth fit one H200, the head in slices between the mouth's steps (mouth p99
52.7 ms); the demo's layout stays the owner's choice.

### A7 Gate 1: is the head worth it?

The native-mode thinker on the real-speech part of fact test v2. Go on to the head (stage D) only if native mode
beats the mouth on numbers, times and names (paired test). Otherwise hold stage D and report.

### A8 Conversation checks (done in M6-08, PR #151)

Reuse levels 2 and 3 as they are. Level 2: a headless client speaking the page's WebSocket protocol in real time,
closed loop (the next question 1.5 s after the agent's audio stops, or 7 s after the question if it does not
answer). Level 3: the real page in headless Chrome with a fake audio capture file and the page's getUserMedia
constraints. Use the debug recording (M6-07) in a closed deployment to confirm what the engine heard.

### A9 Real conversations for timing and backchannels (after the owner accepts the license)

- **Data**: the Japanese part of Basis Conversations 1500 (`basis-ai/basis-conversations-1500`): 42.7 h, 51
  conversations, 62 speakers, one 48 kHz track per speaker, with labels for backchannels, overlaps and pauses.
- **Do not wait for it.** Everything else goes ahead. If access has not come by stage C, run C without these
  records and add them later with a re-run of 4b alone and its evaluations (about $15-25).
- **Two-party stretches**: one speaker is the agent, the other the user. In stretches with more speakers, mix the
  rest into the user's channel or skip them.
- **The agent's text**: do not train on the bundled transcripts (automatic and noisy). Transcribe the agent's track
  again with the native-ear Qwen3-Omni, align it to 80 ms frames, and turn its turns, backchannels and overlaps into
  the SE/SS/pause grammar of the stream.
- **Content**: human chit-chat does not fit the persona. Down-weight the word loss of long agent turns so that these
  records mainly teach timing and backchannels.
- **Held out**: 6 conversations for the real-timing check of A1.

## 4. Stage B: the ear (about $175-330)

**The ear is the streaming student of B5** (decision 0099, 2026-12-09): stages 1a, 1b and C train on it. The Mimi
ear of the paper is the fallback until C1's timing check; its packs still load. Every data build keeps the user's
audio at 16 kHz on the private volume next to the Mimi codes, or can recompute it from stored sources, so that
either ear can train without new synthesis.

### B1 J-CHAT

1,000 h first, cut into 5-30 s windows and filtered (heavy noise, overlapping speakers, music), with the held-out
shows removed. Store the Mimi codes and the teacher's representation (the native-ear thinker).

### B2 Distill from ear D

- **Matching**: our ear is causal and hears one frame at a time, so never match frame by frame. Match at the end of
  a window, or with a delay of a few frames. The replies after an utterance (backchannels, clarifying questions,
  summaries, answers) are causal already.
- **Mix**: J-CHAT 70-80%, Common Voice and ReazonSpeech 20-30% with their read-out loss kept.
- **Measure**: real-speech CER; whether the answer words are readable from the ear (fact test v2); that synthetic
  voices do not get worse.

**Amendment 1 (owner, 2026-12-09)**: four arms of 1a from the same start, 800 updates each: the control, frame
distillation toward the native ear, a thicker ear (a small causal Transformer before `user_in_proj`), and both.
No arm cleared the owner's bar; nothing was adopted (decision 0098). The run of 16,000 updates on J-CHAT (decision
0086) ended: cer-common-voice-dev 66.0% to 58.8%, cer-jchat-dev 86.6% to 59.3%. B2 is closed; that run is the
Mimi-ear reference.

### B3 Gate 2: how much J-CHAT

Closed without a run: decision 0099 is gate 2. No 4,000 h.

### B5 A streaming version of the native ear (amendment 2, set by the owner on 2026-12-09): adopted

The owner approves departing from the paper's Mimi ear. After D2 (arXiv 2610.17124, Stage I and appendix B.1): the
offline audio encoder of Qwen3-Omni is the frozen teacher; the student starts from its weights, attends
bidirectionally inside a chunk of 80 ms and causally across chunks, recomputes the convolutional front end over the
latest 104 mel frames and keeps caches for each layer; the loss is L1 on hidden states plus the negative
log-sigmoid of the cosine. About 400 h of Japanese of the training splits (never a held-out or sealed part,
speaker or set, never Basis). Cap for the three steps: $50.

- **The ear alone**: the frozen thinker in native mode with the LoRA off, offline encoder against student: CER on
  cer-common-voice-dev and cer-jchat-dev, the real-speech fact items of gate 1, the 28-item facts probe.
- **Time**: the engine step with the student inside the CUDA graph on the H200 against the engine of A5 (p99 59 ms).
- **Bar (replaced by the owner on 2026-12-09, who prefers the student whenever it is better at all; all three)**:
  (1) CER on cer-common-voice-dev lower than the best Mimi-ear arm (the finished B2 run counts) with the paired 95%
  interval above zero, and the 28-item facts probe not lower than that arm's; the native-mode facts on the 51
  real-speech items are reported, not a bar; (2) engine step p99 under 80 ms alone, reported against the 64 ms
  target; (3) the streaming tests pass and no held-out data was used. No student at 160 ms, and no further work on
  Mimi-ear distillation in any case.
- **Adopted** (decision 0099; run `M7-B5/20261209T151016Z`, frozen thinker, LoRA off, mel of a stream):
  cer-common-voice-dev 19.8% against 58.0% of the best Mimi-ear arm (B2 run at 12,000 updates; paired -38.1
  [-45.8, -32.2]), cer-jchat-dev 29.7% against 57.5%, probe 22 of 28 against 21 (the run's end at 16,000 has 25,
  inside its spread of 21 to 26 over checkpoints), real-speech facts 28 of 51 (offline encoder 39);
  engine step p99 53.0 ms with the student in place of the Mimi encoding; streaming tests pass, no held-out data.
- **After adoption**: C1 compares E11, E1 and E4 of the short runs on the new ear with the same runs on the Mimi
  ear; if the new ear is clearly worse on any of them, report it and fall back to the Mimi ear before C2. The head
  (stage D) keeps the offline ear: the student loses facts (28 against 39 of 51).

| Point | Choice |
|---|---|
| Which ear a pack has | its keys: `ear.*` = student, `user_in_proj.*` = Mimi; Mimi packs load unchanged |
| Where the student sits | `model.ear`, a copy of the audio encoder beside `lm`; no code tables, no `user_in_proj` |
| What trains | the base student (`M7-B5/20261209T122543Z`), then D2's Table 7: convolutions whole, LoRA r = 32 on attention, MLP and projector; the set fixed by name (`ear_train.trained`) |
| Mode | the ear in evaluation mode like `lm`; its dropout only while it trains |
| Stored vectors | none: records carry `wave` (16 kHz), the loader runs the student |
| The thinker's LoRA | starts from zero; the B2 run and the M4-03 chain are not continued |

| Stage | Trains | Starts from | Length |
|---|---|---|---|
| 1a (B11) | the ear only, adapter 5e-5 | the base student | at most 1,000 updates of 16 |
| 1b (B4) | the ear (2e-5) and the LoRA (1e-4) | the kept 1a pack | 2,000-3,000, early stopping, B4's keep rule |
| 2, 3a | LoRA, rows; ear frozen | 1b, then 2 | as M4-03 |
| 3b, 4a, 4b | LoRA, rows, proj; ear frozen | the chain | as C1/C2 say |

- **Tasks**: M7-B12 `ear.down` (causal 24 to 16 kHz filter); M7-B6 the thinker hears through the student (with the
  step-0 check: 19.8% / 29.7% again through the trainer's path, plus `down` and stream rows); M7-B7 window audio of
  ReazonSpeech, then Common Voice; M7-B9 record stages and measures on the student; M7-B10 the engine runs the
  student; M7-B11 stage 1a, short (keep the pack with the lowest cv-dev CER whose jchat-dev is not worse than step
  0). M7-B8, one more distillation with read speech, runs only if no 1a pack beats step 0 on cv-dev (paired).

### B4 Re-run 1b on the new ear, guarded against memorization and shortcuts

- **Fresh audio**: 2-3x more unique questions (about 30,000-50,000) and 2-3x the updates (about 2,000-3,000 of 16),
  so that each question is used about once. Build the user side from A3 (processed synthetic voices, backgrounds,
  and real speakers of Common Voice and ReazonSpeech, with the teacher answering their transcripts). Give a repeated
  text a new voice and new processing.
- **Weight the details**: 2-3x the loss on answer tokens that copy a number, time or name from the question.
- **Minimal pairs**: 10-20% of the questions in pairs that differ only in a number, time or name, read in the same
  voice.
- **Early stopping**: save checkpoints at fixed intervals, keep the best on dev fact test v2 (synthetic and real
  voices), and stop when it has not improved at two checkpoints in a row, however low the training loss goes.
- **No overlap with the evaluation**: no 1b question may share a name, number set or template with fact test v2.
  Check it at every data build.
- **Shortcut checks on dev**: how often the original answer still comes out when the audio is swapped for another
  question's (memorization); how often both members of a minimal pair are right (details); the gap between training
  and dev loss.
- Keep the read-out loss of 1a as now. Compare with the current 1b on ear D, paired. The new 1b's fact accuracy is
  the reference for the KL of stage C.
- **On the student**: 1b trains the ear's Table-7 set and the thinker's LoRA, the LoRA from zero, starting from the
  kept pack of the short 1a (M7-B11). Needs M7-B11, M7-B9 (dev measures) and the build of the fresh questions.
- **Keep rule** (fixed beforehand): every checkpoint's dev measure also takes the ear on cv-dev with the LoRA off.
  The kept pack hears both sets, LoRA on and off, no worse than the kept 1a pack, and the stream rows no worse than
  the clip alone. If its hearing, the swap test or the train/dev gap is worse than at step 0, 1b goes on from the
  last checkpoint that was not worse with the ear frozen there; if only the stream rows fail, one ear-only pass of
  at most 500 updates on stream batches. The report records the ear's CERs that C1 carries.
- **Money**: training $25, cap $40, on top of the build.

## 5. Stage C: one re-run of stages 2-4 (about $95-155)

One release, after stage D (set by the owner on 2026-12-09): stage C has no release work and no gate. C4 decides
whether its mouth is good enough to build stage D on; then the work goes straight on to stage D.

### C1 Short runs

Stage C trains on the student (decision 0099); the Mimi ear only on C1's fallback.

Stages 3b-4b with about a quarter of the updates, with 2-3 voice mixes from A3, and with and without the Basis
records of A9 if they are available. Pick by E11 in unheard voices, E11 dev, E3, E2, E5, E1 and drift of the
persona.

- **The Mimi arm first**: from the M4-03 1b pack (`M4-03/20261208T060151Z`, ear D), stages 2, 3a and 3b-4b at a
  quarter of the updates on A3's first mix; it starts once that mix and C1's settings exist. Its bill prices the
  student arms. **Student arm**: the same from B4's 1b, same seed and settings.
- **Timing check** (the owner's fallback rule), on these two arms: a reduced E11 (dev voices and one unheard group,
  80 conversations), E1 (100), E4 (60), paired on the same items. If the student is clearly worse (paired) on any
  of them, report it and fall back to the Mimi ear before C2 (a Mimi-ear 1b on B4's questions first, about $20);
  a tie goes to the student.
- **Facts by stage** (set by the owner on 2026-12-10): on both arms, the 28-item facts probe and the 51
  real-speech fact items after every stage (2, 3a, 3b, 4a, 4b) and on each arm's 1b pack, not only at the end, so
  that the stage where content is lost shows. Report whether the hold KL at weight 1.0 keeps the facts near 1b
  without hurting the timing measures; C2's weight is set from that.
- **Lean** (set by the owner on 2026-12-10): C1 ends with the student arm, its facts by stage and the timing check.
  No second mix unless the student arm shows a problem that another mix would fix. C2 starts as soon as those
  measures are in, with the settings they support, on the user side of A3 as it stands in main.
- **No fallback; the pauses** (set by the owner on 2026-12-10, after C1's timing check: the student arm takes the
  turn in the pause of 70 of 100 items of E1 against 41 for the Mimi arm, and answers fewer barge-ins of E4, while
  the Mimi arm hears 3 of 51 facts on real speech against 28). Do not fall back to the Mimi ear; C2 waits for the
  two steps below. No rule-based fix (no new decoding rule); the nudge of decision 0072 is itself a rule (+4 to SE
  from 0.64 to 2 s after the user's speech, where pauses inside a turn fall).
  1. Evaluation only, both 4b packs, the nudge off: E1, E4, E11 (both sets), the reply latency; from the stored
     traces, how long the student waits in E1 before SE against Mimi, and whether the barge-in records 4a read for
     the student have user audio aligned to its frames.
  2. One training arm at a quarter of the updates from the student's 3a, evaluated with the nudge off: user turns
     with pauses inside them (0.4-1.5 s; designed, processed and real voices) labelled to hold, plus the real-voice
     dialogue mix (report how many such pauses the data had); 3b without the 1b updates and the KL (kept if the
     facts drop).
  The pause turns of step 2 (the owner, 2026-12-10): an inserted pause carries the recording's own room tone,
  never digital silence; natural pauses found in real speech (J-CHAT and other real sources, by the recognizer's
  word times: 0.4-1.5 s inside one speaker's turn, often after fillers or continuing particles) are preferred to
  inserted ones, and at least half of the pause turns are real voices; inserted pauses go at natural boundaries
  (after a filler or a continuing particle such as で, けど, から), not after a complete sentence; E1 is reported
  on real voices too (if E1 has only designed voices, a small E1 set from held-out real speakers with natural
  pauses, never used in training, and both are reported); enough true turn ends stay in the mix that the model
  does not learn to wait everywhere (the E11 and latency checks of the adoption rule stay).
  Adoption: the best of the two if E1 improves beyond noise (paired interval wholly below 0 against the student's
  C1 result) and nothing else gets worse: E11 on both sets, the facts (28, 51, 120), both E4 rows, the reply
  latency p50 at or below 1.0 s. It need not tie with Mimi. Then C2 starts with that setting (the nudge off in
  serving if step 1 holds). If nothing passes: side by side, and the owner decides. Note only: "two ears" (the
  student's embedding plus Mimi code embeddings) is the next option if the owner's hands-on check after C4 still
  finds the agent cutting into pauses.
- **C2 starts; step 2 only if needed** (the owner, 2026-12-10, after step 1's first numbers: without the nudge the
  student's E1 falls to 26 of 100 but it answers 97 of 200 turns of E11 dev voices, 194 with the nudge). C2's
  stages 2 and 3a start now, at full updates, from the student's 1b with the C1 settings; C2 goes on from its 3a
  once step 1 (and step 2, if it runs) is decided. Replaced the same day (the owner): the likely cause of the
  silence without the nudge is the greedy silent decision (`silence_temperature` 0.0 in the profile): if the SE
  probability after a turn end is 0.2-0.3 a frame while PAD stays higher, greedy never takes the turn; the baseline
  mouth (Mimi) answered only 0.26-0.37 without the nudge too, so this is not the ear.
  (a) Free, from the stored traces if they keep the per-frame probabilities of the silent tokens: the SE
  probability per frame after true turn ends and inside pauses, student and Mimi, and the first-SE times that
  sampling at temperature 0.8 and 1.0 would give, simulated offline.
  (b) Evaluation only, the student's 4b without the nudge at `silence_temperature` 0.8 and 1.0 (the engine's
  existing setting, not a new rule): E1, E11 on both sets, E4, latency (p50, p90), the facts; Mimi at the better
  temperature if the cap allows.
  (c) If (a) shows the SE probability inside pauses about as high as after turn ends (the model cannot tell them
  apart), step 2's training runs (the pause turns, real voices first; the 1b updates and the KL kept) and is
  evaluated with the chosen temperature; otherwise it is skipped.
  Adoption as before: E1 better than the student's C1 result beyond noise, nothing else worse (E11 on both sets,
  the facts, both E4 rows), latency p50 at or below 1.0 s; a mixed result is decided by a Fable helper.
  Found by the review of the data path: the thinking pause of spec 03 never fired in any 3b data (no code sets
  the place for it, since M1-08). The owner, 2026-12-10: a defect to fix, not a recipe choice, so (c) is settled
  and step 2's arm runs: the pause turns as spec 03 says (about 20% of user turns, thinking pauses of 0.6-2.5 s)
  with the rules below, a quarter of the updates from the student's 3a, the 1b updates and the KL kept; evaluated
  without the nudge with greedy and with `silence_temperature` 0.8 and 1.0 on E1 (designed and real voices, the
  answers after true turn ends counted), E11 on both sets, E4, latency and the facts. If it passes the adoption
  rule, C2's 3b-4b use it; a mixed result goes to a Fable helper. The data builders are audited against every
  other requirement of spec 03 (each present with its measured share, or missing:
  `docs/reports/M7-spec03-audit.md`); nothing else is fixed before the owner is told.
- **A second arm, the response delay** (the owner, 2026-12-10, on the first numbers of (a): the SE logit peaks
  about 0.24 s behind a true turn end and falls by 0.8 s). The cause is the training data, not the ear: in the
  composed dialogues (`configs/data/timeline.toml`) SE comes 0-6 frames behind a clear ending and 3-12 behind a
  trailing one while silences inside a turn are labelled hold, so a silence of more than about 0.5 s with no SE
  almost always means the user is still talking; greedy misses the short window and the nudge patches it, also in
  real pauses. Step 2 gets a second arm on the same data build: the same pause turns plus a wider response delay
  in the composed dialogues (starting values, to adjust with reasons: clear [1, 4, 12] frames, trailing
  [3, 8, 18]; the median low enough that the reply latency p50 stays at or below 1.0 s), so that the length of a
  silence alone no longer separates a turn end from a pause. A data change, not a decoding rule. Reported: the
  delay distribution used and, for both arms, the SE-PAD logit gap by time behind true turn ends and inside
  pauses. Evaluated like the first arm (no nudge; greedy, 0.8, 1.0; greedy skipped for this arm if the bill is
  tight). The arms are chosen between with the adoption rule; a mixed result goes to a Fable helper. If the wider
  delay is adopted, C2 uses it for every composed dialogue of 3b, 4a and 4b, and D2's head data places the mouth's
  SE by the same rule.
  The wider delay also goes on the real-voice dialogues (every composed dialogue). The evaluation is staged: E1
  and E11 of the dev voices first for each arm and decoding, the rest only for decodings still alive. A tail of
  late starts for the second arm, only if it fits before its build is done (the owner, 2026-12-10): about 5% of
  the composed agent turns (clear or trailing) with SE 1.5-3.0 s behind the end of the user's speech, so that a
  true turn end unanswered for 1.5 s still has a reason to be taken while the thinking pauses keep the length of a
  silence from being the cue; reported: the delay distribution and the reply latency p50 and p90 (the tail should
  move p90, not p50).
- **Decided by the owner on 2026-12-10**: real-voice turn ends on a continuing particle are trailing, in both arms
  and in C2. The left-out recording was handled rightly (recordings, not speakers); `clean` is fixed to match across
  fetches (speaker label, text, duration) and run over every training manifest against every held-out and sealed
  set (the Common Voice dev evaluation, the E1 and E11 sets, the real-voice E1 set, D5's sealed voices), every
  match dropped, the counts reported. For both arms the SE-PAD curves behind true turn ends and inside pauses and
  the 2 s simulations at 0.8 and 1.0 are reported beside Mimi's step-1 numbers. A mixed result: the lead decides
  with a Fable helper.
- **Stage 2's decision** (the lead with three Fable judges, 2026-12-10; decision 0139): C2 composes with the second
  arm's wide delay table and late starts. The label check found no fault, but E1 as built does not test the pause
  turns: 61 of its 100 pauses follow a complete sentence, where the data teach a start and the owner's rule asks for
  one. On the 29 filler or particle items both arms take over less than the student at matched decoding (the second
  beyond noise). C4 gates E1 on pauses after a filler or a continuing particle, 0.6-2.5 s, designed and real voices,
  and reports sentence-end pauses apart. At the end of C2's 3b, before 4a: E11 on both sets, early starts and reply
  p50 at 1.0 without the nudge, against the quarter arm's numbers.
- **A third quarter arm** (the owner, 2026-12-10; about $35), because the pause turns did not move E1 at matched
  decoding: from the student's 3a on the first arm's data, all else equal, with the PAD frames inside a user's pause
  weighted 1.0 instead of 0.3 (SS and SE stay 1.5; spec 04's weights are inferred, not the paper's). Before it, with
  no GPU: no SE or SS inside a pause of the pause turns, their share and lengths as built, against E1's pauses; a
  label fault is fixed first and folded into this arm. Evaluated at 0.8 and 1.0 with the start rate inside pauses,
  paired against the first arm. Adopted for C2 only if E11 on both sets is not lower at matched decoding; a lower
  E1 alone is not enough. If it is not done when C2's data is ready, C2 starts with the first arm.
  With decision 0139 this arm runs on the second arm's data instead (the owner, 2026-12-10: its result must apply to
  what C2 uses; it changes C2's training weights only, not the composition): C2 takes the weight 1.0 only if its
  E11 on both sets is not lower than the second arm's at matched decoding (E4 is read too); if it is not done or
  fails, C2 runs the wide table at 0.3. The no-GPU label check is repeated on main's composer and on the second
  arm's records before the 3b sets are composed again, so that they are composed once.
- **Money**: guide $250 (estimate about $215) (the owner, 2026-12-10: so that the work does not stop overnight; the month's total
  stays the real limit): Mimi arm $25 with its evaluation, the student's 2 + 3a $7, two mixes
  about $31 each. Dropped in this order when the bill runs ahead: a Stage II arm, a third mix, Basis with and
  without, E3/E2/E5 of the second mix.
- **D2's Stage II**: a proposal in the C1 report, no run. No 720 s sequences (none of ours is that long; 3b would
  not fit). LoRA r = 128 from stage 2 only if the student arm still loses facts against its 1b with the KL and the
  1a/1b batches in place; such an arm (about $25-35) needs the lead's decision.

### C2 The run

Stages 2, 3a, 3b, 4a and 4b on the new ear (the student, frozen from stage 2 on) and 1b, with the training
settings of M4-03 and only these changes; the 1a/1b batches read window audio:

| Stage | Data | Change |
| --- | --- | --- |
| 2 | 8,952 single turns | user side of A3; 10-20% of 1a/1b batches mixed in |
| 3a | the same | the same |
| 3b | 5,077 dialogues | the same; about 10% of user gaps of 2-10 s after the agent's turn |
| 4a | the dialogues of 3b and the barge-in records | the overlap of A4 |
| 4b | the data of 4a and the 2,133 backchannel records | user side of A3; the Basis records at 10-20% of batches if C1 favours them |

Hold answer tokens with a KL to the 1b model, at the weight C1 reports. Stages 4a and 4b have no 1a/1b batches and
no hold KL; if C1's facts by stage drop there, both are extended to 4a and 4b in this run. Split the LoRA into
content and timing only if facts still drop.

**C2's data for 3b-4b** (the owner, 2026-12-10, on the audit `docs/reports/M7-spec03-audit.md`; task M7-C8; about
$190 for the data and the extra updates; 3b starts within about a day of C1's decision, so everything that does not
need C1's delay rule is built in parallel with C1).

Fixes: (1) barge-in in 4a at 0.35 per answer, the user starting at 35-70% of the answer (spec 03), minimal pairs at
15% of 4a; (2) user backchannels at 0.30 of answers of 3 s or more for every voice (backchannel audio made for the
voices that lack it, real voices first); (3) real voices at about 0.25-0.30 of 4a, 4b and D2's head data; (4) only
if cheap, long pauses inside agent turns at most 0.5%. Not now, listed as risks in the report and revisited only if
C4 shows a weakness they would explain: the paper's counts with more of today's synthetic dialogues, the 1b
questions. The Basis rows wait for the license.

Variety, in order of value per dollar (dropped from the bottom if the money or the day runs short): (1) about 5,000
real-voice dialogues from J-CHAT, user turns cut from single-speaker stretches with their natural fillers and
pauses, replies as today, hold-out and sealed checks, a cap per source episode or channel; (2) barge-in as variants
of stored 3b dialogues, about 3,000 distinct instead of 660 read 8 times (real voices too if decision 0077 leaves a
way); the new ones use the cut of M7-A4 (0.3-0.8 s of overlap before the agent stops), not M4-01's
0.8-1.3 s, since E4's target is a stop within 1.0 s and the old records teach a late stop; where old and new
barge-ins mix, the new ones dominate (the owner, 2026-12-10); (3) each 3b dialogue composed a second time from its stored clips with fresh draws of the response delay (the
rule C1 adopts), the pause places, room tone and the processing chain; (4) about 1,000 new synthetic dialogues aimed
at what the real speech lacks (trailing endings, thinking pauses at chosen places, the 500 topics, a second user LLM
writing 30-40% of their user turns; money moves here if J-CHAT turns fail the gates too often); (5) only if cheap,
an echo leak in about 20% of 4a and 4b dialogues (a delayed, quieter copy of the agent's audio in the user
channel). C2's updates for 3b and 4a rise only as far as needed to read the new data about as often as today's.
Reported beside counts, hours, real-voice share and cost per item: distinct speakers and episodes by stage, topics,
user turn kinds, read versus spontaneous speech, acoustic conditions.

Decided by the lead on the design (2026-12-10; three tracks: real voices, compositions, aimed synthetic and the
mix): 4a reads only second compositions, which carry the drawn barge-ins; 3b never lists one composition twice;
backchannels of real voices only from their own recordings (decision 0129); the leak sweep drops matches in what is
still to be trained and counts them in what is trained.

### C3 Control (about $35)

Stages 2-4 on the new ear (the student, frozen from stage 2 on) with the data of M4-03, to separate the effect of the ear from that of the voices.

### C4 Evaluation of the stage-C mouth, and the nudge (amended by the owner, 2026-12-13)

Evaluate as in A2 with the nudge on and off. Pick the decoding (nudge on/off, temperature) for the C2 pack and
record each gate-4 shortfall as a known limit. Stage D builds on this mouth (owner, 2026-12-13); C4 gates nothing.

Stage C is final: the C2 pack (`M7-C2/20261214T000634Z`, decision 0151) is the mouth of stage D and of the release,
whatever C4 shows; no retraining and no new data for the mouth. C4 reads the mouth's conditions of the release gate
(D5) on the sets of A1 that are not sealed (the sealed voices are kept for D5; the load test and levels 2 and 3
belong to C5) and does two things only: it picks the decoding by the owner's standing order (E11, answered turns on
both sets, first, then E4, stop and respond, then E1; when in doubt the agent speaks; a setting that improves E11 or
E4 at a cost to E1 wins), and it records each shortfall with its number. No runs to fix a shortfall, no rule-based
decoding fixes. Report C4's result and the decoding it picked.

Accuracy first (the owner, 2026-12-14): "improves" means a clear improvement, one whose paired 95% CI excludes no
difference, not one inside the noise; a tie goes to the simpler setting (section 8). The nudge buys nothing on E11
(196/197, 194/193, 176/174 of 200) and costs E1 35 -> 60 of 100: nudge off unless the nudge's E4 is clearly better;
no further measurements for this choice. C4's report also says how much of Common Voice's shortfall at the second
turn is the measurement (a read sentence answered with a backchannel; an answer begun in the clip's quiet tail
counted as early) and gives the gate numbers with and without those items.

## 6. Stage D: the head, and the release (about $95-175; only if gate 1 passed)

**Design.** The mouth runs the conversation and delegates content answers to the head: the same frozen Qwen3-Omni,
LoRA off, its own audio encoder, turn-based. The head prefills while the user speaks, starts writing at "delegate"
or at a likely end of turn (whichever comes first), and marks its answer confirmed when the turn has ended. The
mouth fills ("えーと") and reads only a confirmed script, in spoken style, copying numbers, times and names verbatim.
New tokens: delegate, script-start, confirmed. Feed the script as text between markers (option B), a few tokens per
frame while the mouth fills. Try a fourth stream (option A, as in KAME, arXiv 2510.02327) only if B copies badly or
breaks the step time.

**Order (set by the owner on 2026-12-09).** Stage D runs alongside stage C wherever it does not need the C2 mouth.
D2 and D4 start at once. D3's whole pipeline is built and tested now on a provisional mouth (the latest 4b of a C1
short run, or the 4b of M4-03 while there is none), with a short pilot run and its measures, so that only the final
D3 run remains when C2's 4b is there; the provisional head LoRA is for testing only and is never released. The
code parts of C5 (one region, `STALE_S`) are prepared now; its load test runs once, on the final engine, before the
release gate. C2 keeps priority on GPUs; at most 10 GPU containers run in all.

**Amended by the owner on 2026-12-13.** D3 starts on the C2 pack without waiting for C4; D4 may go ahead as well. A
decoding that D3 needs before C4 ends is C1's (temperature 1.0, no nudge), the same on both sides of any comparison;
D5 measures with C4's pick. Only a defect stops D: something that makes the audio, a label, the pack or the serving
wrong (a bug), not a quality shortfall; then stop D, fix it and tell the owner. D5 still measures everything in the
plan; each shortfall goes in the gate report as a known limit with its number, with no loop of fixes.

- **D1** The head's runtime and the end-of-turn confirmation, on one or two GPUs as A6 found.
- **D2** Head data with the user side of A3: short reactions the mouth handles itself; delegated turns where the
  script arrives 0.3-1.5 s after the turn while the mouth fills; some barge-in while reading; spoken-style reading
  with verbatim numbers, times and names; self/delegate labels where the head's script lowers the mouth's loss on
  the reference by a clear margin (as in Toolformer).
- **D3** One head LoRA on top of the new 4b, with a KL to 4b. The safety net (never let the mouth answer itself when
  the head's transcript has a number, time or name) is a switch: report with it on and off. Put a bias on the
  delegate token and measure accuracy, head-call rate and latency over it.
- **D4** The page's switch: chosen before a conversation starts and sent in the first message (bump the protocol
  version). Off = the head LoRA removed and the delegate token banned, which is the mouth of stage C. No switching
  mid-conversation. The per-conversation numbers log records the mode. Draft one or two lines for the page's notice
  for the owner to approve.

- **C5** Release preparation (the task keeps its name): the code parts now, the load test and levels 2 and 3 once,
  on the final engine (the mouth with the head), after the final D3 run and just before the release gate:
  - the gateway and the worker in the same region (`SAPLEX_GATEWAY_REGION`, `SAPLEX_WORKER_REGION`);
  - review `STALE_S` (1 s) against the two failed sessions of the M6-03 load test, and run the load test of 20
    sessions again (in a temporary app of the runs workspace, not `saplex-demo`);
  - levels 2 and 3 of A8 with the head on and off;
  - move the release script (`deploy7`) to the new commit; prepare the checks for iPhone and Android.

- **C7** The worker's cold start (set by the owner on 2026-12-10; $50 at list price; done before C5's load test, which
  then runs with the faster start). The worker starts in 291-307 s with the head, about 150 s with the mouth alone.
  In this order, time and cost reported after each step, never the demo app:
  1. measure the phases of the worker's start, with and without the head;
  2. the head: build offline whatever its `open` builds (if identical), and let the mouth become ready first while
     the head finishes behind it (a session in that window runs as if no script came);
  3. weight loading: concurrent large-block reads straight to the device if the measure shows that reads dominate;
     the weights' checks stay out of the start (decision 0009);
  4. Modal's GPU memory snapshot (alpha) in a temporary deployed app of the runs workspace: free what is rebuilt
     cheaply before the snapshot, re-allocate after restore, check the CUDA graphs, the step time (p99) and that a
     restored worker's outputs equal a cold one's; restore time on a warm host, on a new host, after a deploy.
  The window while the head is still being built (the owner, 2026-12-10, replacing her first design of a disabled
  switch): the visitor chooses. (1) The choice appears only to a visitor who wants the head: the switch stays
  clickable; turning it on shows one line,
  「じっくり答えるモードは準備中です（あと約30秒、最大1分）。ここで待つか、今回は通常モードで始めて、続けてもう1回話すときに使ってください。」,
  and two buttons, wait for it or start now without it; with the switch off the visitor starts as today. (2) While
  waiting, the page keeps polling and shows a countdown of the estimate; when the head is ready the button to start
  with it becomes active; the button to start without it stays available. (3) Every state where the GPU is held for
  a visitor without a conversation has a visible countdown and the slot is released when it runs out: 20 s to
  choose, at most 60 s waiting for the head (then only the button to start without the head, with its own 15 s),
  15 s to press start once it is ready; on release the page says the time ran out and offers to try again, with the
  contact line. (4) The queue and starting screens show an estimate of the remaining wait (information only).
  (5) A wait that ends without a conversation does not count toward the visitor's 2 sessions a day; the time the
  slot was held counts toward the daily GPU budget; the ticket stays valid through the wait. (6) Once the
  conversation starts, the mode never changes. Tests for each path; the report gives the GPU seconds held per
  path. The head is ready by the second session after a cold start, even with back-to-back visits. The first
  The owner on 2026-12-10: step 2 is adopted; the switch locks when the page connects; where she gave no wording
  the lead's shortest drafts stand until she rewrites the page text at the redesign; then step 3. The first
  line, じっくり答えるモードは準備中のため、この会話では使えません, stays for the race alone (a session that reaches
  the server asking for the head before it is built runs with the head off, never failed; the lead's reading).
  A step whose outputs are not identical to the current start is not adopted. No retraining. The training path
  (C1, C2, C4, the final D3) keeps priority on GPUs.

**Waits without a conversation** (the owner, 2026-12-10; closed in C5 at the latest): a wait that ends without a
conversation stays out of the visitor's 2 sessions, but such waits are capped per visitor hash per day (about 3);
past the cap the visitor gets the same screen as when the day's sessions are used up, with the contact line.

### D5 The release gate (one release, the head behind its switch)

The only release gate. The sealed voices are used here once.

- **The mouth (head off).** E11 in unheard voices (sealed, Open JTalk, real speech) at least 0.9 at every turn with p50 latency at most 1.0 s;
  E11 dev at least 0.9; E3 >= 0.95; E1 <= 0.30; E4 >= 0.90 with a median of at most 1.0 s; E5 >= 0.50; fact test v2
  not worse than M4-03 (paired); E2 in unheard voices at least half the rate of M4-03 in dev voices (0.089 a second),
  with at least 0.9 of them 0.2-1.0 s behind a clause end; answers on topic in unheard voices (level 2) clearly above
  12 of 35 (paired); load test 20/20; levels 2 and 3 pass.
- **The head (head on).** On real speech, accuracy on numbers, times and names at least 80% of native mode; median response latency at most
  1.0 s, delegated turns included; the mouth's p99 under 80 ms with the head running; E1, E3, E4, E5 and E11 not
  worse than stage C; a copy-error rate for numbers and names under a bound you propose from the baselines of A;
  levels 2 and 3 with the head on and off.
- **If stage D misses its bar**, the release candidate is the stage-C mouth with the head off (the C2 pack); the
  report says so and gives both rows.

Report the gate. The owner checks with her own voice, picks the demo's GPU layout, approves the page text and
decides on the release. Publishing is the owner's action.

### L1-L5 Lemon, the release front end (set by the owner on 2026-12-14)

The release front end is Lemon (`s4piru/saplex-ja-lemon-demo`), not `web/site`, which stays working for our own
tests with no design work beyond D4's and C5's "Done when". **The UI follows the model:** saplex-ja's interfaces
(the admission HTTP API, WebSocket v2, the PCM header, the frame sizes of `ready`, the `token` messages,
`cloud_app`'s deploy) are the reference of an open-source release and never change for Lemon's convenience; if D4
or C5 must change one, Lemon changes in the same step, both pull requests say so with the impact, and Lemon's pin
moves. The lead reads and writes both repositories; Codex writes Lemon only. In Lemon: Japanese docs and UI text,
English commits and pull requests, one branch and one pull request per task, merged once its CI is green. One Modal
environment for the public demo: `main` of the saplex-demo workspace, for staging and production alike. The contact
email on the release page follows Lemon's handling; the rule of our own page is unchanged. Priority: plan v2's own
tasks first, Lemon second, fdb-ja last.

- **L1 (now).** One review (Opus 5.5) of Lemon's pull requests #1-#6 against our code: the wire contract, the head
  fallback, the vendored snapshot and its hashes, the deploy kit against `cloud_app.py` and
  `docs/reports/M1b-05-deploy.md`, the origin guard, the live check; fix what is wrong in Lemon. Whenever
  `src/saplex/serve`, `configs/serve` or `web/site` change here, move Lemon's pin and refresh the vendored snapshot
  in the same step, with Lemon's CI green.
- **L2 (with C5).** On C5's temporary server, Lemon's `tools/live-check.mjs` against the final engine (the mouth,
  and the head if D5 will offer it; Turnstile test keys), its JSON summary in C5's report; the final engine's cold
  start (worst of several) sets Lemon's `prepareDirectSeconds` and `prepareSmartSeconds` (worst case plus a margin).
- **L3 (after C4, C5 and D5).** Every release value filled by the lead in one committed file of Lemon that
  `ops/release.py` reads: `micProcessing` (C4's microphone decision; echo cancellation stays on), the release commit,
  the released revision, the head pack's path and whether the head is offered, the measured cold start. The owner's
  env files keep only what only the owner knows.
- **L4 (by D5).** The owner's work cut to the minimum: the volume copy as one command with `--dry-run` (sizes and
  hashes verified, the release records untouched); the origin guard's receipts and lock off the model volume and its
  first adoption scripted; what the saplex-demo workspace already has is reused; a script lists old ledger test rows
  (deleting stays the owner's command). Every script has `--dry-run` and unit tests in CI.
- **L5 (after D5).** Lemon's docs at the release state, Lemon's CI and our levels run, then the owner's commands in
  order in at most 10 lines.

Still the owner's: deploying anything public (Pages, the saplex-demo app), Cloudflare and Modal accounts and logins,
the Turnstile widget, secret values and keys, running the volume copy, opening admission, deleting ledger rows, any
budget or cap, the page links, and the release decision. Nothing here spends from the saplex-demo workspace.

## 7. Stage E: final comparison (amended by the owner, 2026-12-13 and 2026-12-14)

Two parts. (1) M7-E1, our own systems from the logs only: M4-03; the stage-C mouth with the nudge off and on;
mouth and head with the safety net on and off. No new runs and no other models. Pairs come from the logged
per-item results; a comparison with no comparable logged pair is left empty with its reason. (C3 was dropped,
decision 0152.) (2) fdb-ja, the comparison with other models: a Japanese full-duplex benchmark after
Full-Duplex-Bench v1/v1.5, Irodori-TTS voices only, five scenarios of 150 items, scored by VAD, ASR and string
matching (no LLM judge), on six systems: ours (mouth only; mouth + head), LLM-jp-Moshi-v1, J-Moshi-ext,
Haru-4B, GPT-Live-1. M3-DuplexBench is not used. fdb-ja is prepared beside stages C and D. M7-E5 needs no signal
from the owner (2026-12-14; the owner changes no configuration in the hands-on tuning): it starts as soon as M7-D5
is merged, with the configuration D5 approves. Until then the firewall holds: ours never runs on fdb-ja items and
nothing is scored. About $35-80 of Modal and $20-35 of OpenAI (the owner's limit there: $130).

## 8. Evaluation rules

- **Three voice splits**: train; dev (decisions during training, gates 1 and 2, checkpoint choice); sealed (gates 3
  and 4 only, each used once). Sealed = the 33 sealed Qwen3-TTS voices, Open JTalk, the held-out real speakers
  (J-CHAT by show) and the owner's recordings.
- **Paired comparisons** on the same items (McNemar or a paired bootstrap) with 95% CIs. No clear difference is a
  tie: take the simpler or cheaper option.
- **When in doubt, the agent speaks** (the owner, 2026-12-10): a turn left unanswered is worse than an early start,
  which the user can talk over. In every timing trade-off E11 outranks E1 (for example a temperature of 1.0 over
  0.8 where the two trade them), and E4, stopping when the user keeps talking, matters all the more.
- **Size**: E11 has 200 turns per voice group (about ±4 points at 0.9).
- **Break down**: facts by type, E11 by turn.
- **Record**: every run's ID and billed cost in the reports.

## 9. Budget guide

| Stage | GPU estimate | Main items |
| --- | --- | --- |
| A preparation | $70-150 | baselines, speed-up, data pipeline, co-location, native ear, Basis records |
| B the ear | $175-330 | J-CHAT codes and teacher representations, 1,000 -> 4,000 h, 1b (more questions, 2-3x updates, checks), the streaming student ($50) |
| C re-run | $95-155 | data, short runs, the run, control ($35), Basis with and without, evaluation |
| D the head and the release | $95-175 | head data, head LoRA, evaluation, release preparation (C5, $15), checks |
| E final comparison | $35-80 of Modal, $20-35 of OpenAI | E1 from the logs ($0); fdb-ja: the set and its smoke runs $10-20, the four other systems $15-35, ours $10-25 (amended 2026-12-13) |
| **Total** | **$470-840** | the estimate; the cap is the month's $2,000 (the owner, 2026-12-10); B5 is paid from what B2-B3 do not use if it is adopted |

After decision 0099 (spent $200.38 by 2026-12-09, $599.62 left; `docs/reports/costs.md`), at measured rates:

| Item | To spend | Rate used |
| --- | --- | --- |
| Adoption B6, B7, B9, B10, B11 (B8 if run) | $29 (+$5) | a B5 measure job $0.94; 30,000 distillation updates $4.80; 1a 6,000 updates $10 |
| B4: rest of the build | about $25-30 | $40-46 in all |
| B4: training | $25, cap $40 | 3,000 updates about $8-12; 8-12 checkpoint measures at about $1 |
| C1 | $100 ceiling | stage 2 $1.12, 3a $4.26, a quarter of 3b-4b about $6; E11 $0.084 a conversation, E1 $0.036, E4 $0.045 |
| C2, C3 | $45, $35 | tasks |
| C4 | $45 | about $15 a run (A2), three runs |
| D1-D5, C5 (after D4), E1 | $130, $15, $30 (since 2026-12-13: E1 $0, fdb-ja $35-80, section 7) | tasks |
| C7 (the cold start) | $50 | set by the owner on 2026-12-10, from the reserve |
| **All** | **about $480-500** | reserve about $100-120 |

Stop line: when C1 ends, at least $300 must be left for C2 to E1. If not, cut in this order: the C3 control, the
second nudge setting of C4, E1 to four systems. Nothing above is priced to run twice.

## 10. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| Diverse voices do not make the model take the floor in unheard voices | settle the mix in C1; keep the nudge; read SE-PAD margins in the frame logs |
| Dev voices get worse | E11 dev >= 0.9 is part of C4's bar and of the release gate |
| Held-out voices leak into training | split by speaker (J-CHAT by show); the leak check fails the build; never train on Open JTalk |
| The streaming student is no better than the Mimi ear, or hurts timing | the Mimi-ear path, which stays loadable either way; the C1 check of E11, E1 and E4 before C2 |
| Folding the ear's LoRA into its weights loses a small delta | B10 measures the folded bf16 ear against the unfolded one; serve it unfolded if folding costs more than noise |
| Digital silence reaches the ear (mel flat), unlike training | served with the room tone its records were built with; C1 runs both arms with the same setting |
| The ear drifts deep into a long stream (up to 180 s; a released session has 60 s, decision 0120) | stream rows at B6's step 0 and at B4's kept pack; stream batches in 1a/1b if a row is worse |
| A build drops the user's audio, so the other ear cannot train on it | every build keeps 16 kHz audio or is recomputable; gaps are listed in the B5 report |
| 1b memorizes or learns shortcuts | fresh audio, weighted details, minimal pairs, early stopping on dev, the swap test |
| Facts drop in stages 2-4 | 1a/1b batches and a KL to 1b; split the LoRA only if needed |
| Shorter barge-in overlap makes E5 worse | E5 is in C4's bar and in the release gate; widen the overlap again if it drops |
| The speed-up changes the outputs | match outputs on fixed sessions after each change |
| Head and mouth do not fit one GPU in 80 ms | experiments on any working layout; the owner picks the demo's layout |
| Waiting for confirmation makes delegated turns slow | prefill, early start at "delegate", fillers |
| Scripts are copied with wrong numbers or names | copy-error rate in the release gate; option A if B is bad |
| The stage-C mouth misses conditions of gate 4 | stage D builds on it all the same (the owner, 2026-12-13): C4 records each shortfall as a known limit; only a defect stops D |
| Stage D misses its bar | the release candidate is the stage-C mouth with the head off; the owner decides at D5 |
| Release checks done on an engine that changes afterwards | C5 runs once, on the final engine, after D4 |
| J-CHAT noise, overlapping speakers, teacher errors | 5-30 s windows, quality filters, mixing with other data |
| Basis is multi-party chit-chat that does not fit the persona | two-party stretches, down-weighted word loss on long turns, C1 with and without |
| Basis Japanese is small (42.7 h) | at most 10-20% of 4b batches |
| Network jitter in the demo | same region, review `STALE_S`, load test again |
| Spend | reallocate freely; stop and ask only before the month's total passes $2,000 |
