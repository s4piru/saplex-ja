# Status

Status is one of: todo, doing, done, waiting (needs the owner, see the issue), skipped.
A status change rides in a pull request: the task's own, or the housekeeping one at the end of a run.

| Task | Title | Depends on | Status | PR |
|---|---|---|---|---|
| M0-01 | Repository bootstrap | - | done | #23 |
| M0-02 | Stream spec and grammar replay | M0-01 | done | #24 |
| M0-03 | Group planner and stream builder | M0-02 | done | #29 |
| M0-04 | Barge-in cut | M0-03 | done | #30 |
| M0-05 | Cross-check against the upstream state machine | M0-04 | done | #35 |
| M0-06 | Japanese text utilities | M0-01 | done | #27 |
| M0-07 | Density simulation with the official tokenizer | M0-03, M0-06 | done | #31 |
| M0-08 | Locks and doctor | M0-01 | done | #26 |
| M0-09 | Cloud environment and model volume | M0-08 | done | #34 |
| M0-10 | Run the upstream English demo and measure it | M0-09 | done | #45 |
| M0-11 | Format diagnosis on the released model | M0-10, M0-05 | done | #53 |
| M0-12 | Japanese behavior of the frozen model | M0-09, M0-06 | done | #42 |
| M0-13 | Talker weight transplant audit | M0-09 | done | #38 |
| M0-14 | M0 gate review | M0-05, M0-07, M0-11, M0-12, M0-13 | done | #54 |
| M1-01 | Data schemas and manifest | M0-14 | done | #58 |
| M1-02 | Text generation with saved token IDs | M1-01 | done | #60 |
| M1-03 | TTS bake-off | M1-01 | done | #61 |
| M1-04 | TTS synthesis and voice bank | M1-03 | done | #63 |
| M1-05 | Alignment and token onsets | M1-04, M0-06 | done | #66 |
| M1-06 | Stream building on real timings | M1-05, M0-04 | done | #68 |
| M1-07 | Timeline composer | M1-06 | done | #70 |
| M1-08 | Mimi encoding, shards and reader | M1-07 | done | #72 |
| M1-09 | Quality gates | M1-08 | done | #79 |
| M1-10 | Single-turn sets and coverage sentences | M1-09 | done | #83 |
| M1-11 | Pilot dialogues | M1-09 | done | #84 |
| M1-12 | Talker model | M0-13 | done | #44 |
| M1-13 | Talker training loop | M1-12, M1-08 | done | #78 |
| M1-14 | Talker v0 runs | M1-13, M1-10, M1-11 | done | #87 |
| M1-15 | Listening viewer | M1-08 | done | #76 |
| M1-16 | M1 gate review | M1-14 | done | #89 |
| M1b-01 | Engine interface and fake engine | M0-01 | done | #25 |
| M1b-02 | LLM-jp-Moshi engine and offline replay | M1b-01, M0-09 | done | #40 |
| M1b-03 | Wire protocol and relay | M1b-01 | done | #33 |
| M1b-04 | Admission and ledger | M1b-03 | done | #36 |
| M1b-05 | Cloud deployment of the stack | M1b-02, M1b-04 | done | #47 |
| M1b-06 | Web client | M1b-03 | done | #37 |
| M1b-07 | Latency and billing measurement | M1b-05, M1b-06 | skipped | #130: the code; decision 0067: its checks run in M6-01 and M6-03 |
| M1b-08 | M1b gate review and optional soft launch | M1b-07 | done | decision 0068: approved, no soft launch; two conditions checked in M6 |
| M2-01 | Thinker wrapper | M1-16 | done | #91 |
| M2-02 | Stage 1-2 datasets and losses | M2-01 | done | #93 |
| M2-03 | Thinker trainer and checks | M2-02, M1-13 | done | #95 |
| M2-04 | Production data generation | M1-16 | done | #96 |
| M2-05 | Stage 1a and 1b runs | M2-03, M1-10 | done | #98 |
| M2-06 | Stage 2 run | M2-05 | done | #100 |
| M2-07 | Paper engine adapter (offline) | M2-06, M1-14, M1b-01 | done | #102 |
| M2-08 | M2 gate review | M2-07 | done | #104 |
| M3-01 | Two-channel collator and Eq. 9 loss | M2-08 | done | #106 |
| M3-02 | Stage 3a run | M3-01 | done | #108 |
| M3-03 | Stage 3b run | M3-02, M2-04 | done | #113 |
| M3-04 | Evaluator part 1 (E1, E3, E7) | M2-07 | done | #110 |
| M3-05 | M3 gate review | M3-03, M3-04 | done | #117 |
| M4-01 | Barge-in injection with heard-history consistency | M3-05 | done | #120 |
| M4-02 | Backchannel data | M4-01 | done | #121 |
| M4-03 | Stage 4a and 4b runs | M4-02 | done | #122: E4 stopped 0.73 at 1.44 s, E5 0.62; decision 0063 |
| M4-04 | Evaluator part 2 (E2, E4, E5) | M3-04 | done | #112 |
| M4-05 | Talker v1 | M2-04, M1-14 | done | #123 |
| M4-06 | M4 gate review | M4-03, M4-04, M4-05 | done | decision 0069: approved, E4 not met (0.73 at 1.44 s) |
| M5-01 | Evaluation sets and registry | M4-06 | skipped | replaced by `docs/plans/plan-v2.md` (M7-A1, M7-A2, M7-E1) |
| M5-02 | Full evaluation and baselines | M5-01 | skipped | replaced by `docs/plans/plan-v2.md` (M7-A1, M7-A2, M7-E1) |
| M5-03 | Improvement pass (optional) | M5-02 | skipped | replaced by `docs/plans/plan-v2.md` (M7-A1, M7-A2, M7-E1) |
| M5-04 | M5 gate review | M5-02 | skipped | replaced by `docs/plans/plan-v2.md` (M7-A1, M7-A2, M7-E1) |
| M6-01 | Paper engine in the live stack | M5-04, M1b-08 | waiting | #131, PR #132: measured on the model of M4 (decision 0070); the owner's session |
| M6-02 | Cost reduction experiments | M6-01 | done | decision 0066: none run |
| M6-03 | Load, cap and device tests | M6-01 | waiting | #135, PR #136: the owner's session |
| M6-04 | Release | M6-02, M6-03 | waiting | #140: prepared on `docs/M6-04-release`, which holds M6-01 and M6-03; the owner approves and deploys |
| M6-05 | Room tone under the served microphone | M6-01 | done | #143, PR #148: the floor is not the cause; decision 0071; the owner deploys |
| M6-06 | Conversations of several turns: cause and check | M6-05 | done | #144, PR #149: the voice is the cause; the nudge of decision 0072; training plan not started |
| M6-07 | Debug recording and the numbers of a conversation | M6-06 | done | #145, PR #150 |
| M6-08 | Conversation checks, end to end | M6-07 | done | #146, PR #151: levels 2 and 3 pass with the nudge; a real microphone is still untested |
| M7-00 | Plan v2 in the repository | M6-08 | done | #152, PR #177 |
| M7-A1 | Evaluation sets | M7-00 | done | #153, PRs #185, #186, #191, #195, #200, #203: 16 synthetic sets, the Common Voice sets (facts pruned to 51 dev and 45 sealed items), variants; two Open JTalk fact clips are left out of scores |
| M7-A2 | Baselines | M7-A1 | done | #154, PR #181 and the baselines' pull request: harness, and the baselines of the served model on the dev sets (`docs/reports/M7-A2-baseline-results.md`) |
| M7-A3 | A voice-diverse user side | M7-00 | doing | #155, PRs #180, #236, #250 (decisions 0107, 0123): the full build with 1,876 real Common Voice dialogues; 3b reads 42% real records, 4a 20%, 4b 17%; J-CHAT user turns are still open |
| M7-A4 | Barge-in data | M7-00 | done | #156, PR #182: 675 records with an overlap of 0.40 to 0.80 s (median 0.56 s), no new synthesis |
| M7-A5 | Mouth speed-up | M7-00 | done | #157, PR #187: step p99 86 to 59 ms with equal outputs (Mimi under CUDA graphs, own tick), trained parts swapped per session |
| M7-A6 | Co-location of the head | M7-A5 | done | #158, PR #211: head and mouth fit one H200 inside 80 ms, the head in slices between the mouth's steps (decision 0100) |
| M7-A7 | Gate 1: is the head worth it? | M7-A1 | done | #159: native mode 39/51 against the mouth's 0/51 on real speech after the recheck; gate 1 passes (decision 0082) |
| M7-A9 | Real conversations for timing and backchannels | M7-00 | doing | #160, PR #188: the converter, the hold-out and the talker bar; the dataset's authors have not yet approved the access request |
| M7-B1 | J-CHAT windows, codes and teacher representations | M7-A1 | done | #161, PRs #184, #194, #201: 981.7 h of training windows; their sentences rewritten by `retext` on 2026-12-09 (96,046 of 194,349 changed); cer-jchat-dev has the rule-2 texts of the same 270 windows (268 scored, 122 dialogues; old index kept as `index.v1.json`); the re-cut of the two mixed held-out parts (podcast-00018, podcast-00736) is still open |
| M7-B2 | Distill the ear from ear D | M7-B1 | done | #162, PRs #190, #209, #212: closed by decision 0098 (the ear comparison adopts nothing); the run of 16,000 updates is the Mimi-ear reference |
| M7-B5 | A streaming version of the native ear | M7-A7, M7-A5 | done | #202, PRs #204, #205, #206, #210: adopted, the ear is the student (decision 0099) |
| M7-B12 | The causal 24 to 16 kHz filter of the ear | M7-B5 | done | #213, PR #220 |
| M7-B6 | The thinker hears through the student | M7-B5 | done | #214, PR #224: step 0 through the trainer 19.9% / 29.6%; 120 s of room tone before a clip costs +5.8 points, so 1a and 1b read stream batches |
| M7-B7 | Window audio of ReazonSpeech, then Common Voice | M7-B5 | done | #215, PR #221: 26.9 h of ReazonSpeech windows with audio (81.5 h with the later archives); 15.5 h of Common Voice windows with audio in `saplex-data:/read-windows/common-voice/part-000..002` (6,000 windows, built 2026-12-10; a fourth part was removed to stay at the owner's about 15 h, decision 0102): **delete them at the end of the stage C run and record it** (#166) |
| M7-B9 | Record stages and their measures on the student | M7-B6, M7-B12 | done | #216, PR #226: stages 2 to 4b and their measures run on a student pack; 3b 5.12 s an update (Mimi 3.4 s), 92 GiB |
| M7-B10 | The engine runs the student | M7-B6, M7-B12 | done | #217, PR #229: step p99 51.5 ms (58.4 at worst, alone), 53.4 with the head; serving equals training within bf16 rounding, also after 10 minutes; Mimi packs bitwise unchanged |
| M7-B11 | Stage 1a on the student, short | M7-B6, M7-B7, M7-B1 | done | #218, PR #228: 1,000 updates with stream batches; no pack is worse on jchat-dev (rule 2, capped) and the pack of 750 is the lowest on cv-dev, so 1b starts from it unless M7-B8's base passes its own rule (decision 0103); the pull request waits for the merge |
| M7-B8 | The student once more, with read speech | M7-B11, M7-B7 | done | #219, PR #233 (code on branch `exp/M7-B8-student-read-speech`, PR #232 closed): neither file is lower on cv-dev (+1.74, +3.11); the base student stays (decision 0105) |
| M7-B3 | Gate 2: how much J-CHAT | M7-B2, M7-B5 | done | #163: closed without a run, decision 0099 is gate 2 |
| M7-B4 | Stage 1b on the new ear, guarded against memorization | M7-B11, M7-B9, M7-A3, M7-A2, M7-B5 | done | #164, PR #234: the new 1b of the streaming ear is `M7-B4/20261209T222420Z/model-001000.pt` (decision 0106): dev fact test v2 142 of 171, the Mimi 1b 22; hearing not worse than 1a |
| M7-C1 | Short runs of stages 3b-4b | M7-A4, M7-A3, M7-B4, M7-B10 | done | #165, PRs #239, #256, #258, #269, #270, #274, #275, #283, #310, #312: no fallback to the Mimi ear; C2 composes with arm 2's wide delay table (decision 0139) and trains with `held` 0.3 and thinking pauses at 0.20 (0143); the recipe is decision 0126 (`docs/reports/M7-C1-pause-arms.md`); $260 |
| M7-C8 | C2's data: the spec 03 fixes and more variety | M7-A3, M7-A4 | doing | set by the owner on 2026-12-10 on the audit (`docs/reports/M7-spec03-audit.md`): barge-in, backchannels and the real-voice share per spec 03; J-CHAT dialogues, barge-in variants, second compositions, new synthetic dialogues; the design is being made |
| M7-C2 | The run: stages 2 to 4b | M7-C1, M7-C8 | done | #166 (open until the Common Voice windows are deleted at the end of stage C): the pack is `M7-C2/20261214T000634Z`, the 4b without the real conversations (decision 0151; `docs/reports/M7-C2-run.md`) |
| M7-C3 | Control: the new ear with the data of M4-03 | M7-B4, M7-B9 | dropped | decision 0152: no code, model or later decision reads it |
| M7-C4 | Evaluation of the stage-C mouth, and the nudge | M7-C2, M7-C3 | done | #168, PRs #337, #348 and the report's: T1.0 without the nudge (decisions 0157, 0160); gate 4's shortfalls are known limits in `docs/reports/M7-C4-evaluation.md`; no noise suppression (0161); gates nothing |
| M7-C6 | Gate 3: release 1 | M7-C4 | skipped | #170: dropped by the owner on 2026-12-09 (one release, after stage D; the gate is M7-D5) |
| M7-D1 | The head's runtime | M7-A6, M7-A7 | done | #171, PR #225: confirmation rule, script between frames (decision 0101); a whole script is there 1.7-5.9 s after the turn, the first token at 0.7 s (see #172) |
| M7-D2 | Head data | M7-A3, M7-A7 | done | #172, PRs #248, #297, #309, #315 (decisions 0110, 0114, 0115, 0127): the `-c1` sets (full, two real, two recall; 1,850 records); no rebuild was owed: they were built on 2026-12-10 with the review fixes of #248 and #297, and #171's history fix was not adopted (0125); M7-D3 labelled them again with C2's 4b |
| M7-D3 | The head LoRA | M7-D1, M7-D2, M7-C2 | done | #173, PRs #245, #249 and the final run's: head pack `M7-D3/20261214T062358Z/pack.pt` on the C2 pack, bias 0, net off (decision 0162); Common Voice dev 32 of 51 right against 10 for the pack alone (native 39), delay 0.80 s delegated, step p99 53 ms (`docs/reports/M7-D3-head.md`) |
| M7-D4 | The page's switch | M7-D1 | done | #174, PRs #241, #243, #247, #251 (decisions 0112, 0122): the switch end to end; levels 2 and 3 with the head on and off ran on a temporary server with the provisional head pack; the page's texts as the owner set them |
| M7-C7 | The worker's cold start | M7-D4 | done | #253, PRs #263, #271, #282, #300, #303: the compiler's cache and the mouth ready first adopted (with the head 294-318 s to 120.5 s on a new host, 89.0 s on a warm one; identical tokens); in the window of 32-35 s the visitor who wants the head chooses to wait or to start without it, with server-side countdowns (the owner's design); the thinker read straight to the device; the memory snapshot adopted off by default (decision 0138); its start and restore on the deployed worker ride the owner's staging (decision 0163) |
| M7-C5 | Release preparation | M7-D3, M7-D4, M7-C7 | done | #169, PRs #240, #244, #354: one region (`us-west`, the owner's), `STALE_S` 1.5 s, sessions of 60 s, 20 s of silence (decisions 0113, 0120); on the final engine (fc19823): levels 2 and 3 answered 78/80 head on, 76/80 off, below 0.9 at one turn each, a known limit (decision 0167); load 20/20; the deployed load test, snapshot and devices in the owner's staging (decision 0163) |
| M7-D5 | The release gate | M7-D3, M7-D4, M7-C5 | done | #175, PRs #358 and the report's: gate 4 approved with known limits (decisions 0169, 0171, 0172); the candidate is the C2 mouth with the D3 head behind its switch; the head 0.686 of native mode, copy errors 0.200, E4 0.48 s later on the sealed designed voices; the mouth misses E1, E4, E2 placement and Common Voice E11 with the measurement items; 20 gate-4 lines; $80.98 (`docs/reports/M7-release-gate.md`) |
| M7-E1 | Final comparison from the logs | M7-D5 | done | #176: `docs/reports/M7-final.md`, paired from the logged result.json files with D5's rows; every empty cell with its reason |
| M7-E2 | fdb-ja: protocol, builder and scoring code | | done | #339, PR #340: the protocol frozen at main 4aa7e7b in `configs/eval/fdb_ja.json`, `saplex.eval.fdb` (decisions 0154, 0156); its review comes with E3's |
| M7-E3 | fdb-ja: the set, the adapters and the smoke runs | M7-E2 | done | #342, PRs #352 and #359: 800 items and the smoke set under a band-limited room tone, the real scorer and its calibration, the protocol frozen at 4f02ff8 (decisions 0164-0166, 0170; `docs/reports/M7-fdb-ja.md`) |
| M7-E4 | fdb-ja: the four other systems | M7-E3 | done | #360: LLM-jp-Moshi-v1, J-Moshi-ext, Haru-4B, GPT-Live-1 (and Haru-122B, PRs #362 and #368) 800 of 800 each on the set, silent and babble too, their calibration on the set as pinned; nothing of the systems scored (`docs/reports/M7-fdb-ja.md`) |
| M7-E5 | fdb-ja: ours, the scores and the report | M7-E4, M7-D5 | done | #364, PRs #365 and #370: ours 800 of 800 on the set, the seven systems scored, the calibration as pinned; the paired table in `docs/reports/M7-fdb-ja.md` |
| M7-L1 | Lemon: review and keep the pin current | | done | #343, Lemon's pull request #7: no defect in saplex-ja, 5 risks and 2 nits fixed in Lemon; the pin is ac416f1 (no serve, config or page change on main since); a later change moves the pin in its own task |
| M7-L2 | Lemon: the live check on the final engine | M7-L1, M7-D3, M7-C7 | done | #344, Lemon's pull request #10: `tools/live-check.mjs` ok three times in C5's container (decision 0163); Lemon pinned to fc19823, its waits 180 and 240 s (decision 0167) |
| M7-L3 | Lemon: every release value | M7-C4, M7-C5, M7-D5, M7-L2 | done | #345, Lemon's pull request #11: the model-side values in Lemon's `config/release.json` (commit c2aff5b, the C2 mouth, the D3 head, the compiled key, 134.5 s, `us-west`, snapshot off), the owner's env files cut to what only she knows; noise suppression off (decision 0161); Lemon pinned to c2aff5b |
| M7-L4 | Lemon: the owner's work cut to the minimum | M7-L1 | done | #346, Lemon's pull request #8 (one independent review): the volume copy, the origin guard in its own volume with `adopt`, the ledger's old rows listed, each owner step one command with `--dry-run`; L3 fills `config/release.json` |
| M7-L5 | Lemon: final pass | M7-D5, M7-L3, M7-L4 | done | #347, Lemon's pull request #12: the four owner docs at the release state, `release-ja.md` the one ordered checklist, every owner `--dry-run` run with stand-ins; levels at c2aff5b and Lemon bf680cd: 78/80 and 77/80, load 20/20, live check ok three times |
