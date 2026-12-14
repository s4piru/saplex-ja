# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-14, D3 done; C5 with L2 next, L4 and fdb-ja in flight

**State**
- Stage C is final. **The mouth: C2's pack `M7-C2/20261214T000634Z`** (decision 0151), **decoded at T1.0 without the
  nudge** (`{"nudge": 0, "silence_temperature": 1.0}`, decisions 0157 and 0160). Gate 4's shortfalls on the sets that
  are not sealed are known limits with their numbers in `docs/reports/M7-C4-evaluation.md` (E1 0.35; E4 0.70 of 60
  and 1.20 s; Common Voice turn 2 0.750, 0.882 without the measurement items; E2 placement 0.85-0.89). No run fixes one.
- **The head: `M7-D3/20261214T062358Z/pack.pt`** (step 1000, `provisional: false`), bias 0, the safety net off
  (decision 0162; `docs/reports/M7-D3-head.md`): Common Voice dev 32 of 51 right against 10 for the pack alone, 0.82
  of native mode, delegated delay 0.80 s, step p99 53-56 ms. Worker: `SAPLEX_HEAD=/runs/M7-D3/20261214T062358Z/pack.pt`
  on the C2 profile; plans: `--pack M7-C2/20261214T000634Z --head M7-D3/20261214T062358Z`, no `delegate`, no `net`.
- `configs/serve/profile_ja_live.yaml` still names M4-03's pack: C5 moves it to the C2 pack and C4's decoding.
- The release front end is Lemon, `s4piru/saplex-ja-lemon-demo` (decision 0158; tasks M7-L1 to L5; plan v2, "L1-L5").
  L1 is done (Lemon's pull request #7; pin ac416f1). Checkout: `scratchpad/lemon`; ours for reading: `scratchpad/wt/LREF`.
  The UI follows the model: a serve, config or page change here moves Lemon's pin and vendored snapshot in the same step.
- The microphone: Lemon's `micProcessing` gets echo cancellation on, gain control on, noise suppression off
  (decision 0161); set in L3. The public demo's month cap is $100 (decision 0159); one Modal environment, `main`.
- C5 and L2 run in one container (`scripts/check_live.py`); the deployed load test and the snapshot's start and
  restore are the owner's staging steps (decision 0163): the runs workspace has no Secret `saplex-demo`.
- Month's Modal total: $1,684.16 of $2,000 (2026-12-14 09:14 UTC); OpenAI $0 of $130. Forecast: near $1,800-1,845.

**In flight** (at most 3 agents; each reports once)
- C5 with L2 (Opus, xhigh): the profile on the C2 pack, levels 2 and 3 with the head on and off, 20 sessions, Lemon's
  live check and the cold start on the final engine; one independent review of its serve and check code; then
  Lemon's pin, snapshot and preparation times.
- L4 (Opus, xhigh): the owner's steps in Lemon (branch `feat/M7-L4-owner-steps`); one independent review, then the
  lead reads the diff and merges once Lemon's CI is green.
- E3 (Opus, xhigh): fdb-ja's set, adapters and smoke runs; then this part's single review of E2's and E3's code,
  then E4 (the four other systems, outputs and completeness only, budget allowing). Firewall: ours never runs on
  fdb-ja items and nothing is scored until M7-D5 is merged; M7-E5 then starts with no signal from the owner.

**Next, in order of priority:** plan v2 (C5; then the hand-over note before D5; D5 with `--gate 4`, the sealed sets
once, the head behind its switch, shortfalls as known limits); Lemon (L4 by D5; L3 and L5 after D5); fdb-ja (E4; E5
and E1 after D5).

**Still the owner's:** deploying anything public (Pages, the saplex-demo app), accounts and logins, the Turnstile
widget, secrets, the volume copy into the demo workspace, opening admission, deleting ledger rows, any budget or cap,
the page links, the release decision; pull requests #37 and #47 are never merged by the agent.

**Decisions since the last note:** 0153 (stage C final), 0154 and 0155 (stage E, fdb-ja; OpenAI's terms, $130), 0156
(fdb-ja's open numbers), 0157 (a clear improvement, accuracy first), 0158 (Lemon), 0159 ($100 a month), 0160 (the
pick), 0161 (no noise suppression), 0162 (the head: bias 0, no safety net), 0163 (C5 in one container).
