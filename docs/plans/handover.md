# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-14, C4 done; D3, Lemon and fdb-ja in flight

**State**
- Stage C is final. **The mouth: C2's pack `M7-C2/20261214T000634Z`** (decision 0151), **decoded at T1.0 without the
  nudge** (`{"nudge": 0, "silence_temperature": 1.0}`, decisions 0157 and 0160). Gate 4's shortfalls on the sets that
  are not sealed are known limits with their numbers in `docs/reports/M7-C4-evaluation.md` (E1 0.35; E4 0.70 of 60
  and 1.20 s; Common Voice turn 2 0.750, 0.882 without the measurement items; E2 placement 0.85-0.89). No run fixes one.
- The release front end is Lemon, `s4piru/saplex-ja-lemon-demo` (decision 0158; tasks M7-L1 to L5, issues #343 to
  #347; plan v2, "L1-L5"). Checkout: `scratchpad/lemon`; our reference checkout: `scratchpad/wt/LREF`. The UI follows
  the model: our interfaces never change for Lemon; a serve change here moves Lemon's pin and vendored snapshot.
- The microphone: Lemon's `micProcessing` gets echo cancellation on, gain control on, noise suppression off
  (decision 0161); set in L3.
- The public demo's month cap is $100 (`SAPLEX_MONTH_CENTS=10000`, decision 0159); one Modal environment, `main`.
- Month's Modal total: $1,677.12 of $2,000 (2026-12-14 08:42 UTC); OpenAI $0 of $130. Forecast: near $1,810-1,850.
- The Common Voice window audio of stage C is deleted (2026-12-14 08:42 UTC; `held.json` stays).

**In flight** (at most 3 agents; each reports once)
- D3 (Opus, xhigh): the final head run `M7-D3/20261214T062358Z` on the C2 pack; step 2 measures against the pack at
  T1.0 without the nudge, then its report and one pull request (Part of #173); one independent review before merging
  if it changed train, eval, data or serve code. Only a defect stops D. Hand-over note again when D3 is done.
- E3 (Opus, xhigh): fdb-ja's set, adapters and smoke runs; then this part's single review of E2's and E3's code,
  then E4 (the four other systems, outputs and completeness only, budget allowing). Firewall: ours never runs on
  fdb-ja items and nothing is scored until M7-D5 is merged; M7-E5 then starts with no signal from the owner.
- L1 (Opus, xhigh): the review of Lemon's pull requests #1-#6 against our code and the fixes (branch
  `fix/M7-L1-review` in Lemon); the lead reads the diff and merges once Lemon's CI is green.

**Next, in order of priority:** plan v2 (D3's report; C7's rest; C5 with L2's live check and the cold start on the
final engine; D5 with `--gate 4`, the sealed sets once, shortfalls as known limits); Lemon (L4 by D5; L3 and L5
after D5); fdb-ja (E4; E5 and E1 after D5).

**Still the owner's:** deploying anything public (Pages, the saplex-demo app), accounts and logins, the Turnstile
widget, secrets, the volume copy into the demo workspace, opening admission, deleting ledger rows, any budget or cap,
the page links, the release decision; pull requests #37 and #47 are never merged by the agent.

**Decisions since the last note:** 0153 (stage C final), 0154 and 0155 (stage E, fdb-ja; OpenAI's terms, $130), 0156
(fdb-ja's open numbers), 0157 (a clear improvement, accuracy first), 0158 (Lemon), 0159 ($100 a month), 0160 (the
pick), 0161 (no noise suppression).
