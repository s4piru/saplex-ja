# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-14, before D5; C5's checks done, fdb-ja's second freeze in flight

**State**
- Stage C is final. **The mouth: C2's pack `M7-C2/20261214T000634Z`** (decision 0151), **decoded at T1.0 without the
  nudge** (`{"nudge": 0, "silence_temperature": 1.0}`, decisions 0157 and 0160). Gate 4's shortfalls on the sets that
  are not sealed are known limits with their numbers in `docs/reports/M7-C4-evaluation.md` (E1 0.35; E4 0.70 of 60
  and 1.20 s; Common Voice turn 2 0.750, 0.882 without the measurement items; E2 placement 0.85-0.89). No run fixes one.
- **The head: `M7-D3/20261214T062358Z/pack.pt`**, bias 0, the safety net off (decision 0162;
  `docs/reports/M7-D3-head.md`). Plans: `--pack M7-C2/20261214T000634Z --head M7-D3/20261214T062358Z`.
- **C5 on the final engine** (main fc19823; `scripts/check_live.py`, `scripts/check_release.py`; report
  `docs/reports/M7-C5-release.md`): load test 20 of 20 (10 head on, 10 off); Lemon's live check passed three times
  (direct, smart, smart while the head was building); cold start at worst 102 s to `ready`, 134.5 s to the head
  built, with the compiler cache `/runs/compiled/6b93bc8a6bacb048.bin`. Levels 2 and 3 miss 0.9 at every turn by one
  conversation per miss (16 conversations a run: 78 of 80 turns answered with the head on, 76 of 80 off; p50 passes):
  a known limit for D5, no rerun (decision 0167). Lemon waits 180 s (direct) and 240 s (smart).
- The release front end is Lemon, `s4piru/saplex-ja-lemon-demo` (decision 0158). L1 and L4 are done (Lemon's pull
  requests #7, #8, #9; the volume copy trusts a file of the same size already in the demo workspace, decision 0168).
  Checkout: `scratchpad/lemon`. A serve, config or page change here moves Lemon's pin and snapshot in the same step.
- The microphone: Lemon's `micProcessing` gets echo cancellation on, gain control on, noise suppression off
  (decision 0161); set in L3. The public demo's month cap is $100 (decision 0159); one Modal environment, `main`.
- The deployed load test, the snapshot's start and restore and the phone checks are the owner's staging steps
  (decision 0163): the runs workspace has no Secret `saplex-demo`. L5 hands them over as one command each.
- Month's Modal total: $1,696.37 of $2,000 (2026-12-14, after C5); OpenAI $0 of $130. Forecast: D5 $25-60, fdb-ja
  $40-75, Haru-122B $30-100 (waits for January if the month cannot hold it): about $1,790-1,930.

**In flight** (at most 3 agents; each reports once per step)
- C5 with L2 (Opus, xhigh): its last step, the docs pull request here and Lemon's pin, snapshot and wait times.
- D5 (Opus, xhigh): the gate's plan files and a dry run on dev sets (stop 1: one independent review, then merge);
  the sealed sets once with `--gate 4`, head off and on (stop 2: the lead decides the gate); the report
  `docs/reports/M7-release-gate.md`.
- E3 (Opus, xhigh), fdb-ja's second freeze: the scenario `multi_qa`, the played timeline of GPT-Live, the pause
  scenario rebuilt, the room tone, the calibration systems `silent` and `babble`, Haru-122B's configuration (decisions
  0164-0166); then one narrow review, the merge (tell the owner in one line: the protocol is frozen again), and E4.
  Firewall: ours never runs on fdb-ja items and nothing is scored until M7-D5 is merged.

**Next, in order of priority:** plan v2 (D5); Lemon (L3: `config/release.json` with the release commit, the
revision, the head's path, the cold start, the compiled key and `micProcessing`; L5: docs at the release state and
the owner's commands in at most 10 lines of Japanese); fdb-ja (E4 now; E5 by itself once D5 is merged, the
calibration systems checked first; Haru-122B when the month holds it); E1 (`docs/reports/M7-final.md`) after D5.

**Still the owner's:** deploying anything public (Pages, the saplex-demo app), accounts and logins, the Turnstile
widget, secrets, the volume copy into the demo workspace, opening admission, deleting ledger rows, any budget or cap,
the page links, the release decision; pull requests #37 and #47 are never merged by the agent.

**Decisions since the last note:** 0164-0166 (fdb-ja's second freeze, on its branch), 0167 (C5's levels are a known
limit; Lemon's wait times), 0168 (the volume copy trusts a present file by its size).
