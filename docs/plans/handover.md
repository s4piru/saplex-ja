# Hand-over note (rewritten at each phase boundary; newest state only)

## 2026-12-14, the release kit is ready; fdb-ja's runs and scoring in flight

**State**
- **Gate 4 is approved with known limits** (decision 0172; `docs/reports/M7-release-gate.md`). The release candidate:
  the C2 mouth `M7-C2/20261214T000634Z` (T1.0, no nudge) with the D3 head `M7-D3/20261214T062358Z` (bias 0, net off)
  offered behind its switch, by the owner's decision (0171). The sealed sets were read once (20 lines of gate 4 in
  `/runs/M7-A1/used.jsonl`; decision 0169). Misses kept as known limits: mouth E1 0.35, E4 0.80-0.82 stopped, E2
  placement 0.77-0.84, Common Voice E11 0.860 (0.956 without the measurement items); head 0.686 of native mode on
  sealed Common Voice, copy errors 6/30, stops 0.48 s later on sealed designed voices after a delegation.
- **Plan v2's tasks are done:** C4, C5, C7, D3, D5, E1 (`docs/reports/M7-final.md`), L1 to L5. The release commit
  is main `c2aff5b`; Lemon (`s4piru/saplex-ja-lemon-demo`, main e789e14) pins it and holds every model-side value in
  `config/release.json` (revision, head path, compiled key `6b93bc8a6bacb048`, cold start 134.5 s, `us-west`, snapshot
  off); waits 180 / 240 s; noise suppression off (0161). At the release pair: levels 2 and 3 78/80 and 77/80, load
  20/20, Lemon's live check ok (`docs/reports/M7-C5-release.md`). No deployed load test (decision 0173).
- **The owner has the commands** (Lemon's `docs/release-ja.md`, "オーナーの操作の順番"): checkout on the release commit,
  accounts and the Turnstile widget, env files, the volume copy, `ops/gateway.sh adopt`, gateway then Pages staging,
  smoke and her own checks (voice, iPhone, Android), ledger rows, the release decision, production.
- **fdb-ja:** the protocol is frozen a second time at main 4f02ff8 (decisions 0164-0166, 0170: `multi_qa`, the room
  tone, the calibration systems, the real scorer). Ours runs on the set since D5's merge (main bd26033); Haru-122B
  (the Preview's NVFP4 build through `haru_vllm`, main 84369c8) is the seventh system.
- Month's Modal total: about $1,830 of $2,000 (2026-12-14, evening UTC); OpenAI under $20 of $130.

**In flight** (at most 5 agents since 2026-12-14; each reports once per step)
- E4 with E5 (Opus, xhigh): LLM-jp-Moshi-v1, Haru-4B, J-Moshi-ext, GPT-Live, `silent`, `babble` and our two systems
  on the 800 items (outputs and completeness); then the full-set calibration check first, the scoring of every
  system, `docs/reports/M7-fdb-ja.md`, costs, one PR.
- Haru-122B (Opus, xhigh): its full run (ceiling $15), then its docs PR; scored with the rest or in an addendum.

**Next:** merge fdb-ja's report; tell the owner in Japanese, in 3-5 lines of headline with the money spent. Nothing
else of plan v2 is open on the agents' side.

**Still the owner's:** every step of the release (deploys, accounts, secrets, the volume copy, opening admission,
ledger rows, budgets, page links, the release decision); pull requests #37 and #47 are never merged by the agent.

**Decisions since the last note:** 0164-0166 and 0170 (fdb-ja's second freeze), 0167 (C5's levels; Lemon's waits),
0168 (the copy trusts a file by its size), 0169 (the plain sealed sets, once), 0171 (the head ships), 0172 (gate 4),
0173 (no deployed load test).
