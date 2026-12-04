# M0 gate review

Written on 2026-12-04 (UTC) by the coding agent. Nothing ran on a GPU for this report and no cloud job was started:
every number is taken from the file named next to it, or from a command under "Commands and revisions".

## In short

**Verdict: approved on 2026-12-04 by the coding agent under the owner's delegation of that day (point 3); the owner
can overturn it.** The approval holds only if the CI check `check` of the pull request that carries this report is
green: that run is the first one in which invariant I12 runs in CI. The full verdict, with what the approval
covers and what it does not, is the last section.

| # | Gate condition (`docs/guide/M0.md`) | Value | Result | Next step |
|---|---|---|---|---|
| 1 | M0-02..05 tests pass in CI (invariants I1-I12 of spec 02) | I1 to I11: 101 tests in `tests/stream/`, all in `make check`, none skipped. I12: 2 tests, which CI never ran before this branch; they run in the job `check` from this branch on (`docs/decisions/0024-upstream-check-in-ci.md`) | pass, on the green check of this pull request | none |
| 2 | English demo runs in real time on an H200 | three paced sessions: frame time p90 65.4 to 72.3 ms of a frame of 80 ms, real-time factor at p90 0.82 to 0.90 (`docs/reports/M0-10-english-baseline.md`) | pass | the stricter gate of M6 is not met by these sessions: risk R15, measured on our engine in M2-07 |
| 3 | This report lists every [Inferred] item with its measured value or "still unknown" | 16 items in three spec files: 3 measured or read from the code, 2 measured in part, 11 still unknown: 8 with the task that settles them, 3 that no task can settle (items 1, 11, 12) | pass | the tasks named in the table |
| 4 | Defaults decided: long_gap, content_mask, host memory and cold start used in the cost model | `"ss_se"`; on; 8 cores and 128 GiB ($6.39 an hour); 3.5 minutes | pass | none |

What the owner should know before reading on:

- **Money.** $4.24 is billed in December, where $65 were planned for the six tasks that are finished. The open
  tasks of tranche 1 are planned at $320. Within the owner's limit of $90 for the month, the planned amounts fit
  up to M1-09 ($59.24 at most); a GPU job of M1-10 ($40) starts only if the month's total plus the most that job
  can cost stays within $90, and M1-11 and M1-14 follow the same rule ("Money").
- **The cost model went up by $31** (expected total about $1,860, was $1,830) with the measured host of the H200
  and the A10 for the baseline demo. No planned amount of a task changed ("Cost model").
- **Five results contradict the plan** and none of them is a gate condition of M0; four are carried as a risk
  and the fifth as an open measurement of the gate of M1, each with a named measurement ("Contradictions with
  the plan").
- **Twelve decisions were made under the delegation** (records 0013 to 0024) and this approval is the thirteenth
  (0025). Each can be overturned ("Decisions made under the owner's delegation").
- **Still the owner's**: the deployment of the demo stack (issue #19), tranche 2, every license, the listening
  backlog (issue #51) ("Open points that the gate does not close").

## Purpose

The gate review of milestone M0 (`docs/guide/M0.md`, task M0-14): for each gate condition the value, pass or
fail and the next step; every [Inferred] item of the specs with what M0 measured; the cost model recomputed with
the measured host and cold start; the spend so far and the spend plan for the rest of tranche 1.

## Commands and revisions

| What | Command or source | Result |
|---|---|---|
| Revisions | `main` at `5bbeeda`; this branch at `8af1cd1` before the commit of this report | |
| Default tests | `make check` (Python 3.12.8, macOS arm64, the environment of `make setup`) | `743 passed, 14 skipped, 62 deselected`; the 14 skipped need `modal`, `torch`, `soundfile` or `tokenizers` and none is in `tests/stream/` |
| Stream tests | `pytest tests/stream` | `101 passed, 2 deselected`: 22 in `test_grammar.py`, 52 in `test_planner.py`, 21 in `test_builder.py`, 6 in `test_barge_in.py`; the 2 deselected are `test_upstream.py` |
| I12 | `git submodule update --init`, `python -m pip install -e ".[upstream]" --extra-index-url https://download.pytorch.org/whl/cpu`, `pytest -m upstream` (torch 2.8.0) | `2 passed, 1 skipped, 816 deselected`; `make doctor` exits 0 |
| CI definition | `.github/workflows/ci.yml`, `Makefile`, `[tool.pytest.ini_options]` of `pyproject.toml` | job `check`: `make setup`, `make check`, then the submodule, the extra `upstream` and `pytest -m upstream` |
| [Inferred] items | `grep -n "\[Inferred\]" docs/spec/*.md`, and the same on the bootstrap commit `2d278b1` | tags in specs 00, 02 and 04 and in `design-plan.md`; none in specs 01, 03, 05, 06, 07, 08 |
| Bill | `modal billing report --for 'this month' --resolution d --show-resources --tag-names task --json`, read at 03:21 UTC on 2026-12-04 | 138 rows on two days, $4.2406 |
| Prices | `locks/prices.json` (2026-12-03), summed per host as `tests/test_locks.py` does | the tables of "Cost model" |
| Planned amounts | `budget_usd` in `tasks/tasks.json` | the tables of "Money" |
| Authors' code | `third_party/awaken` at `a83ed751d316e8d94302dd6e8b4362f341399e91`, read only | the input layout ("The [Inferred] items") |

Not done for this report: the state of CI on GitHub was not read (the task ran without `gh`). That the tests
pass in CI is shown by the check of this pull request, which runs all of them on this branch.

## The four gate conditions

### 1. M0-02..05 tests pass in CI (I1 to I12)

CI is one job, `check`, on Python 3.11 (`.github/workflows/ci.yml`). Until this branch it ran `make setup` and
`make check` on a checkout without submodules. `make check` is `ruff` and `pytest -q`, and pytest deselects the
markers `gpu`, `upstream` and `moshi` (`pyproject.toml`).

| Invariant (spec 02) | Test | In `make check` | What it covers, and what it does not |
|---|---|---|---|
| I1 `replay` accepts every built sequence | `test_builder.py`: `check` in `test_i1_i5_i6_fuzz_of_4000_random_turns` and in `test_i8_...` | yes | every turn that the builder returns in the fuzz (more than 1,500 of 4,000) and 240 turns with one gap |
| I2 frame 0 is (IGNORE, SS) | `test_grammar.py::test_i2_frame_0_is_ignore_ss` | yes | the legal frame and three illegal ones |
| I3 SE, then one forced EPAD | `test_grammar.py::test_i3_se_is_followed_by_one_forced_epad_frame` | yes | the feed and `replay`, with four broken variants |
| I4 `pause_m` takes m+1 frames | `test_grammar.py::test_i4_pause_m_occupies_m_plus_1_frames`, `test_builder.py::test_pause_run_matches_the_state_machine` | yes | every m from 0 to 12 |
| I5 contiguous frames, tokens in order | `test_builder.py`: `check` and the fuzz | yes | as I1 |
| I6 no token more than `lag_tok` late | the fuzz (`t - r <= 2`), `test_planner.py::test_limits_prices_and_reasons` | yes | the fuzz draws wanted frames that never fall, so the raising of `real` is covered by `test_a_later_token_never_wants_an_earlier_frame` only |
| I7 the planner terminates | `test_planner.py::test_i7_the_planner_terminates_on_the_v11_oscillation_case` | yes | the named case, and the 7,000 random turns of the two fuzz tests return; "every input" is not a thing a test can show |
| I8 gaps of 1 to 60 frames, both encodings | `test_builder.py::test_i8_gaps_of_1_to_60_frames_are_legal_in_both_encodings` | yes | 60 gaps x 2 encodings x with and without a real silence; 13, 14, 26, 27 and 40 are among them |
| I9 empty input and an early turn are rejected | `test_builder.py::test_i9_...`, `test_planner.py::test_i9_empty_input_is_rejected_with_a_reason` | yes | both reasons |
| I10 a barge-in cut leaves a legal sequence | `test_barge_in.py::test_i10_fuzz_of_random_cut_points_on_random_turns` and five cases | yes | 3,000 random cuts, each of the five outcomes more than 100 times |
| I11 a turn without EPAD is rejected | `test_grammar.py::test_i11_a_turn_without_epad_is_rejected_by_replay` | yes | the one sequence |
| I12 `Feed` equals the authors' `EventFeed`; built timelines pass their `validate_stream` | `test_upstream.py` (2 tests, marker `upstream`) | **no**: deselected, and it needs the submodule and torch | 10,004 frames compared, 1,000 timelines (`docs/reports/M0-05-upstream.md`); 20 ids, not the vocabulary |

- **I1 to I11**: covered by tests that the default run executes. None of the 14 skipped tests of `make check` is
  in `tests/stream/`, so no invariant hides behind a missing extra.
- **I12 did not run in CI.** The M0-05 report says so and leaves the choice to the owner. Decided under the
  delegation (`docs/decisions/0024-upstream-check-in-ci.md`): the job `check` now, after `make check`, fetches
  the submodule, installs the extra `upstream` with the CPU wheel of torch and runs `pytest -m upstream`.
  `make setup` and `make check` are unchanged and still run without the submodule and without torch, as on a
  fresh clone; no test was changed, and the default install has no new dependency.
- **What is proven and what is not.** Locally the two tests pass on Python 3.12.8 and macOS. On Linux with Python
  3.11 they have never run; a dry run of pip there resolves `torch 2.8.0+cpu`. The first such run is the check of
  this pull request. A red check there means this condition fails, and the pull request is not merged
  (`CLAUDE.md`).
- The plan asks that these tests were done "before any GPU is used" (section 3). M0-05 was merged at 12:45 UTC on
  2026-12-03 (pull request #35) and the first GPU run of the project started at 16:12 UTC (M0-13, run
  `20261203T161239Z`).

Result: **pass**, on the green check of this pull request. Next step: none.

### 2. English demo runs in real time on an H200

Source: `docs/reports/M0-10-english-baseline.md`, the three cold starts of the full run (`20261203T162915Z`). The
terms question did not arise: the owner allowed the upstream weights for private verification.

| Measure | Value in the three paced sessions (44 to 47.5 s each) | Against |
|---|---|---|
| Frame time p50 | 62.79 to 68.94 ms | a frame of 80 ms |
| Frame time p90 | 65.35 to 72.31 ms | 80 ms; the authors state 52.6 ms |
| Frame time p99 | 72.69, 80.63 and 77.21 ms | 80 ms: one session is above it |
| Real-time factor at p90 (`rtf_p90`) | 0.833, 0.817 and 0.904 | 1 |
| Frames above 80 ms | 5 of 568, 7 of 550, 3 of 592 | |
| Largest queue of input frames | 3, 3 and 6; empty again from frame 42, 39 and 82 | |
| The agent's speech | English that says what the thinker wrote: word error rate 16.0% by a recognizer over the six sessions | no human listened |

- "Real time" is read here as the plan's item P0-2 measures it (frame time p90, a conversation that works): the
  engine computes a frame faster than a frame lasts at p90 in every session, and the queue that builds up two
  seconds into a session empties again.
- Against a stricter reading it does not hold everywhere, and this is stated, not smoothed: one session has a p99
  of 80.63 ms; every paced session has a stall near frame 25 (one frame of 219 to 392 ms); in the third start 14
  frames were answered more than 400 ms late, which our relay would end as `stale`. The offline sessions, which
  drive the same engine without the authors' server, have no such stall (`docs/decisions/0020-late-frame.md`).
- No live conversation was held. The sessions are replays of the authors' three demo recordings at real-time
  pace; the owner decided not to talk to the demo and not to listen ("The owner's own decisions").
- The gate of M6 (p95 <= 68 ms, p99 < 80 ms) is another gate and is not met by these sessions (p95 68.31, 67.52
  and 73.44 ms). See "Contradictions with the plan".

Result: **pass**. Next step: M2-07 measures our own engine (risk R15).

### 3. Every [Inferred] item

The table is under "The [Inferred] items". Result: **pass**. Next step: the task named in each row.

### 4. Defaults decided

| Default | Value | Decided by | Where it is written |
|---|---|---|---|
| `long_gap` | `"ss_se"`: a silence above 13 frames inside a turn is an `SS ... SE` event | `docs/decisions/0022-long-gap-default.md`; the released model showed no such gap (0 of 507), so the convention stays unknown | spec 02, "One turn"; the default of `build_agent_turn` in `src/saplex/stream/builder.py` |
| `content_mask` | on | the rule of design-plan 4.4 (off at 2% or less): 59 of 250 replies (23.6%) have a disallowed character without the mask (`docs/reports/M0-12-japanese.md`, "The decision"); 57 of 250 with the zero allowed (`docs/decisions/0015-zero-in-charset.md`) | design-plan 4.4, 2.4 (D10), 15 (item 8), Appendix B |
| Host of the H200 in the cost model | 8 cores and 128 GiB, $6.39 an hour | measured: the load holds 119.5 to 120.2 GiB at its peak and keeps about 8 cores busy (`docs/reports/M0-10-english-baseline.md`); 119.9 GiB when the thinker is loaded alone (`docs/reports/M0-12-japanese.md`) | spec 07, "Cost model"; spec 08; design-plan 9.4, 10.2 and, since this branch, 10.3 |
| Cold start in the cost model | 3.5 minutes for the H200: the slowest of 159.0, 163.5 and 209.5 s | measured (`docs/reports/M0-10-english-baseline.md`) | spec 07, "Cost model"; design-plan 9.4 |
| Operating mode | on demand | `docs/decisions/0021-operating-mode.md` | spec 07, "Limits" |
| GPU of the baseline demo | A10 (4 cores, 16 GiB), $1.31 an hour | `docs/decisions/0014-baseline-demo-gpu.md`: a frame takes 48.1 ms there and 77.5 ms on the L4 (`docs/reports/M1b-02-baseline.md`) | spec 07, "Cost model" |

Not decided by M0, and used as assumptions: the cold start of the baseline (about 2 minutes; M1b-05 measures it)
and the 8 minutes of the reductions 1 and 2 of design-plan 9.4 (M6-02). A host of the H200 with less than 128 GiB
was not tried.

Result: **pass**. Next step: none.

## The [Inferred] items

Every tag `[Inferred]` in `docs/spec/` (specs 00, 02 and 04 and `design-plan.md`; specs 07 and 08 have none),
and the one that an earlier task of M0 already replaced. Two lines of spec 00 and five of the plan hold the tag
without being items: the definition of the tag, section 1.3, the gate of M0, the row of P0-3 and a review record.

| # | Place | What was assumed | Measured in M0 | State | Settled by |
|---|---|---|---|---|---|
| 1 | spec 02, "One turn"; design-plan 4.3.2 | a gap above 13 frames inside an utterance is `SS ... SE` after a real silence, chained pauses otherwise | no such gap in 507 gaps of six sessions, the longest has 11 frames (`docs/reports/M0-11-format.md`) | still unknown; default `"ss_se"` (0022) | no task: it needs a session of the released model with a long silence inside a sentence, and those weights are used in M0 only (spec 08) |
| 2 | spec 04, "Components"; design-plan 4.2 | audio adapter: embeddings N(0, 0.02), default Linear | nothing: a released checkpoint holds trained values, not initial ones | still unknown (starting value) | M2-05, with its 32-example overfit test |
| 3 | spec 04; design-plan 4.2 | `pin`: rows other than PAD start as the mean of the embeddings | nothing | still unknown (starting value) | M2-06 |
| 4 | spec 04; design-plan 4.2 | `pout`: rows start as the mean of the LM head rows | nothing | still unknown (starting value) | M2-06 |
| 5 | spec 04, "Loss"; design-plan 6.1 | loss weights: PAD 0.3, SS and SE 1.5, word pieces 1.5 then 1.0, pause 1.0 | nothing | still unknown (starting value) | M3-02 |
| 6 | spec 04, "Loss"; design-plan 6.1 | the KL vocabulary is renormalized without the 17 special rows | nothing | still unknown | M3-01 |
| 7 | design-plan 4.3.3 and 5.5 ("Response delay") | `se_offset`: median 2 (0 to 6) after a clear ending, median 6 (3 to 12) after a trailing one | 8 to 11 frames, median 10, over 24 turns of our six replays; in the authors' own recordings of the same conversations the agent is a median 7.5 frames earlier (`docs/reports/M0-11-format.md`) | measured in part: undetermined for the released model in general; our starting values stay (0023) | M3 (plan item P3-5) |
| 8 | design-plan 4.3.3 | the turn ends with SS on the frame after the last token; the first token comes 2 frames after SE | 33 of 33 and 39 of 39 (`docs/reports/M0-11-format.md`) | measured; marked in this branch | - |
| 9 | design-plan 4.3.3; spec 02 | audible delay `(se_offset + 6) x 80 ms` | ours by construction; the released model has `(se_offset + 9) x 80 ms`, its first sound comes 6 frames after the first token of a turn | measured in part: our talker is not trained yet | M1-14 (frames from the first token of a turn to its first sound) |
| 10 | design-plan 4.3.4; spec 04, "Input layout" | `<\|im_start\|>system\n{persona}<\|im_end\|>\n` prefilled as token embeddings, then one position per frame | read from the authors' code for this report: the engine prefills the persona file verbatim through the token embedding, and the framing is in the file (`serving/realtime/thinker.py` L24-27, `inference/thinker/engine.py` L170 and L208-252, `tests/test_engine.py` L26, `tests/test_thinker.py` L62 and L72) | settled as [Code] in this branch; the released `persona.txt` itself was not read | M2-07 writes our persona file with the framing |
| 11 | design-plan 4.3.5 | in the paper's convention the token sits at the audio frame in the thinker's training stream | not observable in output: at run time the token lies a median 3 frames before its sound inside a turn (300 group heads), which both conventions predict | still unknown | no task: the training code is not published (plan item P0-9, asking the authors, is optional and was not done) |
| 12 | design-plan 4.5 | how the authors reduced the talker's layers | nothing; our four candidates were audited instead, every key explained (`docs/reports/M0-13-talker-keys.md`) | still unknown | no task: M1-14 chooses among A to D by measurement |
| 13 | design-plan 4.5, item 6 (tag at the bootstrap commit) | candidate D adds about 16 GB and fits the 141 GB of an H200 "on paper" | D peaks at 16.2 GiB; next to 112 GiB that stand for the thinker 129.2 of 139.8 GiB are in use; a step takes 14.5 ms at p99 (`docs/reports/M0-13-talker-keys.md`) | measured, tag replaced in M0-13; next to the real thinker it is derived only (128.3 of 150.1 GB with the Japanese persona) | M2-07 |
| 14 | design-plan 5.2 | agent replies are sampled with temperature 0.7 and top-p 0.9 | nothing: the probe of M0-12 wrote greedily | still unknown (starting value) | M1-02 |
| 15 | design-plan 5.5 ("Next user utterance") | 0.3 to 1.5 s after the agent's audio ends; 5% long silences of 2 to 4 s | nothing | still unknown (starting value) | M1-07, tuned in M3 |
| 16 | design-plan 6.3 | the training procedure of candidate D (steps and learning rates) | nothing | still unknown (starting value) | M1-14 |

Counted by state: 3 measured or settled (8, 10, 13), 2 measured in part (7, 9), 11 still unknown, of which 3 have
no task because nothing we may run can show them (1, 11, 12).

Guesses that carry no tag and that M0 replaced: the host and the cold start of the H200 (condition 4), the peak
of GPU memory (127.4 GiB on the device, where the authors state about 112 GB), the token density with the
official tokenizer (0.579 tokens per mora, `docs/reports/M0-07-density.md`), the default of the content mask.

**A gap of the kit.** The plan's item P0-3 (read `persona.txt`, `talker_canon.json` and `default.yaml`, and settle
section 4.3.4) had no task in `docs/guide/M0.md`, and no report covers it. Item 10 above closes the part that the
code repository holds. `persona.txt` and `talker_canon.json` belong to the weight release and were not read; our
persona and our canonicalizer table are our own, so nothing waits for them. The plan's row of P0-3 says so now.

## Cost model

Recomputed from `locks/prices.json`: an hourly price is 3600 times the unit prices summed over the host, rounded
to the cent, as `tests/test_locks.py` checks them.

| Input | Before | Now | Source |
|---|---|---|---|
| H200, per hour | $5.88 (8 cores, 64 GiB) | $6.39 (8 cores, 128 GiB) | `docs/reports/M0-10-english-baseline.md` |
| Cold start of the H200 | about 8 minutes | 3.5 minutes (slowest of three) | the same |
| Baseline demo | L4, $1.06 | A10, $1.31 | `docs/decisions/0014-baseline-demo-gpu.md` |
| Operating mode | on demand or opening hours | on demand | `docs/decisions/0021-operating-mode.md` |

**A visit of the demo** (spec 07, `P x (t_cold + 6) / 60` and `P x 3 / 60`). These rows were already in spec 07
and in design-plan 9.4; they were computed again and stand.

| Configuration | P | Cold start | Isolated visit | Back-to-back | Visits for $100 |
|---|---|---|---|---|---|
| Paper engine on the H200, as assumed before M0 | $5.88 | 8 min | $1.37 | $0.29 | 72 / 340 |
| Paper engine on the H200, measured | $6.39 | 3.5 min | $1.01 | $0.32 | 98 / 312 (spec 07 rounds to about 99 / 310) |
| Baseline on the A10 | $1.31 | 2 min, assumed | $0.17 | $0.07 | 572 / 1,526 |
| Baseline on the L4 (not used) | $1.06 | 2 min, assumed | $0.14 | $0.05 | 707 / 1,886 |

On demand, every GPU second belongs to a lease, so the caps of the ledger bound the spend; no warm hours enter
the model.

**Development cost** (design-plan 10.3, USD). The three rows that name H200 hours and the 20 hours of the
baseline demo change; the other rows have no changed input.

| Item | Hours | Low / expected / high before | Now |
|---|---|---|---|
| M0 verification | 6 / 8 / 10 of H200 | 35 / 47 / 59 | 38 / 51 / 64 |
| Data generation | not stated per GPU | 165 / 280 / 440 | unchanged |
| Thinker training | 52 / 92 / 132 of B200 at $8.89 | 462 / 818 / 1,174 | unchanged |
| Talker training | 30 to 40 | 107 / 143 / 207 | unchanged |
| Evaluation | 20 / 25 / 32 of H200, and $10.6 for the baseline models | 128 / 158 / 199 | 138 / 170 / 215 |
| Demo development and testing | 20 on the baseline GPU, and 6 / 10 / 15 of H200 | 56 / 80 / 109 | 65 / 90 / 122 |
| Contingency (20%) | | 191 / 305 / 438 | 195 / 310 / 444 |
| **Total** | | 1,144 / 1,831 / 2,626 (about 1,140 / 1,830 / 2,630) | 1,170 / 1,862 / 2,666 (about 1,170 / 1,860 / 2,670) |

- The old table comes out of the same computation with $5.88 and the L4, which is the check that the rows were
  read correctly, except the high case of the thinker row: 132 hours x $8.89 are 1,173.48 where the plan has
  1,174 (the unrounded price, $8.8924, gives 1,173.80). That row has no changed input and is kept as the plan
  has it, and the contingency and the total of the high case (438 and 2,626 before, 444 and 2,666 now) follow
  from it; the computation alone gives 437 and 2,624 before, and 2,665 now. The plan does not give the 25 hours
  and the $10.6 of the evaluation row; they are the values with which its three figures come out.
- **The "$16 to $29" of the M0-10 work holds**: 32 and 57 H200 hours (6 + 20 + 6 and 10 + 32 + 15) times $0.51
  are $16.32 and $29.07, and 43 hours in the expected case are $21.93. That is before the contingency. With the
  A10 (20 hours x $0.25 = $5.00) and the contingency of 20% the totals of the table rise by $26, $31 and $40.
  Unrounded the rise is $25.58, $32.32 and $40.88, because the rows of 10.3 are rounded to the dollar before
  they are summed; $32.32 is the figure that the tranche table below divides.
- **Not recomputed, and why.** Reply generation is planned on an H100 or A100 and loads the thinker the way the
  probe of M0-12 did, which held 119.9 GiB of host memory on an H200 (`docs/reports/M0-12-japanese.md`). So its
  host is expected to cost $0.51 an hour more than planned; that is not measured on those GPUs. The plan does
  not state those hours.
- **The M0 row is an estimate that the bill has passed**: 6 to 10 H200 hours were planned and M0-09 to M0-13 were
  billed $4.04. The row is kept as the plan had it, at the new price.

**Tranches** (spec 08; expected case with the contingency).

| Tranche | Before | Now | Where the increase comes from |
|---|---|---|---|
| 1 | about $460 | about $470 | 8 H200 hours of M0 ($4.08) and 20 hours on the A10 ($5.00), times 1.2: $10.90 |
| 2 | about $790 | about $800 | half of the 25 H200 hours of the evaluation ($6.38), times 1.2: $7.65 |
| 3 | about $580 | about $590 | the other half ($6.38) and the 10 H200 hours of the demo ($5.10), times 1.2: $13.77 |
| Sum | $1,830 | $1,860 | $32.32 |

The plan does not say how its three allowances divide the rows of 10.3, so the allocation above is this report's:
an increase goes to the tranche whose scope names the hours, and the evaluation is split evenly between its two
passes. **The new figures are the model's estimate and authorize nothing**: the planned amount of every task is
unchanged, and the approval below is bounded by those amounts and by the earlier $460.

## Money

**Planned against billed** (`docs/reports/costs.md`; the bill was read again for this report).

| Task | Planned USD | Billed USD in `costs.md` | The bill at 03:21 UTC on 2026-12-04 |
|---|---|---|---|
| M0-09 | 5 | 0.14 | 0.1394 |
| M0-10 | 25 | 2.49 | 2.4898 |
| M0-11 | 10 | 0.03 | 0.0340 |
| M0-12 | 15 | 0.90 | 0.8974 |
| M0-13 | 5 | 0.48 | 0.4751 |
| M0 in all | 60 | 4.04 | 4.0357 |
| M1b-02 | 5 | 0.20 | 0.2015 |
| M1b-05, three image checks without a GPU (the app carries no tag; the row is in the ledger of pull request #47) | 15 | - | 0.0034 |
| **All** | | **4.24** | **4.2406** |

Every cell of `costs.md` agrees with the bill to the cent, also those that were written before the provider's
hour had closed; no cell was corrected. M0 used 7% of its planned amount.

**The rest of tranche 1**, task by task (`tasks/tasks.json`). Tasks that are not listed have no planned amount and
need no GPU.

| Task | Planned USD | GPU | Notes |
|---|---|---|---|
| M1-02 Text generation with saved token IDs | 10 | yes | |
| M1-03 TTS bake-off | 10 | yes | a judgement by ear, delegated: automatic evidence, and the listening backlog |
| M1-04 TTS synthesis and voice bank | 10 | yes | the same |
| M1-05 Alignment and token onsets | 10 | yes | |
| M1-08 Mimi encoding, shards and reader | 5 | yes | |
| M1-09 Quality gates | 10 | yes | |
| M1-10 Single-turn sets and coverage sentences | 40 | yes | |
| M1-11 Pilot dialogues | 30 | yes | a judgement by ear, delegated |
| M1-14 Talker v0 runs | 60 | yes | a judgement by ear, delegated |
| M1 in all | 185 | | |
| M1b-05 Cloud deployment of the stack | 15 | yes | the deployment is the owner's (issue #19) |
| M1b-07 Latency and billing measurement | 20 | yes | after the deployment |
| M2-05 Stage 1a and 1b runs | 50 | yes | after the gate of M1; GPU spending is not switched on for M2 in this run |
| M2-06 Stage 2 run | 40 | yes | the same |
| M2-07 Paper engine adapter (offline) | 10 | yes | the same |
| Open in tranche 1 | 320 | | |
| M2-04 Production data generation | 180 | yes | **tranche 2: not part of this plan** |

Against the allowance of tranche 1: $4.24 billed and $320 planned for the open tasks are $324.24, below the about
$460 of the plan (the planned amounts of all tasks of the tranche are $385, and $462 with the contingency).

**Against the owner's limit for December.** The workspace budget is $100 a month and the owner asks to keep the
month within $90, and to stop GPU work before a job that could take it above. $85.76 are left. With every task
at its full planned amount, in the order of `docs/guide/STATUS.md`:

| After | Month's total at most, USD | Within $90 |
|---|---|---|
| billed so far | 4.24 | yes |
| M1-02 | 14.24 | yes |
| M1-03 | 24.24 | yes |
| M1-04 | 34.24 | yes |
| M1-05 | 44.24 | yes |
| M1-08 | 49.24 | yes |
| M1-09 | 59.24 | yes |
| M1-10 | 99.24 | **no** |

What follows, plainly:

- **M1-02, M1-03, M1-04, M1-05, M1-08 and M1-09 fit into December** even if each spends all it may ($55).
- **M1-10 does not fit at its planned amount.** A GPU job of M1-10 may start only if the month's total so far
  (the bill, plus the cost of finished jobs that the bill does not show yet) plus the most the job can cost is at
  most $90. The most a job can cost is the time it may run (up to its absolute deadline, with the provider's
  `timeout` behind it; `docs/guide/WORKFLOW.md`, section 7) times the hourly price of its container at its
  limits, with the limits of cores and memory equal to the request. The deadline is set so that this holds: with
  full planned amounts before it, the bound is at most $30.76. If the estimate from the smoke run does not fit
  inside that bound, GPU work stops there and M1-10 is handed over with the estimate.
- **Why the bound and not the estimate.** The owner's wording is a job that "could" take the month above $90,
  and a task may spend up to its planned amount whatever its estimate says. Estimates have missed here: a full
  run took 1.7 times its estimate (`docs/reports/M1b-02-baseline.md`), and a printed "at most" was the price of
  the request and no bound (`docs/logs/M0-11.md`).
- **M1-11 ($30) and M1-14 ($60)** follow the same rule. The three together are planned at $130, against the
  $30.76 that the tasks before them leave at their planned amounts: on planned amounts at most one of them runs
  in December, and only M1-11 is small enough. What does not fit waits for January or for the owner to raise the
  limit of the month, which is not delegated.
- M1b-05 and M1b-07 ($35) count against the same month once the owner deploys.
- If M1 stays as far below its planned amounts as M0 did, more fits. That is not a forecast: data generation
  runs for hours, where M0 ran for minutes.
- Work without a GPU (M1-01, M1-06, M1-07, M1-13, M1-15) is not held back by the limit.

## Contradictions with the plan

None of the five makes a gate condition of M0 fail. Four are carried as a risk and the fifth as an open
measurement of the gate of M1, each with the measurement that will settle it.

| What the plan expected | What was measured | A gate condition of M0? | Carried as | Named measurement |
|---|---|---|---|---|
| P0-5: our builder puts about 90% of the group heads within one frame of the released model's | 41.2% (225 of 546; 28.7% to 54.8% by session); at most 56.0% with every convention of the sessions (`docs/reports/M0-11-format.md`) | no: the gate of the plan (section 3) asks to *record* the agreement, and the four conditions of `docs/guide/M0.md` do not name it | R1 (spec 08) | late tokens on real TTS in M1-06 (gate of M1: at most 1% more than 1 frame late); first token to first sound on talker v0 in M1-14 |
| Gate of M6: frame time p95 <= 68 ms and p99 < 80 ms; the authors' p90 is 52.6 ms | the authors' engine at real-time pace: p95 68.31, 67.52 and 73.44 ms, p99 72.69, 80.63 and 77.21 ms; no session meets both. Unpaced, all three do (`docs/reports/M0-10-english-baseline.md`) | no: condition 2 asks for real time, which holds at p90 | R15 (new in spec 08); the gate stays (`docs/decisions/0018-frame-time-gate.md`) | M2-07 (our engine, paced, on the H200), M6-01 (through the relay) |
| Candidate D fits the frame and the H200 "with little headroom" | derived, not measured: with D's step of 14.5 ms the paced p95 is 74.5 to 80.2 ms and the p99 79.6 to 87.7 ms; memory is 128.3 of 150.1 GB with the Japanese persona, and 4.4 GB short with a persona of 634 tokens | no | R15; D stays the first candidate (`docs/decisions/0019-talker-d-memory.md`) | M1-14 sets every candidate against the budgets of spec 05; M2-07 measures the pair. At risk until then: D's share of the $60 of M1-14 |
| P0-6: the character error rate of the original ear on 200 Common Voice clips is the reference of stage 1a | 20.52% on 200 clips; seven recordings are too short for their sentence, and without them 15.89% on 193 clips, with an interval of 11.9% to 20.6% (`docs/reports/M0-12-japanese.md`) | no: P0-6 asks to record the rate | R4; the reference set has 193 clips (`docs/decisions/0017-clips-too-short-for-their-sentence.md`) | M2-05: both ears on the same clips in the same batches; nobody listened to the seven (issue #51) |
| P0-7: the density simulation with the real tokenizer is close to Appendix D | the tokenizer gives the same 1,834 tokens. With the candidate rule of the package, 53 to 55 of 509 bunsetsu boundaries have no group start, where Appendix D has 41. With the owner's bunsetsu rule (issue #28) there are 641 starts in place of 600, and the rows are no longer comparable one to one (`docs/reports/M0-07-density.md`) | no | no risk row: the open caveat of design-plan Appendix D (synthetic timings) and the tuning of the planner in M1-06 | M1-06: late tokens, advance and rejections on real TTS timings; the first gate line of `docs/guide/M1.md` (tokens more than 1 frame late <= 1% on real TTS timings) |

In the first row the round trip does not measure the builder: the released thinker writes the stream first and
its talker then voices it, so the agreement shows how tightly that talker follows the text, together with the
aligner. What the sessions do show about the format is structure, and there the grammar holds (6 of 6 sessions
legal for `replay`) and three conventions differ, none of which is copied
(`docs/decisions/0023-timing-not-copied.md`).

Results that differ from the plan in the other direction, for completeness: the cold start is 2.7 to 3.5 minutes
where about 8 were assumed; the baseline needs the A10, because the L4 has no margin against the frame; the
content mask is on, because 23.6% of the replies break the character rule where the plan's threshold is 2%.

## Decisions made under the owner's delegation

The owner's prompt of 2026-12-04 delegated the decisions that the plan leaves to the owner. Every record has the
headings Options and How to undo and says in its Status that the owner can overturn it.

| Record | Decision in one line | To overturn it |
|---|---|---|
| 0013 | The baseline stays on moshi 0.2.13, and risk R10 is closed for the demo stack | reopen R10, pin `moshi==0.2.2` in the image of `scripts/measure_baseline.py` and replay several clips under both versions |
| 0014 | The baseline demo runs on an A10, and no run with 60 s of silence is made first | `gpu="L4"` for the worker of M1b-05 and the sentences of spec 07 and the plan back; `SILENCE = 60` for the run |
| 0015 | The zero 〇 joins the allowed character set | remove it from `ALLOWED` in `src/saplex/text/charset.py` with its tests; no data was generated with either set |
| 0016 | The persona writes エーアイ in katakana; the replies are fit to be the base of M1-02 | put `AI` back into two lines of `configs/persona_ja.txt` and of Appendix A, before M1-02 generates replies |
| 0017 | Seven clips that are too short for their sentence leave the reference set of stage 1a | remove `excluded` from the manifest and put 20.52% on 200 clips back into the gate of stage 1a |
| 0018 | The frame-time gate of M6 stays, and our engine is first measured against it in M2-07 | change the two numbers of the gate in spec 00, the plan and `tasks/tasks.json`, and recompute the budget of spec 05 |
| 0019 | Candidate D stays the first talker to train; its memory is budgeted with the persona and measured in M2-07 | measure D next to the authors' engine first (their weights: in M0 only), or change the order in M1-14 |
| 0020 | The relay gives the late frames near frame 25 no grace; what is slow once belongs in `open` or `start` | a grace period in `saplex.serve.relay`, spec 07 and decision 0006, on a measurement of our own engine |
| 0021 | The demo runs on demand; opening hours only say when admission is open | keep a GPU warm by hand for an event, or build a reservation of warm hours in the ledger |
| 0022 | A silence above 13 frames inside a turn stays an `SS ... SE` event by default | pass `long_gap="chain"` in the data pipeline, change the default and spec 02, build the streams again |
| 0023 | The Japanese stream keeps its marks, its lead of 3 and its response delay where the English stream differs | three switches in `candidates`, in the computation of `real` and in the timeline composer, cheap before M1-08 builds shards |
| 0024 | The cross-check against the authors' state machine (I12) runs in the CI job `check` | remove the three steps after `make check` from `ci.yml`, with the sentences of README, WORKFLOW and spec 02 that say so (the submodule itself stays); condition 1 is then met for I1 to I11 only |
| 0025 | The gate of M0 and the spend plan for the rest of tranche 1 are approved | set M0-14 back to `waiting` and stop the GPU tasks of M1; what is already spent stays spent |

The records 0004 to 0011 on `main` (0004, 0005, 0006, 0007, 0009, 0010 and 0011) are choices of the implementation
that the plan does not leave to the owner. Of these, 0010 (the Common Voice archive is not kept) says that the
owner may change it for stage 1a.

### The owner's own decisions

These were made by the owner and are quoted as the owner's in the reports:

- **The bunsetsu rule is option B** (issue #28): a word tagged 非自立可能 attaches only after て or で or directly
  after a verb, adjective or auxiliary (`docs/reports/M0-07-density.md`, design-plan 4.3.2).
- **Not to talk to the demo and not to listen to the sessions of M0-10** (prompt of 2026-12-04); a recognizer
  stands in, and `scripts/run_upstream.py::talk` was never run (`docs/reports/M0-10-english-baseline.md`).
- **The listening note on the baseline** (issue #41): "the L4 reply is fine; the A10 reply mispronounces 「図書館」;
  everything else sounded fine." (`docs/reports/M1b-02-baseline.md`, "After the review").
- The switches of the run: GPU spending on for M0, M1b and M1; the listed models confirmed; the upstream English
  weights allowed for private verification; no task ahead of a gate.

## Built ahead of the gate

- **M1-12, Talker model** (pull request #44, merged at 17:46 UTC on 2026-12-03). Its only dependency is M0-13, so
  the loop of `AUTOPILOT.md` could start it before this gate. It is not a task the owner named under "Ahead of
  gate", and the list of `AUTOPILOT.md` is meant for those; it is listed here so that it is checked like one.
- What it built: `saplex.model.talker` (`talker`, `forward`, `trainable_parameters`), `saplex.model.text_emb`
  (`ridge_init`) and the rule of the training phases in `saplex.model.talker_keys`, for the candidates A to D.
- Checked against what was measured since (spec 05, "Budgets next to the thinker"; decisions 0018 and 0019):

| Measured since | Does it change what M1-12 built? |
|---|---|
| The frame leaves a talker 2.3 to 8.0 ms at the p95 of M6; D takes 14.5 ms (0018) | no: M1-12 builds all four candidates and chooses none; the choice with speed as a criterion is M1-14 |
| D with the Japanese persona needs 128.3 of 150.1 GB; the length of the persona is part of the budget (0019) | no: nothing in the model depends on the persona; the budget binds M1-14 and M2-07 |
| The lead stays 3 for every token, the first of a turn included (0023, M0-11) | no: `forward` pairs `fed[t]` with `codes[t]` without a shift, as spec 02 says; the lead is applied in the stream builder only |
| A mark stays with the unit before it (0023) | no: the talker reads the fed stream as it is; the canonicalizer hook has no table before M4-05 |
| The embedding table has 152,064 rows (M0-12, M0-13) | no: M1-12 builds on `build_talker` of M0-13, which reads the table of that size |

- One fact to keep in view: the tests of M1-12 that build a model carry the marker `moshi` (33 tests in
  `tests/model/test_talker.py`; with the 18 of M0-13 in `tests/model/test_talker_keys.py`, 51 tests of
  `tests/model` run only under `pytest -m moshi`, locally) and do not run in CI
  (`docs/decisions/0005-torch-tests.md`). A change to the talker is checked by `pytest -m moshi`, not by the
  check `check`.
- Nothing is to be redone.

The tasks of M1b do not depend on this gate (`docs/guide/WORKFLOW.md`, section 1).

## Open points that the gate does not close

| Point | Where | Who acts | Blocks |
|---|---|---|---|
| Deployment of the demo stack: the code is prepared, the deployment is the owner's | issue #19, pull request #47 (M1b-05, `waiting`) | the owner | M1b-07, M1b-08, M6-01 |
| The ledger store (PostgreSQL at Neon, free plan): proposed; the owner creates the account and accepts the provider's terms | decision 0003, in pull request #47 only | the owner | the deployment |
| The demo on two Modal Servers: built; the owner accepts or rejects it with the first deployment | decision 0012, in pull request #47 only | the owner | the deployment |
| The web client needs a deployed server for its "Done when" | issue #20, pull request #37 (M1b-06, `waiting`; the owner asked not to merge it) | the owner, after the deployment | M1b-07 |
| Listening: the sessions of M0-10, the clips of M0-12, the replies of M0-12 that a native speaker should read, the two replies of M1b-02 | issue #51, "[review] listening backlog" | the owner, whenever | nothing |
| May the Common Voice archive (15.4 GB) be kept on the private volume? It is the owner's reading of the Data Consumer Terms 2.b (ix); until then stage 1a downloads it again | `docs/reports/M0-12-japanese.md`, "Open points and their decisions"; decision 0010 | the owner | nothing; M2-05 downloads again |
| May a report quote a sentence or a transcript of a clip as an example of an error? Until then reports give numbers only | the same section | the owner | nothing |
| The plan's item P0-9 (ask the authors about the training code and the license of the weights): optional, not done; an agent sends no message | design-plan 11.2 | the owner, if wanted | nothing |
| Tranche 2 (M2-04 and what the plan pays from it) | spec 08; the delegation keeps it with the owner | the owner | M2-04 |

## What this changes in the specs and the plan

Changed in this branch:

- `.github/workflows/ci.yml`, `README.md`, `docs/guide/WORKFLOW.md` and the row of I12 in spec 02: I12 runs in the
  job `check` (decision 0024).
- Spec 08, spec 00 ("Key numbers"), the header of `docs/reports/costs.md` and design-plan 0, 9.6, 10.2 and 10.3:
  the totals and tranches of "Cost model". The comments of two price rows in `tests/test_locks.py`.
- Design-plan 4.3.4 and spec 04: the input layout is tagged [Code]. Design-plan 4.3.3: the measured turn end and
  turn start. The plan's row of P0-3. The definition of the tag [Inferred] in spec 00 and in the plan points here.
- Spec 08, "Top risks": R1 and R4 with what M0 found, and the new R15, which the plan's register has too.

Not changed: no gate, no cap of the demo, no default of the code and no planned amount of a task. The tranche
figures of spec 08 are recomputed, and the amount at which work in tranche 1 stops stays about $460.
`docs/guide/STATUS.md` gets the status of M0-14 when the number of the pull request is known.

## What remains unknown

- The eleven items of "The [Inferred] items" that are still unknown, three of them without a task.
- Whether the two tests of I12 pass on Linux with Python 3.11: the check of this pull request shows it.
- Everything that only a listener can say: no human has heard the demo, the clips or the replies, apart from the
  owner's note on the two replies of the baseline.
- Our own engine: its frame time and its GPU memory with candidate D (M2-07), and whether its sessions have the
  late frames of the authors' server (M6-01).
- The cold start of the baseline (M1b-05), and how the provider bills memory above a request: the reports of
  M0-10, M0-12 and M1b-02 do not agree on it.
- How the planned amounts of M1 relate to what its jobs will cost: M0 says nothing about jobs that run for hours.
- How the plan's three tranches divide the rows of its cost table; the allocation of "Cost model" is this
  report's.

## Verdict

| # | Condition | Result |
|---|---|---|
| 1 | M0-02..05 tests pass in CI (I1 to I12) | **pass**, on the green check of this pull request, in which I12 runs in CI for the first time (decision 0024) |
| 2 | English demo runs in real time on an H200 | **pass** |
| 3 | Every [Inferred] item is listed with its measured value or "still unknown" | **pass** |
| 4 | Defaults decided: long_gap, content_mask, host memory and cold start of the cost model | **pass** |

No condition fails, so no condition needs a decision in place of a pass. Condition 1 was failing as written when
this review started; it passes through a change of CI that costs no money (decision 0024), not through a
rewording of the gate. If the check of this pull request is red, condition 1 fails, this verdict does not take
effect and the gate is handed to the owner.

**Approved on 2026-12-04 by the coding agent under the owner's delegation of that day (point 3); the owner can
overturn it** (`docs/decisions/0025-m0-gate-approved.md`).

The approval covers:

- the gate of M0: M1 may start;
- the spend plan for the rest of tranche 1: the planned amounts of the table under "Money" ($320 for the open
  tasks, $324.24 with what is billed, below the about $460 of the plan), each task within its own planned amount,
  and the month within the owner's $90, with GPU work stopping before a job that could take it above.

The approval does **not** cover:

- tranche 2: M2-04 and anything else that the plan pays from it;
- any deployment or anything reachable from the internet (M1b-05, issue #19);
- any license or terms of use, and any model or dataset beyond those the owner confirmed;
- a higher limit for the month or a change of a provider budget;
- the recomputed allowances of about $470, $800 and $590 as permission to spend: they are estimates;
- GPU spending for M2, which the owner's prompt did not switch on.
