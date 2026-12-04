# 0019 Candidate D stays the first talker to train; its memory is budgeted with the persona and measured in M2-07

## Context

- Spec 05 wants the peak memory of D measured next to the thinker before D is trained for long. M0-13 measured D
  (16.45 GiB reserved) next to a stand-in of 112 GiB; M0-10 found the authors' engine at 127.4 of 140.4 GiB on
  the device, so 13.0 GiB free. No task measures the pair before M1-14 trains D (60 USD for four candidates).
- The accounting (`docs/reports/M0-10-english-baseline.md`, "The kept files, read again for the open points"): the
  127.4 GiB are 71.8 GB allocated when the engine is ready, with the authors' talker in it (a file of 6.45 GB),
  16.2 GB of allocator cache, 0.8 GB outside the allocator, and 48.0 GB of transient for the prefill of their
  persona: 0.0755 GB per token (the authors' constant), and their persona has 634.
- Our engine is their runtime with D in the place of their talker and the Japanese persona (287 tokens, M0-12).
  Counting nothing for their talker and the cache as lost, it needs 128.3 of the 150.1 GB that the device gives
  CUDA. With their English persona the same reading is 4.4 GB short.
- Derived, not measured: what their talker holds, whether the allocator uses its cache again, D inside their
  runtime, and the token count of the persona in the layout of the engine.

## Options

1. D first, as planned: budget the memory now and measure the pair in M2-07, the first task that runs our talker
   in the authors' runtime.
2. Measure before M1-14: a new GPU job that holds D next to the authors' engine. It needs the authors' weights
   (M0 only, spec 08) and, to be the case we serve, a profile with a persona of our length.
3. Train candidate A first (8 layers, the paper's shape) and D only once the pair is measured.

## Decision

Option 1. "13.0 GiB free against 16.2 GiB" counts the authors' talker and their long persona in the peak and D on
top; in the sum above D fits with 21.8 GB to spare in the most cautious reading, and the one free variable, the
length of the persona (7.6 GB for 100 tokens), is ours. Until M2-07 only D's share of the 60 USD of M1-14 is at
risk, in a task that trains A to C anyway. Option 2, as `scripts/run_upstream.py` starts the authors' engine
today, measures the English persona with both talkers loaded, the one case that is short on paper and is never
served; with a persona of our length (128.3 GB by the same sum) it is a new H200 job in M0 that still holds D as
a bare allocation next to their talker, not D inside the runtime, for a case that has 21.8 GB to spare on paper
and that M2-07 measures for real. Option 3 gives up the reason for training D first (it isolates the new text
input). Fallback if M2-07 finds that the pair does not fit, in this order: a shorter persona; the prefill in
chunks of tokens (reduction 1 of the plan's section 9.4, M6-02) brought forward; the best of A to C from M1-14.

## Consequences

- Spec 05: the memory budget in "Budgets next to the thinker", and "Order of experiments" names M2-07. The
  persona is part of the budget: with D it may have about 575 tokens.
- `tasks/tasks.json`: M1-14 sets the peak of every candidate against the budget; M2-07 records the GPU memory of
  our engine (the device, the allocator's peaks, `arm.mem_gb`, the token count of the persona).
- The plan (section 4.5, item 6) and the reports of M0-10 and M0-13 name this record where they left it open.

## How to undo

To measure first (option 2): a GPU job that holds D on the device while the authors' server starts with a profile
whose persona has the length of ours (`--profile`; keys `thinker.persona` and `persona_md5`). It needs the
authors' weights, so it runs in M0, before the gate review M0-14, or after the owner has widened "M0 only" in
spec 08. With their own persona of 634 tokens the job is short on paper, and a failure would not rule D out. To
change the order without those weights (option 3): the goal of M1-14 in `tasks/tasks.json` and "Order of
experiments" in spec 05.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
