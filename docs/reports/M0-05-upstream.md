# M0-05 Cross-check against the upstream state machine

## Purpose

Spec 02 restates the turn-taking grammar of the authors' code from reading it. This report records the first run
of both on the same input (invariant I12): our `Feed` against the authors' `EventFeed` frame by frame, and the
sequences of `build_agent_turn` against the authors' `validate_stream`.

Result: no difference and no violation. The grammar of spec 02 does not change.

## Commands and revisions

```
git submodule update --init              # third_party/awaken
make doctor                              # exit 0: the submodule is at the commit of locks/code.json
python -m pip install -e ".[upstream]"   # torch
pytest -m upstream                       # 2 passed, 233 deselected in 0.80s
make check                               # 233 passed, 2 deselected in 1.12s
```

| What | Revision |
|---|---|
| This repository | `d1c22ae`, the commit that adds `tests/stream/test_upstream.py` |
| `third_party/awaken` | `a83ed751d316e8d94302dd6e8b4362f341399e91` of `https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni` (the only commit of its `main` on 2026-12-03) |
| Python | 3.12.8 on macOS (Darwin 24.6.0, arm64) |
| torch | 2.8.0 from PyPI (the extra `upstream` allows `>=2.7,<2.9`, the range the authors declare); no GPU |
| pytest | 9.2.0 |

After the merge of `main` with M0-07 into the branch the last two commands give `2 passed, 255 deselected` and
`254 passed, 1 skipped, 2 deselected` (the skipped test of M0-07 needs `tokenizers`); `src/` is the same, and so
is every number below.

Two modules of the submodule are imported from its checkout: `duplexaudio.inference.thinker.state_machine`
(`EventFeed`, `validate_stream`) and `duplexaudio.inference.thinker.engine` (`ThinkerSpec`). Their only import
outside the standard library is torch. Nothing is installed from the submodule and none of its scripts ran. The
authors declare Python 3.10 only; both modules import on 3.12.8.

## How the authors' machine has to be set up

`EventFeed` equals our `Feed` only in the state the released engine gives it (`_init_state_machine`,
`engine.py` L80-97, called with `PRIME_KW` of `serving/realtime/thinker.py` L16):

| Setting | Value | Without it |
|---|---|---|
| `events_in_input` | `True` (the constructor default is `False`) | SS and SE are fed back as PAD: the fed token differs at the first SE, frame 1 of the run |
| `silent` | set to `True` after construction (`start_silent`; a new object is not silent) | the state differs on frame 1 |
| Frame 0 | passes through neither machine: the engine records a forced SS without calling the feed (`engine.py` L125-126), and our `replay` wants `(IGNORE, SS)` | the comparison starts on frame 1 |
| `free_turn` | `True` as shipped; only the method `on_decision` reads it, and the decode path never calls that method | no effect: the run passes with either value |

The cells for `events_in_input`, `silent` and `free_turn` were each tried once by changing the helper
`event_feed` of the test.

The test drives `EventFeed` with the four calls of `apply_state_machine` (`state_machine.py` L210-237), in its
order: `sampling_now()`, then `next_pending()` on a forced frame, otherwise `legal_ids()` and `commit(sample)`.

## Numbers

Test 1, `Feed` against `EventFeed` on legal random samples (seed 0). A sample is drawn from the tokens both
machines call legal, weighted so that forced frames do not fill the run: a silent frame draws SE 3 times in 10;
a speaking frame draws a word 90 times in 113, each of the 13 pauses once and SS 10 times.

| Quantity | Value |
|---|---|
| Frames, frame 0 included | 10,005 (10,000, then 5 more to finish the last forced run) |
| Frames on which state and fed token were compared | 10,004 (frames 1 to 10,004) |
| Sampling frames, on which the legal sets over 20 ids were compared too | 6,369 |
| of these: word | 3,951 |
| of these: pause declaration | 538 (each of `pause_0` to `pause_12` between 35 and 50 times) |
| of these: PAD | 995 |
| of these: SE | 443 |
| of these: SS | 442 |
| Forced frames (the authors' kind `pend`) | 3,635 |
| Differences in state (`silent`, `pending`) | 0 |
| Differences in the legal set | 0 |
| Differences in the fed token | 0 |
| Violations when our `replay` reads the frames the authors' machine produced | 0 |

Test 2, built timelines in `validate_stream` (seed 1). A timeline holds 1 to 4 turns of 1 to 12 tokens; a turn may
start on the frame after the SS of the turn before it. The fed stream is passed the way the authors' session
does it (`session.py` L257): `validate_stream(fed, spec, start_silent=False, require_frame0_ss=True)`.

| Quantity | Value |
|---|---|
| Timelines | 1,000 |
| Turns | 2,521 (1,241 with `long_gap="ss_se"`, 1,280 with `"chain"`; 91 start right after the SS before them) |
| Tokens | 16,280 |
| Frames | 171,880 |
| Pause declarations | 12,114 |
| `SS ... SE` events inside a turn | 1,102 |
| Violations | 0 |
| Control: the stream `[SS, word]` | 1 violation, `content token inside a silence (speaking while yielded)` |

The test asserts the six counts by kind of test 1 exactly (they depend on the seed and the grammar only) and,
for test 2, more than 100,000 frames and more than 500 `SS ... SE` events (these move with the planner's
defaults). The other values were read once at commit `d1c22ae` with a throwaway script that counted what the
two tests pass to `replay`, `build_agent_turn` and `to_arrays`.

## Differences that the test bridges

None of these is a difference of grammar. They are differences of interface, and each one is bridged in
`tests/stream/test_upstream.py`.

| # | The authors' code | Ours | In the test | Reason |
|---|---|---|---|---|
| 1 | A new `EventFeed` is not silent | `Feed(spec)` is silent | `feed.silent = True` | The engine does the same for `start_silent=True`: the user speaks first |
| 2 | `events_in_input=False` by default | SS and SE are always fed back as themselves | `events_in_input=True` | The shipped setting, and the table of spec 02 |
| 3 | Frame 0 is a forced SS that never reaches the feed | `replay` wants `(IGNORE, SS)` and does not ask `Feed` | Both arrays start with that frame; the machines run from frame 1 | Same rule on both sides, outside both machines |
| 4 | Pauses are a dict `{id: m}` | `Spec.pause` is a tuple indexed by m | The dict is built from the tuple, as `engine.py` L88 does | Only the container differs |
| 5 | `commit` returns `(fed, kind)` | `commit` returns the fed id | The fed ids are compared; the kind is counted | Ours has no use for the kind |
| 6 | The feed pops its queue: `sampling_now()`, `next_pending()` | `Feed.pending` is popped by the caller (`replay`) | The test pops ours and compares the token | Ours keeps `Feed` to two methods |
| 7 | `legal_ids()` returns `("restrict", legal ids)` or `("mask_out", illegal ids)` | `legal(a)` returns a bool | The pair is turned into a yes or no per id | The authors mask logits with it |
| 8 | A frame is `(fed, kind, sampled)`; there is no label | A frame is `(label, fed)` | `label` is the sample, and `IGNORE` on frame 0 and on forced frames | Ours carries the loss target |
| 9 | `validate_stream` reads one stream | `replay` reads `label` and `fed` | `fed` is passed, never `label` (it holds -100 and pause ids) | It is written for recorded fed streams |
| 10 | Nothing checks the end of a stream | `replay` rejects a stream that ends inside a forced run | The run goes on until the forced run ends | A cut inside a pause is not a legal sequence for us |

Not compared, and why:

- **Illegal samples.** Neither `commit` checks legality, so equal results on illegal tokens would prove nothing.
  The legal sets are compared instead (row 7).
- **`EventFeed.on_decision`.** An older path with fallbacks to PAD and a forced mute; `apply_state_machine` does
  not call it.
- **`apply_state_machine` itself.** The mask on logits and the sampling need a logit row per frame; the test
  makes the same four calls on the feed directly.
- **Equality through `validate_stream`.** It checks the SS and SE structure only and is weaker than `replay`: it
  accepts `[SS, SE, word, SS]` (no EPAD, our I11) and a `pause_3` followed by one PAD frame, both of which
  `replay` rejects (tried once). Test 2 therefore shows "no violation upstream", and frame-level equality rests
  on test 1 together with I1 (`replay` accepts every built sequence).

## What this changes in the specs or the plan

- Spec 02: the grammar, the tokens and the state machine stay as they are. The row of I12 now says what is
  compared and with which settings.
- Spec 01, Locks: `locks/code.json` pins `third_party/awaken`, so `make doctor` fails in a fresh clone until
  `git submodule update --init` has run (tried: `third_party/awaken: missing`, then exit 0; with the submodule
  at another commit it prints both commits and fails). README lists the commands.
- `pyproject.toml`: the extra `upstream` (torch). `make setup`, `make check` and CI do not install or need it.
- For M0-11: a recorded upstream stream `(fed, kinds, sampled)` becomes our two arrays with
  `label[t] = IGNORE if t == 0 or kinds[t] == "pend" else sampled[t]`; `replay(label, fed, spec)` then applies.
  Test 1 builds its arrays this way for frames 1 and later; the frame-0 record `(SS, "ss", SS)` is read from
  `engine.py` L126, not run.

## What remains unknown

- **The test does not run in CI.** CI has neither torch nor the submodule, so I12 holds where someone runs
  `pytest -m upstream`. The gate line of M0 says "M0-02..05 tests pass in CI (invariants I1-I12 of spec 02)";
  for I12 that cannot be met as written. Whether the gate takes the local run or CI gets the submodule and torch
  is the owner's decision.
- **One platform.** Python 3.12.8, macOS arm64, torch 2.8.0. Not run on Linux, on Python 3.10 or 3.11, or with
  torch 2.7. On Linux the torch wheel of PyPI carries CUDA libraries; the CPU wheel of
  `https://download.pytorch.org/whl/cpu` was not tried.
- **Only the state machine ran.** The engine around it (logits, mask, sampling, the frame-0 seed, the feedback
  of `fed`) was read, not run; it needs the weights (M0-10).
- **What the released model emits.** The test shows which streams are legal for both codes, not which ones the
  model produces, for example how it encodes a gap of more than 13 frames (M0-11).
- **20 ids, not the vocabulary.** The legal sets were compared on the 17 tokens and three word ids. That every
  other id is treated like a word is read from the code (`state_machine.py` L100-103, `grammar.py`).
- **Later upstream commits.** The lock pins one commit; nothing reports a new commit on the authors' `main`.
