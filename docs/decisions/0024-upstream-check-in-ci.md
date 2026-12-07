# 0024 The cross-check against the authors' state machine runs in the CI job `check`

## Context

- The first gate condition of M0 is "M0-02..05 tests pass in CI (invariants I1-I12 of spec 02)"
  (`docs/guide/M0.md`). I1 to I11 are tested in `tests/stream/test_grammar.py`, `test_planner.py`,
  `test_builder.py` and `test_barge_in.py`: 101 tests that `make check` runs, none of them skipped.
- I12 is `tests/stream/test_upstream.py` (2 tests, marker `upstream`). `pyproject.toml` deselects the marker by
  default, the tests import two modules of the submodule `third_party/awaken`, and those import torch. CI
  (`.github/workflows/ci.yml`) ran `make setup` and `make check` on a checkout without submodules: I12 never ran
  there.
- `docs/reports/M0-05-upstream.md` ("What remains unknown") says so and leaves the choice to the owner: "Whether
  the gate takes the local run or CI gets the submodule and torch is the owner's decision." The run of that
  report was Python 3.12.8 on macOS with torch 2.8.0; Linux and Python 3.11, which CI uses, were not tried.
- Checked for this record on 2026-12-04, in the working copy of the branch: with the submodule at the commit of
  `locks/code.json`, `python -m pip install -e ".[upstream]" --extra-index-url https://download.pytorch.org/whl/cpu`
  and then `pytest -m upstream` give `2 passed, 1 skipped, 816 deselected` (Python 3.12.8, macOS arm64, torch
  2.8.0; the skipped one is `tests/test_run_upstream.py`, which needs the extra `cloud`). For Linux with Python
  3.11 a dry run of pip with the same two indexes resolves `torch 2.8.0+cpu`
  (`torch-2.8.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl`): the wheel without the CUDA libraries.

## Options

1. The gate takes the local run of I12, and the condition is read as "I1 to I11 in CI, I12 where somebody runs
   it". Nothing changes; a change to `saplex.stream.grammar` that breaks the agreement with the authors' machine
   would pass CI.
2. The job `check`, after `make check`, fetches the submodule, installs the extra `upstream` with the CPU wheel
   of torch and runs `pytest -m upstream`. `make setup` and `make check` stay as they are.
3. A second job for the marker. The merge rule of `CLAUDE.md` names the check `check` only, so a red second job
   would not hold a merge back.

## Decision

Option 2. It makes the condition true as it is written instead of rewording it, it costs no money, and it adds no
dependency to `make setup`: the submodule is fetched and torch is installed in CI only, after the default run, so
`make check` in CI is still the environment of a fresh clone. The marker stays deselected by default, because a
clone has neither the submodule nor torch.

## Consequences

- Every run of `check` clones the authors' repository (public, read-only, the commit of the gitlink) and downloads
  the CPU wheel of torch; nothing of the submodule is installed and none of its scripts runs.
- CI now needs the authors' repository and `download.pytorch.org` to be reachable. If either is not, `check` is
  red and nothing merges until it is back.
- The first run of the two tests on Linux with Python 3.11 is the check of the pull request that carries this
  record. If it is red there, the gate review of M0 is not approved by that pull request
  (`docs/reports/M0-gate.md`, "Verdict").
- The tests of the marker `moshi` stay outside CI (`docs/decisions/0005-torch-tests.md`).

## How to undo

Remove the last three steps from `.github/workflows/ci.yml`, put the sentence "CI runs only these two" back into
`README.md`, and take the sentence on CI out of `docs/guide/WORKFLOW.md` section 5 and out of the row of I12 in
`docs/spec/02-stream-format.md`. The submodule itself stays (`locks/code.json`, `make doctor` and the local run
of I12 need it). Condition 1 of the M0 gate is then met for I1 to I11 only, and the report has to say so.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
