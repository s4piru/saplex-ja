# Workflow

Every change follows the same loop. It is short on purpose; do not skip steps.

```mermaid
flowchart LR
    A[Pick the next task<br/>docs/guide/STATUS.md] --> B[Issue exists?<br/>create from tasks.json]
    B --> C[Branch from main]
    C --> D[Write tests and code<br/>small commits + log entries]
    D --> E{make check green?}
    E -- no --> D
    E -- yes --> F[Push, open PR<br/>Closes #issue]
    F --> G{CI green and<br/>Done-when met?}
    G -- no --> D
    G -- yes --> H[Merge, delete branch]
    H --> I[Update STATUS.md<br/>next task]
```

## 1. Pick a task

- Tasks live in `docs/guide/M*.md` (human-readable) and `tasks/tasks.json` (machine-readable).
- Take the first task in `docs/guide/STATUS.md` whose dependencies are all `done`. Gate reviews are tasks
  like any other, so the next milestone waits for the gate. M1b does not depend on the M0 gate and runs
  alongside M0 and M1.
- One task at a time. If a task turns out to be more than about 400 changed lines, split it: open a new issue
  for the remainder and say so in the PR.

## 2. Issue

- Create all issues of a milestone once, when its first task starts: `python scripts/create_issues.py
  --milestone M0` (creates the labels, the GitHub milestone and one issue per task; it is idempotent).
- A single missing issue: `python scripts/create_issues.py --task M0-03`.
- The issue title is `[M0-03] Planner and builder`. Do not edit the task text in the issue; change the guide
  through a PR instead.

## 3. Branch

```
git switch main && git pull --ff-only
git switch -c feat/M0-03-planner-builder
```

Prefixes: `feat/` (new behavior), `fix/`, `test/`, `docs/`, `chore/` (tooling), `exp/` (experiments and
measurement tasks). The task ID is always in the branch name.

## 4. Commits and log entries

- Small commits that each leave `make check` green.
- Message format: `<type>(<area>): <what changed> (<TASK-ID>)`, for example
  `feat(stream): add group planner (M0-03)`. Body only when the reason is not obvious.
- Each commit includes its one line in `docs/logs/<TASK-ID>.md` (see `docs/logs/README.md`).

## 5. Tests

- Write the tests named in the task first, or together with the code. A task without tests is not done unless
  the task says "no tests" (pure documentation or a measurement report).
- `make check` before every push. Its last line goes into the PR.
- The web client (`web/site/`) is tested without a browser: `make test-web`, part of `make check`, runs
  `tests/web/*.test.mjs` with the test runner of Node.js 22. No npm package is installed; a new test file is
  added to `WEB_TESTS` in the Makefile.
- Tests are deterministic: seed every random generator, no network, no GPU. GPU and third-party checks carry
  the markers `gpu`, `upstream` and `moshi` and are excluded by default. CI runs the marker `upstream` in a step
  of its own after `make check` (`docs/decisions/0024-upstream-check-in-ci.md`).
- Never change an assertion to make a test pass without understanding why it failed. If the spec is wrong,
  fix the spec in the same PR and say so.

## 6. Pull request and merge

```
git push -u origin HEAD
gh pr create --fill --body-file .github/pull_request_template.md   # filled in, at most 10 lines
gh pr checks --watch
gh pr merge --merge --delete-branch
```

- The PR body starts with `Closes #<issue>`.
- Self-review the diff before asking for the merge: nothing outside the task, no leftovers, names are clear.
- Merge only when CI is green and every "Done when" item is met. Use a merge commit so that the commit
  history matches the log entries.
- After merging: set the task to `done` in `docs/guide/STATUS.md` (this edit rides in the next PR or in the
  same PR before merging).

## 7. GPU tasks and spending

- Tasks marked `GPU` state a budget in dollars. Before starting, write the planned spend in
  `docs/reports/costs.md`; after finishing, write the billed amount.
- Start every GPU job with a 32-example or 100-step smoke run and extrapolate the cost before the full run.
- Jobs have no automatic retries and carry an absolute deadline. On Modal neither is a setting (`retries=0` does
  not stop the restart of a preempted input, and a timeout counts each attempt): a job gets both from `claim` and
  `check_deadline` of `saplex.cloud.volume` (spec 01, "Model volume and cloud jobs").
- Switches, the monthly cap and the spending tranches: `CLAUDE.md`, "Owner's standing delegation".

## 8. When the owner is needed

Only the steps that `CLAUDE.md` ("Owner's standing delegation") keeps for the owner, and missing accounts or
credentials. Never do these yourself and never work around them: hand them over as `AUTOPILOT.md` says and
continue with other tasks. Everything else you decide as the owner would.

## 9. Documents produced along the way

| When | Document |
|---|---|
| Every commit | one line in `docs/logs/<TASK-ID>.md` |
| A measurement or experiment finishes | `docs/reports/<TASK-ID>-<slug>.md` (a table of the numbers and decisions that are used later) |
| A choice between alternatives is made | `docs/decisions/NNNN-<slug>.md` (choice, reason, how to undo; 10 lines) |
| An interface changes | the matching file in `docs/spec/` |
| A milestone ends | `docs/reports/<M>-gate.md` (each gate condition: value, pass or fail, next step) |
