# CLAUDE.md — working rules for this repository

saplex-ja is a Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): a frozen
Qwen3-Omni thinker that emits one token per 80 ms frame, a Japanese talker that voices those tokens,
and a public web demo with hard spending limits.

## Read first

1. `docs/spec/00-overview.md` (what is being built, glossary, diagrams)
2. `docs/guide/WORKFLOW.md` (the full version of the rules below)
3. `docs/guide/README.md`, then the guide of the milestone you are working on (`docs/guide/M*.md`)
4. The spec files named in the task you picked

## Rules that are never skipped

- **One task = one GitHub issue = one branch = one pull request.** Never commit to `main` (the only
  exception is the bootstrap commit of task M0-01).
- **Before coding:** check that the issue exists (create it from `tasks/tasks.json` if not), update `main`,
  then `git switch -c <type>/<TASK-ID>-<slug>`.
- **Tests come with the code.** `make check` (ruff + pytest) must pass before every push and before opening
  the PR. Never merge a red PR. Never weaken or delete a test to get green: fix the code, or hand the task over
  (`docs/guide/AUTOPILOT.md`).
- **Keep it simple.** Write the smallest code that satisfies the task's "Done when". No speculative
  abstraction, no unused option, no dead code, no duplicated helper. Prefer a function to a class and the
  standard library to a new dependency. Delete code that a change makes unnecessary.
- **English only** in the repository and on GitHub: code, comments, docs, commit messages, issues, PRs.
- **Log every commit** in `docs/logs/<TASK-ID>.md`, in the same commit (format: `docs/logs/README.md`).
- **Docs move with the code.** If behavior or an interface changes, change the spec in the same PR.
  Measurements go to `docs/reports/`, decisions to `docs/decisions/`.
- **Only the owner may:** authorize GPU spending or exceed the amount written in a task, open the next
  spending tranche, accept a license or terms of use, allow the download of weights whose terms are unclear,
  judge audio by listening or judge Japanese naturalness, approve a gate review, deploy anything reachable
  from the internet, change repository settings or visibility. When a step needs the owner, do not sit and
  wait: hand it over as `docs/guide/AUTOPILOT.md` says and continue with other work.
- **Never** record or store user audio. Never commit secrets, weights or datasets.
- `third_party/` is read-only reference material. Do not run its scripts except through the entry points
  named in a task.

## Standing authorizations from the repository owner

The owner (GitHub user `s4piru`) works alone on this repository, `s4piru/saplex-ja`, and has delegated the
routine workflow to the coding agent. These authorizations stay in force until this section is changed.

- Work without asking for confirmation: pick the next task, create its issue and branch, commit, push the
  branch, open the pull request.
- **Merge your own pull requests** into `main` of `s4piru/saplex-ja` with `gh pr merge --merge --delete-branch`
  once the CI check `check` is green and every "Done when" item is met. No human approval of the pull
  request is required; the green CI check is the review the owner asks for.
- Never merge with a red or pending check, never disable or skip CI, never force-push, never push to `main`
  directly, never rewrite published history.
- Install the dependencies a task needs after declaring them in `pyproject.toml`.
- Add the authors' repository `https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni` as the read-only
  submodule `third_party/awaken`, pinned to commit `a83ed751d316e8d94302dd6e8b4362f341399e91` (task M0-05).
- Keep going across tasks and milestones until no task can be started (`docs/guide/AUTOPILOT.md`).
- Talk to the owner in Japanese in the terminal. Everything written to the repository or to GitHub stays
  English.

GPU spending is not a standing authorization. It is switched on per session by the owner's prompt.

## Commands

```
make setup    # install the package with dev extras
make check    # lint + tests (run before every push)
make test     # pytest only
make lint     # ruff check + format check
```

## Where things are

| Path | Content |
|---|---|
| `docs/spec/` | Design: what the system is and the contracts between its parts |
| `docs/guide/` | How to build it: workflow, autopilot rules, one guide per milestone, status table |
| `docs/logs/` | One file per task, one entry per commit |
| `docs/reports/` | Measurements and gate reviews |
| `docs/decisions/` | Short decision records |
| `tasks/tasks.json` | Machine-readable task list (source for GitHub issues) |
| `reference/` | Tested reference code written with the design plan; ported into `src/` by M0 tasks |
