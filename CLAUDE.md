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
- **Log every commit** in `docs/logs/<TASK-ID>.md`, one line, in the same commit.
- **Docs move with the code.** If behavior or an interface changes, change the spec in the same PR.
  Measurements go to `docs/reports/`, decisions to `docs/decisions/`.
- **Only the owner may** do what "Owner's standing delegation" below keeps for the owner. Hand such a step
  over as `docs/guide/AUTOPILOT.md` says and continue with other work.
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

## Owner's standing delegation (set by the owner on 2026-12-04)

Decide as the owner would, so that the work never waits for the owner.

Decide yourself:
- every point the plan or a task leaves to the owner: choices between options, review issues, gate reviews
  (approve when every condition passes, or when each failing one has a short reasoned decision);
- judgements by ear or by a native speaker: decide on automatic evidence (a second recognizer, kana CER,
  reading checks), say "no human listened" in one line, and add one line to issue #51;
- whether a step of a task is needed: drop any step that changes neither the code, the model nor a later
  decision, and say so in one line in the pull request.
Record each such decision in docs/decisions/ in at most 10 lines: choice, reason, how to undo.

Standing switches: GPU spending on for every milestone. Models confirmed: Qwen3-Omni-30B-A3B-Instruct, Mimi
(Kyutai), LLM-jp-Moshi-v1, Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner, Gemma 4 31B, Common Voice Japanese
(Mozilla Data Collective). Upstream English weights: private verification allowed.

Money: keep GPU spend within each task's planned amount and the month's total (`modal billing report`) within
$840. Before a GPU job that could cross it, stop GPU work and continue with tasks that need no GPU. A spending
tranche opens by itself when the previous gate is approved; this cap is the only limit.

Plan v2 (`docs/plans/plan-v2.md`, milestone M7; set by the owner on 2026-12-09): its GPU spend counts against its
own $800 only, whatever the month, and not against the $840; the monthly cap still applies to any work outside
plan v2. `docs/reports/costs.md` keeps the plan's own line (spent so far and left of the $800). Before a job that
could pass the $800, stop and ask; if the Modal workspace cap blocks a job, tell the owner how much is needed and
carry on with the rest.

Still the owner's: deploying or opening anything to the internet (pull requests #37 and #47 wait for the owner;
never merge them); raising a provider budget or the cap above; licenses or terms of models and data not listed
above; recordings of real people; repository settings; this section.

## Keep it lean

- docs/logs/<TASK-ID>.md: one line per commit (what, test result). Nothing more.
- A report holds only the numbers and decisions that later code or a later decision needs, as a table, in
  about 60 lines at most. No method essays; never restate the plan, a spec or the task.
- A pull request body: at most 10 lines. A hand-over issue: at most 15 lines.
- Do only what the task's "Done when" and its tests need. No extra measurements, analyses, cost estimates or
  polishing of documents that no code or decision uses. Change a spec only where the code changes.
- Tests stay: every code change comes with its tests, and `make check` passes before every push.
- Read narrowly: grep for the section and read that range; never read docs/spec/design-plan.md or a report
  whole. Pipe long output through `tail -n 40`. Wait for a long job with one blocking command, never with
  frequent polling. No subagents unless a task cannot be done without them.
- Start every Modal job longer than a few minutes with `modal run --detach` and wait on its state in Modal, not
  on the local process.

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
| `docs/logs/` | One file per task, one line per commit |
| `docs/reports/` | Measurements and gate reviews |
| `docs/decisions/` | Short decision records |
| `docs/plans/` | The owner's plans; `plan-v2.md` is the current one (milestone M7) |
| `tasks/tasks.json` | Machine-readable task list (source for GitHub issues) |
| `reference/` | Tested reference code written with the design plan; ported into `src/` by M0 tasks |
