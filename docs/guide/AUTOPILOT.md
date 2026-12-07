# Autopilot

How the agent runs many tasks in one unattended session. `CLAUDE.md` holds the standing authorizations, the
switches (GPU spending, models confirmed, upstream English weights), the monthly cap and what stays with the
owner ("Owner's standing delegation"), and the size limits of every document ("Keep it lean").
`WORKFLOW.md` is still the procedure for each single task.

## Loop

1. `git switch main && git pull --ff-only`. Read `docs/guide/STATUS.md` and the open issues labelled
   `owner-queue` with their comments (an owner comment on such an issue is the answer to it).
2. Take the first task in table order that is `todo`, or `waiting` with an answer, and that can start:
   - every task it depends on is `done` or `skipped`;
   - for a GPU task: its planned spend fits under the monthly cap and `modal token info` succeeds.
3. Do the task as `WORKFLOW.md` says: issue, branch, tests and code, `make check`, pull request, green CI,
   merge. Update `STATUS.md` in the same pull request.
4. Go to 1. Stop only when no task can start.

Do not ask "shall I continue?" between tasks or milestones. Do not stop because one task is blocked: tasks
that do not depend on it can still run (M1b next to M0, for example).

## Deciding as the owner, and handing over

- A point that the plan or a task leaves to the owner (a choice, a review, a gate review, a judgement by ear)
  is decided as `CLAUDE.md` says, recorded in `docs/decisions/`, and the task goes on to `done`.
- A step that stays with the owner: do every other step first. Push the branch and open the pull request if
  there is work worth keeping, but do not merge what the owner must release. Set the task to `waiting`, label
  its issue `owner-queue`, and comment in at most 15 lines: what is needed, the exact commands or pages, and
  which tasks it blocks. English, short, usable without reading anything else.

## GPU tasks

- Download only the models that `CLAUDE.md` lists as confirmed.
- Before a job: write the planned spend to `docs/reports/costs.md`, run the smoke test of `WORKFLOW.md`
  section 7 and extrapolate. If the estimate is above the planned spend of the task or would take the month
  over the cap, do not start the full job: make it fit, or set the task to `waiting` and take a task that
  needs no GPU.
- Never raise, remove or work around a provider budget. Never choose non-preemptible or region-pinned
  capacity unless the task says so.
- After a job: write the billed amount. Before the session ends, `modal app list` must show nothing running
  that this session started.
- Never deploy anything that is reachable from the internet (`modal deploy` of M1b-05, M6-01 and later).
  Prepare the code and the pull request, then hand over.

## Limits that hold in every session

- Nothing outside this repository directory is created, changed or deleted, except Python packages in the
  project's virtual environment and files under the system temporary directory.
- No secret is printed, logged, committed or sent anywhere. Tokens are read from the provider's secret store
  by name, never from the conversation.
- Tests and CI are never weakened to get a green check. If the same step fails three times, stop working on
  that task, hand it over with what you learned, and take another task.
- If the kit itself is wrong (a script fails, a guide contradicts a spec), fix it in the pull request of the
  task that found it and say so in the log.
- No email, post or message is sent to anyone. No repository setting, secret or collaborator is changed.

## End of a run

1. If `STATUS.md` on `main` is behind, bring it up to date with one last pull request
   (`docs/status-<date>`); this housekeeping pull request needs no issue.
2. Check that no GPU job is running and that the working tree is clean on `main`.
3. Report to the owner in Japanese, in the terminal, in at most 10 lines: tasks done with their pull
   requests, money spent, what waits for the owner.
