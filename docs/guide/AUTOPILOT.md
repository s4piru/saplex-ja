# Autopilot

How the agent runs many tasks in one unattended session. The owner starts the session with a short prompt
that sets the switches below. `CLAUDE.md` holds the standing authorizations (working without confirmation,
merging your own green pull requests). `WORKFLOW.md` is still the procedure for each single task.

## Switches (set in the owner's prompt)

| Switch | Values | Value when not stated, or when you are unsure |
|---|---|---|
| GPU spending | `off`, or `on for <milestones>` | off |
| Models confirmed | the models whose terms the owner has read and accepted | none |
| Upstream English weights | `skip`, or `private verification allowed` | skip |
| Ahead of gate | `none`, or a list of task IDs | none |

After a context compaction, read this file, `STATUS.md` and the open `owner-queue` issues again. If the
owner's switches are no longer visible in the conversation, use the values of the last column.

## Loop

1. `git switch main && git pull --ff-only`. Read `docs/guide/STATUS.md` and the open issues labelled
   `owner-queue` with their comments (an owner comment on such an issue is the answer to it).
2. Take the first task in table order that is `todo`, or `waiting` with an answer, and that can start:
   - every task it depends on is `done` or `skipped`; or the owner listed it under "Ahead of gate" and
     every dependency that is not a gate review is `done` or `skipped`;
   - for a GPU task: GPU spending is on for its milestone and `modal token info` succeeds.
3. Do the task as `WORKFLOW.md` says: issue, branch, tests and code, `make check`, pull request, green CI,
   merge. Update `STATUS.md` in the same pull request.
4. Go to 1. Stop only when no task can start.

Do not ask "shall I continue?" between tasks or milestones. Do not stop because one task is blocked: tasks
that do not depend on it can still run (M1b next to M0, for example).

## Handing a step to the owner

Do every step of the task that does not need the owner first. Then:

- **Every "Done when" item is met without the owner** (what is left is an impression or a second look: a
  listening note, a skim of hand-labelled fixtures). Merge, set the task to `done`, and open an issue
  `[review] <TASK-ID> <what to look at>` labelled `owner-queue` with the exact file, command or link.
- **A "Done when" item needs the owner** (an account, a license, a decision between options, an approval, a
  judgement by ear). Push the branch and open the pull request if there is work worth keeping, but do not
  merge it. Set the task to `waiting`, label its issue `owner-queue`, and comment on the issue: what is
  needed, the exact commands or pages, and which tasks it blocks.
- A gate review (`M*-gate.md`) is always the second case: write the report with every value and a
  recommendation, then wait for the owner's approval.

A good hand-over can be acted on without reading anything else. Write it in English, short and specific.

## GPU tasks

- Run them only when GPU spending is on for the task's milestone. Otherwise the task is `waiting`.
- Download only models named under "Models confirmed". The authors' English weights additionally need
  "Upstream English weights: private verification allowed"; with `skip`, write the reports of M0-10 and
  M0-11 as "skipped (license not confirmed)" and mark those tasks `skipped`.
- Before a job: write the planned spend to `docs/reports/costs.md`, run the smoke test of `WORKFLOW.md`
  section 7 and extrapolate. If the estimate is above the planned spend of the task, do not start the full
  job: hand the decision to the owner.
- Never raise, remove or work around a provider budget. Never choose non-preemptible or region-pinned
  capacity unless the task says so.
- After a job: write the billed amount. Before the session ends, `modal app list` must show nothing running
  that this session started.
- Never deploy anything that is reachable from the internet (`modal deploy` of M1b-05, M6-01 and later).
  Prepare the code and the pull request, then hand over.

## Running ahead of a gate

Off unless the owner lists task IDs. A listed task may start when all its dependencies except gate reviews
are `done` or `skipped`, and only if it needs no GPU and no owner step. Label its pull request `ahead-of-gate` and add it
to the list "Built ahead of the gate" in the next gate report, so that the gate review re-checks it against
the measured values.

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
3. Report to the owner in Japanese, in the terminal:
   - tasks finished, with pull request numbers;
   - tasks `waiting` or `skipped`, each with what the owner has to do (commands and links), most blocking first;
   - money spent against the planned amounts;
   - anything that surprised you or that contradicts the plan.
