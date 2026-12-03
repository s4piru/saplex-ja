# Work logs

One file per task: `docs/logs/<TASK-ID>.md`. One entry per commit, added in that same commit.
The log explains what was done and why in a few lines; it is not a copy of the diff.

```
# M0-03 Planner and builder

## 2026-12-05 feat(stream): add group planner
- What: dynamic-programming planner `plan_groups` with tier-1 and tier-2 candidates.
- Why: the merge/split loop of plan v1.1 did not terminate on some inputs.
- Tests: `make check` -> 41 passed.
- Next: builder and gap filling.
```

Rules:

- Heading = date and commit subject. Four bullets at most: What, Why, Tests, Next (or Notes).
- Write numbers that were measured, with their units.
- If something surprising was found, say so here and open an issue if it needs follow-up.
