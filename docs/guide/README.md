# Implementation guide

Generated from `tasks/tasks.json` by `scripts/render_guides.py`. Edit the JSON, then render.

1. Read `WORKFLOW.md` once. For an unattended run over many tasks, read `AUTOPILOT.md` too.
2. Open the guide of the current milestone and take the first task whose dependencies are done
   (`STATUS.md` is the progress table).
3. Follow the task: goal, files, steps, tests, done-when. The spec files it names are the contract.

| Milestone | Title | Tasks | Days | Planned GPU spend |
|---|---|---|---|---|
| [M0](M0.md) | Verification | 14 | 3-4 | $60 |
| [M1](M1.md) | Data pipeline (pilot) and talker v0 | 16 | 11-15 | $185 |
| [M1b](M1b.md) | Demo stack on a baseline model | 8 | 6-8 | $40 |
| [M2](M2.md) | Thinker stages 1 and 2 (half-duplex) | 8 | 6-8 | $280 |
| [M3](M3.md) | Stage 3 (full duplex) | 5 | 6-8 | $95 |
| [M4](M4.md) | Stage 4 (barge-in, backchannel) and talker v1 | 6 | 6-8 | $390 |
| [M5](M5.md) | Evaluation and baseline comparison | 4 | 5-6 | $510 |
| [M6](M6.md) | Switch the demo to the paper engine and release | 8 | 3-5 | $130 |
| [M7](M7.md) | Plan v2: voices, the ear and the head | 34 | - | $1294 |

Total planned GPU spend over all tasks: $2984 (allowances by tranche are in
`docs/spec/08-costs-licenses-risks.md`; the difference is contingency).

Sizes: S = under half a day, M = about a day, L = two to three days. A task marked GPU has a
planned spend that is never exceeded. A task marked 'needs the human' has at least one step that
only the owner can do; the agent does the rest and hands that step over (`AUTOPILOT.md`).
