"""Render docs/guide/M*.md and docs/guide/README.md from tasks/tasks.json.

Usage: python scripts/render_guides.py          (writes the files)
       python scripts/render_guides.py --check  (exits 1 if a file is out of date)
"""

import sys

from tasklib import ROOT, bullets, load, task_markdown

GUIDE = ROOT / "docs" / "guide"
STATUS_HEAD = "| Task | Title | Depends on | Status | PR |\n|---|---|---|---|---|\n"


def planned(tasks):
    return sum(t["budget_usd"] or 0 for t in tasks)


def milestone_page(key, meta, tasks):
    edges = [f"    {d.replace('-', '_')} --> {t['id'].replace('-', '_')}" for t in tasks for d in t["depends"]]
    nodes = [f"    {t['id'].replace('-', '_')}[{t['id']}]" for t in tasks]
    return "\n".join(
        [
            f"# {key} {meta['title']}",
            "",
            f"**Objective.** {meta['objective']}",
            "",
            f"Effort: {meta['days']} working days. Planned GPU spend: ${planned(tasks)}. Tasks: {len(tasks)}.",
            "",
            "## Gate",
            "",
            bullets(meta["gate"]),
            "",
            "## Task graph",
            "",
            "Arrows point from a task to the tasks that need it. Tasks of other milestones appear when depended on.",
            "",
            "```mermaid",
            "flowchart LR",
            *nodes,
            *edges,
            "```",
            "",
            "## Tasks",
            "",
            *[task_markdown(t) for t in tasks],
        ]
    )


def index_page(milestones, tasks):
    rows = [
        f"| [{k}]({k}.md) | {m['title']} | {sum(1 for t in tasks if t['milestone'] == k)} | {m['days']} "
        f"| ${planned([t for t in tasks if t['milestone'] == k])} |"
        for k, m in milestones.items()
    ]
    return "\n".join(
        [
            "# Implementation guide",
            "",
            "Generated from `tasks/tasks.json` by `scripts/render_guides.py`. Edit the JSON, then render.",
            "",
            "1. Read `WORKFLOW.md` once. For an unattended run over many tasks, read `AUTOPILOT.md` too.",
            "2. Open the guide of the current milestone and take the first task whose dependencies are done",
            "   (`STATUS.md` is the progress table).",
            "3. Follow the task: goal, files, steps, tests, done-when. The spec files it names are the contract.",
            "",
            "| Milestone | Title | Tasks | Days | Planned GPU spend |",
            "|---|---|---|---|---|",
            *rows,
            "",
            f"Total planned GPU spend over all tasks: ${planned(tasks)} (allowances by tranche are in",
            "`docs/spec/08-costs-licenses-risks.md`; the difference is contingency).",
            "",
            "Sizes: S = under half a day, M = about a day, L = two to three days. A task marked GPU has a",
            "planned spend that is never exceeded. A task marked 'needs the human' has at least one step that",
            "only the owner can do; the agent does the rest and hands that step over (`AUTOPILOT.md`).",
            "",
        ]
    )


def status_page(tasks):
    return (
        "# Status\n\nStatus is one of: todo, doing, done, waiting (needs the owner, see the issue), skipped.\n"
        "A status change rides in a pull request: the task's own, or the housekeeping one at the end of a run.\n\n"
        + STATUS_HEAD
        + "".join(f"| {t['id']} | {t['title']} | {', '.join(t['depends']) or '-'} | todo | |\n" for t in tasks)
    )


def main():
    milestones, tasks = load()
    files = {GUIDE / "README.md": index_page(milestones, tasks)}
    for key, meta in milestones.items():
        files[GUIDE / f"{key}.md"] = milestone_page(key, meta, [t for t in tasks if t["milestone"] == key])
    stale = [p for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if "--check" in sys.argv:
        sys.exit(f"out of date: {[p.name for p in stale]}" if stale else 0)
    for p, text in files.items():
        p.write_text(text, encoding="utf-8")
    status = GUIDE / "STATUS.md"
    if not status.exists():  # never overwrite progress
        status.write_text(status_page(tasks), encoding="utf-8")


if __name__ == "__main__":
    main()
