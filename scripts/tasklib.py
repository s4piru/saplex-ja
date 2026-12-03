"""Shared helpers for the task list (tasks/tasks.json is the single source of truth)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    data = json.loads((ROOT / "tasks" / "tasks.json").read_text(encoding="utf-8"))
    return data["milestones"], data["tasks"]


def bullets(items, numbered=False):
    return "\n".join(f"{i}. {x}" if numbered else f"- {x}" for i, x in enumerate(items, 1))


def task_markdown(task, heading="###"):
    """The text of one task, used both in the milestone guide and as the GitHub issue body."""
    budget = f"${task['budget_usd']}" if task["budget_usd"] else "-"
    depends = ", ".join(task["depends"]) or "-"
    spec = ", ".join(f"`docs/spec/{s}`" for s in task["spec"]) or "-"
    return "\n".join(
        [
            f"{heading} {task['id']} {task['title']}",
            "",
            "| Size | GPU | Planned spend | Needs the human | Depends on | Branch |",
            "|---|---|---|---|---|---|",
            f"| {task['size']} | {'yes' if task['gpu'] else 'no'} | {budget} | {'yes' if task['human'] else 'no'} "
            f"| {depends} | `{task['branch']}` |",
            "",
            f"**Goal.** {task['goal']}",
            "",
            "**Files**",
            "",
            bullets(f"`{f}`" for f in task["files"]),
            "",
            "**Steps**",
            "",
            bullets(task["steps"], numbered=True),
            "",
            "**Tests**",
            "",
            bullets(task["tests"]),
            "",
            "**Done when**",
            "",
            bullets(task["done"]),
            "",
            f"**Spec:** {spec}",
            "",
        ]
    )
