"""The task list is consistent and the rendered guides are up to date."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "tasks" / "tasks.json").read_text(encoding="utf-8"))
TASKS = DATA["tasks"]


def test_ids_are_unique_and_match_their_milestone():
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids))
    assert all(t["id"].startswith(t["milestone"] + "-") and t["milestone"] in DATA["milestones"] for t in TASKS)


def test_dependencies_exist_and_come_first():
    seen = set()
    for t in TASKS:
        assert set(t["depends"]) <= seen, t["id"]
        seen.add(t["id"])


def test_branches_are_unique_and_well_formed():
    branches = [t["branch"] for t in TASKS]
    assert len(branches) == len(set(branches))
    assert all(
        b.split("/")[0] in {"feat", "fix", "test", "docs", "chore", "exp"} and t["id"] in b
        for b, t in zip(branches, TASKS, strict=True)
    )


def test_every_task_says_how_it_is_done():
    assert all(t["goal"] and t["files"] and t["steps"] and t["tests"] and t["done"] for t in TASKS)


def test_guides_are_in_sync_with_the_task_list():
    result = subprocess.run(
        [sys.executable, "scripts/render_guides.py", "--check"], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout
