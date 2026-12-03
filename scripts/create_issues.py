"""Create GitHub labels, milestones and issues from tasks/tasks.json with the gh CLI. Idempotent.

Usage: python scripts/create_issues.py --milestone M0 [--dry-run]
       python scripts/create_issues.py --task M0-03 [--dry-run]
"""

import argparse
import json
import subprocess

from tasklib import load, task_markdown

LABELS = {
    "task": "0e8a16",
    "gpu": "d93f0b",
    "needs-human": "fbca04",
    "owner-queue": "b60205",
    "ahead-of-gate": "bfd4f2",
    "size:S": "c5def5",
    "size:M": "8db7e8",
    "size:L": "5319e7",
}


def gh(*args, check=True):
    return subprocess.run(["gh", *args], check=check, capture_output=True, text=True).stdout


def existing_titles():
    out = gh("issue", "list", "--state", "all", "--limit", "500", "--json", "title")
    return {i["title"] for i in json.loads(out)}


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--milestone")
    group.add_argument("--task")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    milestones, tasks = load()
    chosen = [t for t in tasks if t["milestone"] == args.milestone or t["id"] == args.task]
    if not chosen:
        raise SystemExit("no matching task")
    if args.dry_run:
        for t in chosen:
            print(f"[{t['id']}] {t['title']}")
        return
    for name, color in LABELS.items():
        gh("label", "create", name, "--color", color, "--force")
    for key in {t["milestone"] for t in chosen}:
        title = f"{key} {milestones[key]['title']}"
        gh("api", "repos/{owner}/{repo}/milestones", "-f", f"title={title}", check=False)  # fails if it exists
    have = existing_titles()
    for t in chosen:
        title = f"[{t['id']}] {t['title']}"
        if title in have:
            continue
        labels = ["task", f"size:{t['size']}"] + ["gpu"] * t["gpu"] + ["needs-human"] * t["human"]
        milestone = f"{t['milestone']} {milestones[t['milestone']]['title']}"
        gh("issue", "create", "--title", title, "--body", task_markdown(t, heading="##"),
           "--label", ",".join(labels), "--milestone", milestone)  # fmt: skip
        print("created", title)


if __name__ == "__main__":
    main()
