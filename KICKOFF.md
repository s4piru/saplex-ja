# Kickoff

For the owner. The repository `s4piru/saplex-ja` exists on GitHub (private, empty). These steps put the kit
into it and start the coding agent (Claude Code) on a local machine.

## 1. Once, by hand

```bash
mkdir -p ~/dev && cd ~/dev
gh repo clone s4piru/saplex-ja                     # warns that the repository is empty
unzip -o ~/Downloads/saplex-ja-implementation-kit-v2.zip -d ~/dev
cd ~/dev/saplex-ja
python3.12 -m venv .venv && source .venv/bin/activate
make setup && make check                           # ends with "55 passed"
git add -A
git commit -m "chore: bootstrap from the implementation kit (M0-01)"
git push -u origin main                            # the only direct push to main
sleep 15                                           # give GitHub a moment to register the CI run
gh run watch --exit-status "$(gh run list --branch main --limit 1 --json databaseId --jq '.[0].databaseId')"
```

Optional, needs GitHub Pro for a private repository: protect `main` so that every change goes through a
green pull request.

```bash
gh api -X PUT repos/s4piru/saplex-ja/branches/main/protection --input - <<'JSON'
{
  "required_status_checks": { "strict": false, "contexts": ["check"] },
  "enforce_admins": true,
  "required_pull_request_reviews": { "required_approving_review_count": 0 },
  "restrictions": null
}
JSON
```

## 2. Start an unattended run

Start Claude Code in the repository directory with the virtual environment active, and give it this prompt.
Edit the four switch lines first (`docs/guide/AUTOPILOT.md` explains them).

```
Autopilot run. Read CLAUDE.md, docs/guide/AUTOPILOT.md, docs/guide/WORKFLOW.md and docs/guide/STATUS.md,
then follow the loop in AUTOPILOT.md until no task can start. The bootstrap commit is already on main.

Switches:
- GPU spending: off
- Models confirmed: none
- Upstream English weights: skip
- Ahead of gate: none

I authorize you to merge your own pull requests into main of s4piru/saplex-ja with
`gh pr merge --merge --delete-branch` whenever the CI check "check" is green. Do not ask me for
confirmation. End with the report described in AUTOPILOT.md.
```

To continue later, in a new session or after an interruption, send the same prompt again: the loop starts
from `STATUS.md` and the open `owner-queue` issues.

## 3. What waits for you

`gh issue list --label owner-queue` lists everything only you can do: accounts, licenses, listening, gate
approvals. Answer in a comment on the issue, or do the step and close the issue, then start the next run.

With GPU spending off, the run can finish M0-01 to M0-08 and M1b-01, M1b-03, M1b-04, M1b-06. Everything
after that needs the cloud account of task M0-09.
