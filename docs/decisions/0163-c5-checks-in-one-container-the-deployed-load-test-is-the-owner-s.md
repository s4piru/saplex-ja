# 0163 C5 checks the final engine in one container; the deployed load test rides the owner's staging (M7-C5, M7-L2)

**Choice:** C5 and L2 run on the temporary server of `scripts/check_live.py` (the worker as deployed and a gateway on
the loopback interface, a ledger in memory, nothing reached from outside): levels 2 and 3 with the head on and off,
20 sessions through the gateway, Lemon's `tools/live-check.mjs`, and the cold start of the final engine. The load
test of the deployed app (20 sessions, both `region:` lines) and one start and one restore of the memory snapshot
are one command each in the owner's staging steps (Lemon, M7-L5); the snapshot stays off by default (decision 0138).
**Reason:** a deployed app needs the Secret `saplex-demo` (a Postgres store, a Proxy Auth Token, the bot check's key):
the runs workspace has none, and secrets, accounts and public deploys are the owner's (2026-12-14, section 7).
**Undo:** the owner runs step 1 of `docs/reports/M7-C5-release.md` ("Left for the final engine") in the runs workspace.
