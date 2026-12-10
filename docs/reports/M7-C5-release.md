# M7-C5 Release preparation: the code parts and the owner's release settings

Tested locally only; nothing deployed, no GPU. Load test, levels 2 and 3 and devices wait for the final engine.

| Change | What |
|---|---|
| Region | both servers in `us-west` (Oregon; decision 0120, the owner's of 2026-12-09): `SAPLEX_GATEWAY_REGION` defaults to it and `SAPLEX_WORKER_REGION` to that of the gateway. Modal 1.7.0 also routes a server through a region named apart (`routing_region`, `us-east` unless told): both servers are now routed through the pinned narrow region. Two pinned regions of which neither contains the other raise `ValueError` before anything deploys |
| Session | 60 s from its ticket (was 180), a hard stop: the gateway ends it with `deadline` whatever the page or the worker does; the worker ends a connection at 70 s, and the gateway stays 180 s after its last request. 20 s without user speech end it with `silence` (was 45 s without user speech; decision 0121) |
| Scripts | the two limits are settings (`SAPLEX_SESSION_S`, `SAPLEX_SILENCE_S`). `check_live.py` and `measure_live.py` hold conversations of 176 s: they set 180 and 45 themselves, so levels 2 and 3 are measured as in M6-08. `smoke_deploy.py visit` speaks 50 s by default (was 160), and a session of the load test has 50 s (was 60: the cap ends it 60 s after its ticket). `check_stack.py` (40 s of a tone) fits as it is |
| Waits | the owner, 2026-12-10: a wait for the head that ends without a conversation (a countdown that runs out in any phase; a closed tab or DELETE during the hold) is no session but one of 3 waits per visitor hash per UTC day (`Limits.visitor_waits`, epoch -1 in the ledger, no schema change); its held time is billed to the day as before. With 3 waits or 2 sessions used (a lease not settled counts as both), the next POST gets `quota` until 00:00 UTC, sessions left or not: the page's screen of used-up sessions with the contact line, no new text. A wait in progress is never cut; a countdown ends 2 s before the lease's deadline at the latest (`CUT_S`), a wait. Counted sessions, billed whole as before: a DELETE while the engine starts, the reap at the lease's deadline |
| From #240 | `SAPLEX_APP` names the app (the load test runs in one of its own); `STALE_S` 1.0 -> 1.5 s (decision 0113) |

Sessions a day under the cap of 60 GPU-minutes, in `us-west` (1.75 times the list price), from `gateway.build`:

| | `paper_ja`, H200 | baseline, A10 |
|---|---|---|
| Price, cents a second (USD an hour); the cap of a day = ceil(price x 3600) | 0.3107 (11.19); 1119 cents | 0.0635 (2.29); 229 cents |
| Cold start in s: as a lease counts it / as measured | 300 / 162 to 210 | 180 / about 120 |
| Reserved for a lease = ceil(price x (cold + ticket 100 (60 before M7-C7) + session 60 + `IDLE_S` 180 + `TEARDOWN_S` 20)) | 206 cents (660 s; 193 before) | 35 cents (540 s; 32 before) |
| Billed at the end = ceil(price x (held + 200)): alone (held = cold as measured + 60) / warm (held = 60) | 132 to 147 / 81 cents | 25 / 17 cents |
| (a) GPU time, each visit alone: 3600 / (cold + 60 + 200) | 7 to 8 | 9 |
| (b) GPU time, back to back on a warm worker: (3600 - cold - 200) / 60 | 53 | 54 |
| (c) the ledger admits floor((cap - reserved) / billed) + 1: alone / warm / every lease at its reservation | 7 (7 to 8 before M7-C7) / 12 / 5 | 8 / 12 / 6 (7 before) |

Row (c) is what a day has: 7 sessions of the paper engine when each visitor finds the worker cold, 12 back to
back, never fewer than 5. The ledger bills every lease the idle time and the end (200 s), which the provider bills
once behind sessions back to back: after those 12 the GPU has run about 19 of the 60 minutes. Two sessions per
visitor bind first only for one visitor alone: a full day needs 4 to 6 visitors. The month's $100 holds 8.9 such
days. No session is billed above its reservation. Pinned by `test_the_release_reserves_this_much_...` (`test_cloud_app.py`).

Waits for the owner:
- **Idle time:** the 180 s after a session (56 cents on the H200) cost three times the session (19 cents). Unchanged.
- **Page:** two texts moved to the new numbers (the intro, the third, went with M7-D4): 「1 回の会話は最長 1 分です。20 秒間あなたの声が聞こえないと、会話は自動的に終了します。」, 「20 秒間声が聞こえなかったため、会話を終了しました。」. The time left was on the page already (「残り時間」 as `0:59`, counted from the `deadline` of `ready`; the server ends the session): it is now twice as large, and no text is new. 「まもなく終了します。」 still comes at 20 s left.
- **Silence:** the 20 s count from the user's last speech, as set: a visitor who listens for 20 s without a word is cut while the AI speaks (the review proposed counting either side's speech; not taken, it would let an AI that keeps talking hold the GPU to the cap).
- **Store:** decision 0062 put the gateway in `us-east` by the store, whose place is in the secret (not read). If it stays there, each transaction of the ledger (a poll, the ticket, the end) crosses the continent; no packet of audio does. `smoke_deploy.py visit` prints what a transaction adds to a poll. The provider's routing follows to `us-west`; whether routing there has a price of its own, the client does not say.

Release: no `deploy7` in the repository; the command is step 3 of `M6-release.md` with `SAPLEX_HEAD` (`M7-D4-switch.md`),
from `main` after D5. `configs/serve/profile_ja_live.yaml` names `/runs/M4-03/20261208T112843Z`: it must name the final pack.

Left for the final engine (each a deployment or a GPU run):
1. Load test, 20 sessions, runs workspace (needs the Secret `saplex-demo` with a test store). The owner's step: the
   gateway is open, and `modal serve` cannot run it (`Server.from_name` is for a deployed app). `SAPLEX_APP=saplex-c5-load
   SAPLEX_OPEN=1 SAPLEX_ORIGINS=$ORIGIN SAPLEX_ENGINE=paper_ja SAPLEX_DAY_CENTS=3000 SAPLEX_VISITOR_SESSIONS=25 modal
   deploy -m saplex.serve.cloud_app`, `python scripts/smoke_deploy.py visit "$GATEWAY" --origin $ORIGIN --seconds 50
   --count 20 --dropouts 0.02`, `modal app logs saplex-c5-load | grep -E "region:|steps:|conversation:"`, `modal app stop
   saplex-c5-load -y`. Check: both `region:` lines name `us-west`, and an H200 comes up there (the code cannot know;
   if not, pin both elsewhere); a `stale` line gives the gap that ended it (decision 0113).
2. Levels 2 and 3, head on and off: `SAPLEX_TASK=M7-C5 modal run --detach scripts/check_live.py --data
   M1-10/<run id>,... --ways '[["dev", 4, true], ["dev", 3, false], ["ojt", 4, true]]' --other '{"ojt":
   ["/runs/M6-06/inputs/ojt", 4]}' --pages 3 --plain 2` (as M6-08); head on needs `"head": true` in the first message
   of `check_live.py` and `SAPLEX_HEAD` (`M7-D4-switch.md`).
3. iPhone (Safari) and Android (Chrome): step 5 of `M6-03-tests.md`, on the deployment of 1.
