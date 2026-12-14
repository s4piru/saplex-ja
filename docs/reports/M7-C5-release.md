# M7-C5 Release preparation: the code parts and the owner's release settings

Nothing deployed. The code parts (#240, #244) and the owner's settings; the final engine checked last (#354).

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

## The final engine (main fc19823, 2026-12-14; one container, nothing reached from outside, decision 0163)

C2 pack at T1.0, no nudge (0160); head `M7-D3/20261214T062358Z` (0162); cache `6b93bc8a6bacb048` published first
(`M7-C5/20261214T103545Z`). Levels 2 and 3 (`check_live.py`, 180 s / 45 s), 16 conversations of 5 turns, head on
`ap-sPis1XVqQi73gcgLIVYM8H`, off `ap-uo76vdhfubUmsK2zMXAxXQ`; answered per turn; early; p50 / p90 s:

| Way (conversations) | Head on | Head off |
|---|---|---|
| dev room (4); dev silence (3) | 4 3 4 4 4; 3; 0.64 / 0.88. 3 2 3 3 3; 0; 0.64 / 1.20 | 3 4 4 3 4; 2; 0.60 / 0.88. 3x5; 2; 0.64 / 0.96 |
| ojt (4) | 4x5; 0; 0.64 / 0.80 | 4 4 3 3 4; 2; 0.64 / 0.98 |
| page served (3); plain (2) | 3x5; 1; 0.56 / 2.93. 2x5; 1; 0.64 / 1.54 | 3x5; 3; 0.56 / 0.85. 2x5; 2; 0.56 / 2.96 |
| Pooled per turn (0.9 = 14.4 of 16) | 16 14 16 16 16 (78/80) | 15 16 15 14 16 (76/80) |
| Step p99 max / longest, over 80 ms; ready | 56.2 / 57.5 ms, 0; 1.39-1.45 s | 54.3 / 58.4 ms, 0; 1.40-1.52 s |

**Known limit for gate 4, no rerun (decision 0167): the bar of 0.9 per turn is missed at one turn each (14/16).** Each
miss is one conversation: head on `…105648Z-1002` (dev room), `…110030Z-1005` (dev silence), turn 2; head off
`…105517Z-1001` (dev room, turns 1, 4), `…110256Z-1007` (ojt, turns 3, 4). p50 passes in every way. Head on: 16 of 16
with the head, 49 delegations in 10 conversations, 56 scripts, 45 confirmed.

**Load, 20/20** (`check_release.py`, the release's 60 s / 20 s, `ap-MlxEJF4cKTeSIPyH5E0rXJ`; 10 head on, 10 off;
Turnstile's test key): ready 1.39-1.45 s, packets 41 ms after their frame (latest 61), 0 ms lost, leases settled, p99
54.8 ms, none over 80. **Lemon's `tools/live-check.mjs`** (Lemon 7193a37, same app): `ok` in all three; engine
`saplex-ja`, revision `M7-C2/20261214T000634Z`, frameSamples 1920, packetsUp 238 / Down 59, bargeIn, closeReason `end`,
no headFallback; mode (= requestedMode), timeToFirstAudioMs, seconds, captions: smart while the head builds 110, 36.5
(30 of them waiting for the head) 「ええ、はい、わかります。」; then direct 111, 6.3 「はい、お手伝いわかりました。」; smart 110, 6.3, as the first.

Cold start (`measure_start.py --starts 1`, new containers), s from boot to ready / head built (call to boot):
`M7-C5/20261214T111513Z` us-east 89.9 / 120.5 (4.1), `…111910Z` eu-north 90.7 / 122.0 (9.3), `…112143Z` mx 95.8 /
128.2 (6.3), `…112419Z` us-east 88.7 / 117.5 (4.9). Worst call to ready about 102 s, to built 134.5 s: Lemon waits
180 s direct, 240 s smart (0167); a start without the cache (about 378 s) is outside both.

Left for the owner's staging (0163, Lemon M7-L5): the release (step 3 of `M6-release.md` with `SAPLEX_HEAD`, from main
after D5), the deployed load test (both `region:` lines `us-west`), one start and one restore of the memory snapshot,
iPhone and Android (step 5 of `M6-03-tests.md`). Cost $9.35 (`costs.md`).

**At the release pair (M7-L5, saplex-ja c2aff5b with Lemon bf680cd, the same commands):** levels 2 and 3 head on
16 14 16 16 16 (78/80, `ap-58UIuWge93qT4YRhEcpnKL`), off 14 16 16 16 15 (77/80, `ap-CTiqzJRcsDjVMe5hbELpR0`): one
turn under 14.4 each, the known limit of 0167; p50 by way 0.56-0.76 s; one step in each run over 80 ms (89.6, 87.6;
C5 none). Load 20/20 (ready 1.42-1.48 s, 0 ms lost, p99 55.0 ms) and Lemon's live check `ok` three times
(`ap-AY0raiXumDWLa5fLDglc7T`, smart while the head builds 40.7 s). Level 1 `make check` at c2aff5b passed. $6.84.
