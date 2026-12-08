# 0062 The gateway stays for a session and keeps the worker awake; the gateway in `us-east`, the worker in `us`

- **Choice:** the gateway stays 300 s after its last HTTP request, with 210 s for what is in flight, and asks the
  worker by HTTP every 30 s of a conversation; the worker keeps its 180 s. `SAPLEX_GATEWAY_REGION` is `us-east`
  (by the store; 1.75 on $0.055 an hour: $2.32 a day at most), `SAPLEX_WORKER_REGION` is `us`. The ledger prices
  the worker in its region: none 1.0, 131 cents a day; `us` 1.15, 151 (the default); `us-east` 1.75, 229.
- **Reason:** issue #19, 2026-12-07: the provider stops a Server by its HTTP requests, so the gateway was drained
  under a healthy conversation (1006 at 100 s); `stale` came in one deployment and not in the next, and nothing
  said where the containers ran. Each container now prints its region, each conversation its numbers.
- **Plan (the owner's):** the worker is pinned to `us-east` only if `stale` comes back in the next session.
- **Undo:** `SAPLEX_GATEWAY_REGION= SAPLEX_WORKER_REGION=` (no region, list prices); `FRONT_IDLE_S`, `PING_S`.
- Decided by the agent under the owner's standing delegation (2026-12-04); the two regions by the owner.
