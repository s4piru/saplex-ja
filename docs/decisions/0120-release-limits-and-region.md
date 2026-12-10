# 0120 The release: `us-west`, sessions of 60 s, 20 s of silence

- **Choice (the owner's, 2026-12-09):** the gateway, the worker and the routing of both servers in `us-west`
  (Oregon), one narrow region (follows 0062). A session ends 60 s after its ticket (was 180 s), a hard stop of the
  gateway, and after 20 s without user speech (was 45 s). Two sessions of a visitor a day and 60 GPU-minutes stay.
- **What follows:** a lease is the cold start, 60 s and 60 s: the paper engine reserves 193 cents of the 1119 of a
  day (`docs/reports/M7-C5-release.md`). `scripts/check_live.py` and `measure_live.py` keep 180 s and 45 s. A
  session of the load test speaks 50 s (was 60 s, which the cap would end with `deadline`; plan v2, section 1).
- **Undo:** `SAPLEX_GATEWAY_REGION=us-east` (the worker and the routing follow it); `SAPLEX_SESSION_S=180
  SAPLEX_SILENCE_S=45` at the deployment, and the defaults of the page (`limits` of `app.js`; decision 0122).
