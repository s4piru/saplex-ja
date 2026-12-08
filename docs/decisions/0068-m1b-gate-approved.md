# 0068 M1b gate approved on what exists; two conditions are checked in M6

- **Choice:** the gate of M1b is approved. Conditions 2 (no GPU without a ticket) and 3 (queue, disconnects,
  budget and cap without a GPU) are met. Condition 1 (a 3-minute conversation with the baseline from a browser)
  and condition 4 (the bill of a session beside the ledger) are not measured on the baseline: both are checked in
  the sessions of M6 on the paper engine (`M6-01-live.md` step 6, `M6-03-tests.md` step 7). No soft launch.
- **Reason:** the owner skipped the session of M1b-07 (decision 0067) and asked for the review on what exists;
  the deployed stack held a browser for 180 s with the fake engine, and the baseline answered behind the proxy.
  A failure of either check in M6 stops the release there, before anything is public.
- **Undo:** run steps 9 to 12 of `docs/reports/M1b-05-deploy.md` with the baseline and a browser.
- Decided by the coding agent under the owner's standing delegation (2026-12-04); the owner can overturn it.
