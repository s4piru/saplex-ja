# 0159 The public demo's budget is $100 a month (M7-C5)

The owner, 2026-12-14. **Choice:** the public demo's serving budget is $100 a month, replacing the $40 of plan v2's
budget paragraph. It is the ledger's month cap, `SAPLEX_MONTH_CENTS=10000`, which is also the gateway's default when
the variable is empty (`src/saplex/serve/gateway.py`); the day cap stays the gateway's default, 60 GPU-minutes of the
worker's host. It is spent in the saplex-demo workspace and is separate from the $2,000 of the runs workspace.
**Reason:** the owner's budget for the release; Lemon's settings already carry the $100 (its pull request #3).
**Undo:** the owner's; set `SAPLEX_MONTH_CENTS` in the gateway's settings and the paragraph in plan v2, section 0.
