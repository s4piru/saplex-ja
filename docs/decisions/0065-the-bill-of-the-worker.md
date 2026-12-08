# 0065 The billing gate is judged on the worker's bill

- **Choice (2026-12-08, by the owner's standing delegation).** The gate of M1b "the billed amount of one test
  session matches the ledger" holds when every lease is settled and the leases were billed at least what the
  provider billed for the worker. `scripts/reconcile_billing.py` takes the worker's bill as the bill of the GPU
  times the worker's whole price over its GPU's price (1.32 for the baseline, from `locks/prices.json`).
- **Reason.** The gateway is outside the ledger by design (spec 07, "Cost model": at most $2.32 a day) and costs
  1 to 2 cents a visit, more than the margin of a lease; the provider's report has one line of cores and one of
  memory for the app, worker and gateway together. The ledger may bill more: the surplus is printed, not judged.
- **Undo.** Put the gateway's price into `cost()` of `saplex.serve.gateway` and compare the whole app (`share` 1
  and every resource).
