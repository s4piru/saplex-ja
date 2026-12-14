# 0173 No deployed 20-session load test on the release settings (M7-L5)

**Choice:** the deployed 20-session load test that decision 0163 left for the owner's staging is dropped as a step; it
stays in Lemon's `docs/release-ja.md` as optional. The load test's evidence is the one-container run, 20 of 20 twice
(C5 on fc19823, L5 on the release pair c2aff5b with Lemon bf680cd; `docs/reports/M7-C5-release.md`).
**Reason:** on the release settings it cannot pass: a visitor gets 2 sessions a day (the 3rd is refused, `quota`), and
the test token of `scripts/smoke_deploy.py` fails against the real Turnstile secret. Running it would need the public
app deployed with raised limits and a test secret. What staging adds (the real ledger, Turnstile, proxy, region) is
covered by `ops/smoke.sh staging` and the owner's own calls. **Undo:** the owner deploys a separate app with
`SAPLEX_VISITOR_SESSIONS=25` and Turnstile's test secret and runs `smoke_deploy.py visit … --count 20`.
