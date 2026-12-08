# M1b-07: latency and billing measurement

Built and tested without a device and without a deployment: every number waits for the owner's session below.
No human listened, and no browser has run the measurement mode yet.

| Built | Where | Checked by |
|---|---|---|
| Measurement mode of the page, `?measure` | `web/site/measure.js`; `playout-worklet.js`, `app.js`, `index.html` | `tests/web/measure.test.mjs`, `app.test.mjs`, `worklets.test.mjs` |
| The ledger beside the provider's bill | `scripts/reconcile_billing.py` | `tests/test_reconcile_billing.py`, on a made-up bill |

Definitions (spec 07, "Measurement mode" and "Cost model"):

- **Latency.** One clock, the frames of the AudioContext, in steps of 128. A turn is the take-over of spec 06: speech of 1.04 s or more, where quiet up to 0.48 s ends nothing (visitor: microphone beyond ±256; agent: what the playout worklet plays beyond ±1024). Response: end of a visitor's turn to the start of the agent's next. Stop: start of a visitor's turn inside the agent's to the end of that turn. Fake engine: path delay, start to start and end to end. The median loopback delay (5 bursts, a microphone stream without echo cancellation) is added to each.
- **Bill.** It matches when every lease is settled and the leases were billed at least what the provider billed for the worker from `--since` on (the GPU's bill times 1.32; the gateway is outside the ledger: decision 0065). The ledger may bill more, up to what the leases reserved; the surplus is printed, not judged.

## Targets (the owner, 2026-12-08)

| Measure, from the owner's Mac in California | Target |
|---|---|
| Response latency in the browser, median | <= 1.0 s (E3 of spec 06, taken as it is) |
| Stop latency in the browser, median | <= 1.0 s (E4 of spec 06, taken as it is) |

Route (b) is tried only if route (a) misses one of the two.

What a visitor in Japan adds is one round trip more of the way to the entry point, in each latency [Inferred:
general figures of design-plan 9.6 and of the public cloud maps, nothing measured from Japan]:

| Route | Round trip from California | From Japan | A visitor in Japan adds |
|---|---|---|---|
| (a) entry point in US East | 60 to 80 ms; step 4 measures it | 150 to 200 ms | about 70 to 140 ms |
| (b) entry point and containers in US West | 10 to 25 ms | 100 to 130 ms | about 75 to 120 ms, on a way about 50 ms shorter |

## The owner's session

On this branch, with the profile, secrets and variables of `docs/reports/M1b-05-deploy.md`.
A visitor has 2 sessions a day: leave out `smoke_deploy.py visit`. A store reset is allowed before step 6 only.

1. SQL console of the store: `DELETE FROM lease; DELETE FROM period; UPDATE slot SET lease_id = NULL;`
2. Fake engine: step 7 of M1b-05 (deploy, `WORKER`, `GATEWAY`).
3. The page: `rm -rf /tmp/saplex-site && cp -R web/site /tmp/saplex-site && sed -i '' "s|^const SERVER = .*|const SERVER = \"$GATEWAY\";|" /tmp/saplex-site/app.js && python -m http.server 8080 -d /tmp/saplex-site` (and `SITE_KEY`, if the fourth session set one).
4. The round trip to the entry point, five times: `curl -o /dev/null -s -w '%{time_connect}\n' "$GATEWAY/"`. Then Chrome, loudspeakers and no headphones, a quiet room: `http://localhost:8080/?measure`. After the check button five beeps come: stay silent until the page asks for a voice. In the conversation say a loud "aaa" for 2 s, then 3 s of nothing, ten times; End. Copy the nine lines on the ended page, and `modal app logs saplex-demo | grep -E "region:|conversation:|forwarded:"`.
5. Baseline closed, cold start three times: steps 9 and 10 of M1b-05.
6. Wait 4 minutes after the last `worker` run and for the next UTC hour: `SINCE=$(date -u +%Y-%m-%dT%H)`. From here on nothing but step 7.
7. Baseline open: `SAPLEX_OPEN=1 SAPLEX_ORIGINS=http://localhost:8080 SAPLEX_ENGINE=llm_jp_moshi modal deploy --strategy recreate -m saplex.serve.cloud_app`. Chrome as in step 4: 3 minutes of conversation, 6 questions of 2 s or more, each after the agent has ended, and 4 sentences of 2 s spoken into the agent's speech. Copy the nine lines and count the turns you spoke.
8. Step 9 of M1b-05 again at once (closed, both checks), then step 13 (everything down).
9. Two hours later or the next day: `MODAL_PROFILE=saplex-demo modal billing report --for 'this month' --resolution h --show-resources --json > /tmp/bill.json`, `read -rs SAPLEX_LEDGER_DSN && export SAPLEX_LEDGER_DSN`, `python scripts/reconcile_billing.py /tmp/bill.json --since "$SINCE"`. Paste what it prints.

## Results

Latency by route, in ms at the mouth and the ear. Route (a): the default entry point; regions from the `region:` lines.

| Route | Engine | Gateway / worker region | Added: loopback (bursts heard) or browser's sum | Measure | n | Median | p90 |
|---|---|---|---|---|---|---|---|
| (a) | fake | | | path delay at the start | | | |
| (a) | fake | | | path delay at the end | | | |
| (a) | baseline | | | response latency | | | |
| (a) | baseline | | | stop latency (and not stopped) | | | |
| (a) | | | | round trip to the entry point (`time_connect`, five) | 5 | | |
| (b) | | | | not run: only if (a) misses a target. `routing_region` is no setting of `cloud_app.py`, is fixed at the first deployment of an app, costs 1.75 times on both Servers, and WebSockets on that route are not documented | | | |

Turns of step 7: spoken ___, `turns: visitor` ___ (more than spoken: the echo of the agent was taken for speech).

Billed versus ledger: the output of step 9.

| Day (UTC) | Leases | Reserved (cents) | Billed (cents) | App (USD) | Worker (USD) | Ledger - worker |
|---|---|---|---|---|---|---|
| | | | | | | |

## What stays unknown

- [Inferred] Chrome runs the mode as the stand-ins of the tests do: `currentFrame` in the worklet, a second microphone stream without echo cancellation beside the first, one message per 128 frames.
- [Inferred] The stream of the session is as late as the raw one: if echo cancellation adds delay, every latency is short by it. Without a burst heard, the added delay is the browser's own estimate.
- [Inferred] The fake engine answers frames beyond -30 dBFS and the page takes -42 dBFS for speech: a soft voice gives no tone, and the path delay is long at the start and short at the end by the rise and fall of the voice.
- [Inferred] The report of the demo workspace has the rows of the main one (texts `cost`, `description`, `interval_start` in UTC, `resource`; read in saved reports of M0-09 and M1b-02). Any other shape stops the script by name.
- [Inferred] The worker's bill is the GPU's bill times 1.32 (the price lock: 4 cores and 16 GiB beside the A10). The provider bills the cores a container uses beyond those it reserved: an engine that uses more than 4 would make the worker's bill larger than this (decision 0065). The fake engine has no GPU: step 9 judges the baseline's leases, which is why `SINCE` starts after the fake engine.
