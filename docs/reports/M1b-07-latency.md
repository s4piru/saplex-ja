# M1b-07: latency and billing measurement

**Skipped as a session of its own (the owner, 2026-12-08; decision 0067).** The code below is merged, tested
without a device and without a deployment. Its two checks run in the sessions of M6, on the engine that goes
public: the measurement mode in the 3-minute conversation of `docs/reports/M6-01-live.md`, the bill after the
sessions of `docs/reports/M6-03-tests.md`. No browser has run the measurement mode yet; no number is here.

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
| (a) entry point in US East | 60 to 80 ms; the session of M6-01 measures it | 150 to 200 ms | about 70 to 140 ms |
| (b) entry point and containers in US West | 10 to 25 ms | 100 to 130 ms | about 75 to 120 ms, on a way about 50 ms shorter |

Not measured under this task: the path delay with the fake engine, the latencies and three cold starts of the
baseline in the browser, the bill of the baseline.

## What stays unknown

- [Inferred] Chrome runs the mode as the stand-ins of the tests do: `currentFrame` in the worklet, a second microphone stream without echo cancellation beside the first, one message per 128 frames.
- [Inferred] The stream of the session is as late as the raw one: if echo cancellation adds delay, every latency is short by it. Without a burst heard, the added delay is the browser's own estimate.
- [Inferred] The fake engine answers frames beyond -30 dBFS and the page takes -42 dBFS for speech: a soft voice gives no tone, and the path delay is long at the start and short at the end by the rise and fall of the voice.
- [Inferred] The report of the demo workspace has the rows of the main one (texts `cost`, `description`, `interval_start` in UTC, `resource`; read in saved reports of M0-09 and M1b-02). Any other shape stops the script by name.
- [Inferred] The worker's bill is the GPU's bill times what the whole worker costs for each USD of its GPU (the
  price lock; 1.32 for the baseline). The provider bills the cores a container uses beyond those it reserved: an
  engine that uses more would make the worker's bill larger than this (decision 0065).
