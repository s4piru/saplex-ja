# M6-01 The paper engine in the live stack

Status: built, and measured without a deployment on the model of M4 (stage 4b and talker v1, the profile of
`main`). Open: the owner's session on the deployed stack (below). **No human listened** (issue #51).

## Measured (2026-12-08, pack `M4-03/20261208T112843Z`, three containers)

`SAPLEX_TASK=M6-01 modal run --detach scripts/measure_live.py --data M3-03/20261206T150254Z`

| | Run 1 | Run 2 | Run 3 | Model of M3, three runs | Gate of M6 |
|---|---|---|---|---|---|
| Until the worker listens (s), weights on the volume | 140.8 | 148.8 | 148.8 | 153 to 158 | `cold_s` 300 |
| `ready` after the first message (s): the prefill of a session | 1.38 | 1.38 | 1.39 | 1.39 | |
| Step time p50 (ms), 2,199 steps in 176 s | 63.3 | 66.0 | 67.5 | 69.1 to 69.5 | |
| p90 | 64.5 | 66.8 | 71.1 | 72.1 to 73.9 | |
| p95 | 65.6 | 67.2 | 71.8 | 73.0 to 77.0 | <= 68: met in two |
| p99 | 67.6 | 68.3 | 73.3 | 76.5 to 89.7 | < 80: met |
| Longest step (its frame) | 89.2 (233) | 86.5 (233) | 105.4 (1980) | 95 to 148 | |
| Milliseconds beyond 80, summed (steps) | 9 (1) | 6 (1) | 42 (4) | 68 to 661 | 940 ms at once is `stale` |
| Late frames of silence left out | 0 | 0 | 0 | 6, 0, 0 | |
| An agent packet behind real time, p50 / p95 / max (ms) | 61 / 61 / 81 | 61 / 61 / 81 | 100 / 121 / 141 | 81 to 201 / 201 to 721 | |
| Ended with; agent audible (s), tokens | `end`; 15.2, 64 | `end`; 22.6, 82 | `end`; 22.6, 82 | `end` | |
| Reset: two conversations of 24 s with one between them | same 29 tokens | same 34 | same 34 | same in one, silent in two | |

- The frame-time gate (decision 0070): two of three containers meet the p95, all meet the p99, none comes near
  `stale`; the host decides the step time (63 to 68 ms at the median today). The gate stays; the owner's session
  reads the line `steps:` of its conversation.
- Runs 2 and 3 are different containers and said the same 82 tokens; a session starts from the same state.
- "The conversation works" is here the reason `end`, the tokens and the audible seconds.

## The owner's session

In the demo workspace (`MODAL_PROFILE=saplex-demo`), with the settings of `docs/reports/M1b-05-deploy.md`:

1. The models, once: step 6 of M1b-05 (`fetch_models.py::fetch --full`), if that workspace has the baseline only.
2. The files of the profile, once (the weights stay in the owner's two workspaces): in the main workspace
   `mkdir pack && modal volume get saplex-runs M4-03/20261208T112843Z pack/`, then
   `MODAL_PROFILE=saplex-demo modal volume create saplex-runs` and
   `MODAL_PROFILE=saplex-demo modal volume put saplex-runs pack/20261208T112843Z M4-03/20261208T112843Z`.
3. Closed: `SAPLEX_ENGINE=paper_ja modal deploy --strategy recreate -m saplex.serve.cloud_app`, the two checks of
   step 9, then step 10 three times (`smoke_deploy.py worker "$WORKER"`; the cold start as a visitor has it).
4. Open for the page on this Mac: `SAPLEX_OPEN=1 SAPLEX_ORIGINS=http://localhost:8080 SAPLEX_ENGINE=paper_ja modal
   deploy --strategy recreate -m saplex.serve.cloud_app`, then the page: `rm -rf /tmp/saplex-site && cp -R web/site
   /tmp/saplex-site && sed -i '' "s|^const SERVER = .*|const SERVER = \"$GATEWAY\";|" /tmp/saplex-site/app.js &&
   python -m http.server 8080 -d /tmp/saplex-site` (and `SITE_KEY`, if the fourth session of M1b-05 set one).
5. The round trip to the entry point, five times: `curl -o /dev/null -s -w '%{time_connect}\n' "$GATEWAY/"`.
6. The one visit, in measurement mode (decision 0067): Chrome, loudspeakers and no headphones, a quiet room,
   `http://localhost:8080/?measure`. After the check button five beeps come: stay silent until the page asks for a
   voice. Then 3 minutes of conversation: 6 questions of 2 s or more, each after the agent has ended, and 4
   sentences of 2 s spoken into the agent's speech. Copy the nine lines of the ended page, count the turns you
   spoke, and `modal app logs saplex-demo | grep -E "region:|steps:|conversation:|forwarded:"`.
7. Closed again (step 3 without the three runs), or go on with `docs/reports/M6-03-tests.md`; at the end step 13.

About $1.10 a visit with its cold start and its idle time; the workspace's limit of $42.50 holds about 35.

## Results of the session (to fill)

| Measure, in the browser on the owner's Mac in California | Target | n | Median | p90 |
|---|---|---|---|---|
| Response latency | median <= 1.0 s (E3 of spec 06; the owner, 2026-12-08) | | | |
| Stop latency (and not stopped) | median <= 1.0 s (E4) | | | |
| Round trip to the entry point (`time_connect`) | | 5 | | |
| Added by the device: loopback (bursts heard) or the browser's sum | | | | |
| Cold start until the worker listens, three runs | `cold_s` 300 s | 3 | | |
| Step time of the conversation, p95 | <= 68 ms | | | |

Route (b) (entry point and containers in US West, 1.75 times the price) is tried only if a median misses its
target. What a visitor in Japan adds: `docs/reports/M1b-07-latency.md`, about 70 to 140 ms on route (a).

## Cost

Six runs of about 400 s on one H200 with 8 cores and 128 GiB: $4.66 billed (tag `M6-01`, 2026-12-08).
