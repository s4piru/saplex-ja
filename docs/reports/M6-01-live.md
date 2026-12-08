# M6-01 The paper engine in the live stack

Status: built and measured without a deployment, on the model of M3 (the profile of `main`). Open: the same
measurement on the model of M4, and the owner's session on the deployed stack (below).

## What was built

| Part | What it does |
|---|---|
| `SAPLEX_ENGINE=paper_ja` in `saplex.serve.cloud_app` | the worker on an H200 (8 cores, 128 GiB) with the image of `scripts/run_paper.py`; a lease gives it 300 s to start and reserves $1.52 in `us` (540 s, the idle 180 s and the end) |
| `saplex.serve.paper_worker` | the process of the authors' Python that opens the engine and serves the worker's app (their uvicorn 0.49.0 and websockets 16.0) |
| The relay's line `steps:` | for every conversation: the engine's step time at p50, p90, p95, p99, the longest step and its frame, the time beyond 80 ms |
| `scripts/measure_live.py` | one container with the worker of a deployment and a client on the loopback interface: 176 s at real-time pace in the voices of dev questions, then the reset check |

## Measured (2026-12-08, `M3-03/20261206T211542Z`, three containers, us-west)

`SAPLEX_TASK=M6-01 modal run --detach scripts/measure_live.py --data M3-03/20261206T150254Z`

| | Run 1 | Run 2 | Run 3 | Gate of M6 |
|---|---|---|---|---|
| Until the worker listens (s), weights on the volume | 154.3 | 158.3 | 152.8 | |
| `ready` after the first message (s): the prefill of a session | 1.39 | 1.39 | 1.39 | |
| Steps of the conversation of 176 s | 2,191 | 2,198 | 2,198 | |
| Step time p50 (ms) | 69.1 | 69.1 | 69.5 | |
| p90 | 72.3 | 73.9 | 72.1 | |
| p95 | 75.5 | 77.0 | 73.0 | <= 68: not met |
| p99 | 89.7 | 80.4 | 76.5 | < 80: met in one |
| Longest step (its frame) | 148.0 (1226) | 95.3 (513) | 144.6 (319) | |
| Milliseconds beyond 80, summed (steps) | 661 (56) | 68 (33) | 127 (12) | 940 ms at once is `stale` |
| Late frames of silence left out | 6 | 0 | 0 | |
| A mic packet at most this late (ms): the client | 433 | 163 | 165 | |
| An agent packet behind real time, p50 / p95 / max (ms) | 81 / 721 / 781 | 200 / 201 / 201 | 201 / 221 / 223 | |
| Ended with | `end` | `end` | `end` | |
| Agent audible (s), tokens | 28.9, 125 | 21.7, 95 | 21.7, 95 | |

- Reset between sessions: in run 3 two conversations of 24 s with the same seed and the same questions, with
  another conversation between them, gave the same 29 tokens (`same`: true). In runs 1 and 2 the pair said nothing
  (the model of M3 leaves the first two questions unanswered): equal, and no proof.
- Runs 2 and 3 are different containers and said the same 95 tokens in the long conversation; run 1, which left
  out 6 frames of silence, said others.
- The step time is that of M2-07 offline (p50 67 to 69 ms, p95 72 to 76 ms): the worker and the relay add nothing
  to a step. The engine keeps up with the 80 ms of a frame by about 11 ms, runs 0.2 s behind real time after its
  slow steps (the backlog that decision 0064 keeps), and no session came near `stale`.
- No human listened: "the conversation works" is here the reason `end`, the tokens and the audible seconds.

## Decisions that wait for the model of M4

- The gate "frame time p95 <= 68 ms" is not met by 5 to 9 ms, as since M2-07 (decision 0018, risk R15). The M6
  gate decides on the numbers of the released model.
- `cold_s` of 300 s: 155 s here, plus the start of a container and the first use of the image on a host.

## The owner's session (after M4-03 has set the profile)

In the demo workspace (`MODAL_PROFILE=saplex-demo`), with the settings of `docs/reports/M1b-05-deploy.md`:

1. The models, once: step 6 of M1b-05 (`fetch_models.py::fetch --full`), if that workspace has the baseline only.
2. The files of the profile, once (`<task>/<run>` as in `configs/serve/profile_ja.yaml`; the weights stay in the
   owner's two workspaces): `mkdir pack && modal volume get saplex-runs <task>/<run> pack/` in the main workspace,
   then `MODAL_PROFILE=saplex-demo modal volume create saplex-runs` and
   `MODAL_PROFILE=saplex-demo modal volume put saplex-runs pack/<run> <task>/<run>`.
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

Three runs of about 410 s on one H200 with 8 cores and 128 GiB: $2.33 billed (tag `M6-01`, 2026-12-08).
