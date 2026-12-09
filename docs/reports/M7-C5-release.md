# M7-C5 Release preparation: the code parts

Tested locally only; nothing deployed, no GPU. Load test, levels 2 and 3 and devices wait for the final engine.

| Change | What |
|---|---|
| One region | `SAPLEX_WORKER_REGION` defaults to `SAPLEX_GATEWAY_REGION` (`us-east` both, 1.75x: a baseline lease 40 cents, a day 229). Two pinned regions of which neither contains the other (`us-east`/`us-west`, `us`/`eu`) raise `ValueError` before anything deploys; empty (no pin) and a broad region around the other (`us`/`us-east`) pass |
| `SAPLEX_APP` | the app's name (default `saplex-demo`); its gateway asks for the worker of that app, so the load test runs in an app of its own |
| `STALE_S` | 1.0 -> 1.5 s, the rule unchanged (decision 0113). Evidence: the 0.93 s uplink gap of M6-03 against a 0.94 s limit (spec 07, "Log"); the 1.3 s late downlink packet is outside the relay's reach. `check_stack.py` long burst 1.2 -> 1.8 s |
| Price | the worker beside the gateway costs 1.75 times the list price instead of 1.15 (about 1.52 times the GPU price of today's demo). The default cap of a day stays 60 GPU-minutes, so its amount in dollars rises by the same factor (151 -> 229 cents). The owner's choice at release: `SAPLEX_WORKER_REGION=us` restores the old price |

Release script: there is no `deploy7` in the repository; the release command is step 3 of `M6-release.md`. At release:
- **commit:** a checkout of `main` after D4 and D5 are merged (the image takes the package from the checkout);
- **pack:** `configs/serve/profile_ja_live.yaml` names `/runs/M4-03/20261208T112843Z` and its MD5s; it must name the
  final pack (thinker, talker, persona, voice prompt); the revision the worker reports follows from that path;
- **head:** `saplex.serve.paper_worker` calls `paper_ja.served` without `head`: D4 adds the switch to the command.

Left for the final engine (each a deployment or a GPU run):
1. Load test, 20 sessions, runs workspace (needs the Secret `saplex-demo` with a test store). The owner's step: the
   gateway is open, and `modal serve` cannot run it (`_gateway` finds the worker with `Server.from_name`, which Modal
   1.7.0 documents for a deployed app only; not tried). `SAPLEX_APP=saplex-c5-load SAPLEX_OPEN=1
   SAPLEX_ORIGINS=$ORIGIN SAPLEX_ENGINE=paper_ja SAPLEX_DAY_CENTS=3000 SAPLEX_VISITOR_SESSIONS=25 modal deploy -m
   saplex.serve.cloud_app`, then `python scripts/smoke_deploy.py visit "$GATEWAY" --origin $ORIGIN --seconds 60
   --count 20 --dropouts 0.02`, then `modal app logs saplex-c5-load | grep -E "region:|steps:|conversation:"` and
   `modal app stop saplex-c5-load -y`. Check: both `region:` lines name one region, and an H200 comes up in `us-east`
   (the code cannot know; if not, pin both elsewhere); a `stale` line gives the gap that ended it (decision 0113).
2. Levels 2 and 3, head on and off: `SAPLEX_TASK=M7-C5 modal run --detach scripts/check_live.py --data
   M1-10/<run id>,... --ways '[["dev", 4, true], ["dev", 3, false], ["ojt", 4, true]]' --other '{"ojt":
   ["/runs/M6-06/inputs/ojt", 4]}' --pages 3 --plain 2` (as M6-08); the head switch of `check_live.py` comes with D4.
3. iPhone (Safari) and Android (Chrome): step 5 of `M6-03-tests.md`, on the deployment of 1.
