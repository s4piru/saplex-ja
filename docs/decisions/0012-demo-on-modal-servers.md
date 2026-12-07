# 0012 The demo runs on two Modal Servers, and the relay reaches the engine through one WebSocket per conversation

## Context

- M1b-05 names two variants for the GPU side: a web function with proxy auth, and a sandbox with a connect token.
  The documentation of Modal (read on 2026-12-03, client 1.7.0) leaves four things open for a web function: whether
  a WebSocket handshake passes proxy auth, whether a refused request starts a container, whether a connection
  outlives the 150 s limit of an HTTP request, and whether the messages of a WebSocket are kept with the "inputs
  and outputs" that Modal stores for up to seven days. `CLAUDE.md`: never record or store user audio.
- For a Server (`@app.server`, since client 1.5.1) it states the last three, and the first only in part: a request
  needs a Proxy Token unless the Server says `unauthenticated=True`, but a WebSocket handshake is named only for
  the session tokens of Sticky Sessions (`@modal.sessioned()`); a refused request gets 401 from the proxy and "will
  not contribute to autoscaler accounting"; request timeouts are left to the code; payloads are "not stored".
- The relay calls `engine.step` on its event loop, and spec 07 puts the relay on a CPU and the model on a GPU that
  only the relay reaches.

## Decision

- The worker and the gateway are Modal Servers that run uvicorn. The worker keeps the default (a Proxy Token), at
  most one container, 180 s of idle time. The gateway is the only one with `unauthenticated=True`.
- The engine stays in the worker. The relay holds `RemoteEngine`: one WebSocket per conversation, opened in `start`
  with the Proxy Token, one request and one answer per frame, closed when the relay reports the end of the session.
- Admission and the relay are one process behind one address, as the page expects. The relay has the event loop;
  admission answers each request in a thread.

## Consequences

- Not stated by Modal, so they are the first checks of the first deployment (`docs/reports/M1b-05-deploy.md`): a
  WebSocket handshake with a Proxy Token on a Server without sticky sessions (documented for session tokens), and
  the header in which the proxy names the address of the visitor. The seam to the other variants is the address
  and the headers of the worker in `saplex.serve.gateway`; nothing else knows how the worker is reached. If the
  handshake is refused, a Server with Sticky Sessions is the documented route for a WebSocket and is tried before
  the sandbox. It is not built: it needs a session that is started and ended with the Proxy Token,
  `@modal.sessioned()` on the worker, and another `warm`, because such a Server refuses a request without a
  session token.
- Every frame pays a round trip between gateway and worker inside its 80 ms: a step takes 48.1 ms on the A10, which
  leaves about 31 ms. M1b-07 measures it. If it is not enough, the relay moves next to the engine.
- The relay ends a conversation with `stale` when its loop is held up for 400 ms, and the bot check alone may
  wait 3 s. On the loop, one request with an allowed `Origin` and a bad token ended the conversation of another
  visitor (seen on the loopback interface with a bot check of 0.45 s). So admission and the sweep run in threads,
  and one lock gives the ledger one call at a time. The relay still calls the ledger on its loop when a ticket is
  redeemed and when a session ends; `scripts/smoke_deploy.py` prints what a transaction costs.
- A Server does not queue. While the gateway has no container, a request gets 503 from the proxy, so the page sends
  its POST again (the request key makes that safe), or the owner keeps one gateway container running.

## Status

Built on 2026-12-03 (M1b-05). The owner accepts or rejects it with the first deployment.
Amended on 2026-12-07 by `0061-relay-beside-the-engine.md`: the conversation of the relay runs in the worker, the
gateway passes its messages on without a round trip per frame, and the relay calls the ledger in threads. The two
Servers, the Proxy Token and the one process of admission and the front of the relay stand.
