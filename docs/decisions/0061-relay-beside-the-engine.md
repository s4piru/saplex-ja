# 0061 The conversation of the relay runs in the worker, and the gateway passes its messages on

- **Choice:** `relay_app` keeps the front of a session in the gateway (Origin, `hello`, ticket, lease epoch, cap,
  `ended`); the conversation (pacing, `stale`, `silence`, the engine) runs in the worker, and the gateway pumps the
  messages of the browser and of the worker both ways over one WebSocket per session (spec 07, "Worker link").
  The relay calls the ledger in threads. This amends 0012, which held the engine behind one round trip per frame.
- **Reason:** the owner's session of 2026-12-07 (issue #19): every session closed with `stale` after 10 frames,
  and a transaction of the ledger took 0.66 s on the event loop. A round trip above 80 ms per frame grows the
  backlog until 400 ms; 0012 named this move for that case. A slow way now delays a session and does not end it.
- **Undo:** pass `conversation(engine, ...)` of an engine that makes a round trip per frame to `relay_app` again
  (`RemoteEngine` of commit ee7596e); the front, admission and the ledger do not change.
- Decided by the agent under the owner's standing delegation (2026-12-04).
