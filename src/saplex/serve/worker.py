"""The worker: the conversation of a session beside its engine (docs/spec/07-serving.md, section "Worker link").

The front of the relay runs in the gateway, on a CPU, and the model on a GPU that only the gateway may reach. The
conversation is paced here, where a frame of 80 ms pays no way through a network before the engine reads it. One
WebSocket connection is one conversation:

    gateway to worker   text   {"epoch": n, "seconds": s, "head": h}  what the ticket grants: the seed, the seconds
                                                                       left, the visitor's choice of the head
    gateway to worker          every message of the browser      mic packets and `end`, as they came
    worker to gateway          every message for the browser     `ready`, agent packets, `token`, and `closed` last

Nothing here keeps or logs a frame. A comment that begins with "Limit:" marks the place where a limit of spec 07 is
enforced.
"""

import asyncio
import json
import logging

from saplex.serve.admission import SESSION_S
from saplex.serve.relay import Grant, closed, conversation

WATCHDOG_S = SESSION_S + 10  # the worker ends a connection of this age: a session and 10 s for the gateway to end it
LAST_S = 2.0  # and waits this long for a gateway that reads no more to take its `closed`
BUILDING = b'{"building": true}'  # the body of its answer to an HTTP request while it builds what `build` builds

log = logging.getLogger(__name__)


def worker_app(engine, revision: str, token_text, build=None):
    """Return the ASGI app of the worker around `engine`, which the caller has opened.

    An HTTP request is answered with 200: the server listens only when the engine is open, so 200 says that it is
    ready; the body is BUILDING while `build` builds, and empty otherwise. A WebSocket connection is one
    conversation, held as `saplex.serve.relay.conversation` holds it for `engine`, the `revision` of its weights
    and `token_text`, the text of one of its tokens.

    `build`, if given, does the next piece of what the engine has left to build behind its start (the head of the
    paper engine, `paper_ja.PaperJaEngine.build`) and says whether one is left: from the start of the server (the
    ASGI lifespan) it is called in a thread, a piece at a time, each while no conversation runs. A connection that
    comes meanwhile waits for the piece that runs and goes before the next one. A piece that fails ends the
    build: the engine serves without what it was building, and the answer no longer says BUILDING, so that nobody
    is held to wait for what will not come.
    """
    converse = conversation(engine, revision, token_text)
    turn = asyncio.Lock()
    building = build is not None

    async def behind() -> None:
        nonlocal building
        try:
            more = True
            while more:
                # Limit: one conversation at a time, and nothing else on the engine while it runs. The lock is
                # fair: a connection that waits for it goes before the next piece.
                async with turn:
                    more = await asyncio.to_thread(build)
        except Exception:
            log.exception("the rest of the engine's start failed: it serves without it")
        building = False

    async def session(receive, send) -> str:
        message = await receive()
        if message["type"] != "websocket.receive":
            return "disconnect"
        granted = json.loads(message["text"])
        # The worker is not told the lease. A grant without `head` (a tool that talks to the worker) is head off.
        grant = Grant("", granted["epoch"], granted["seconds"], granted.get("head", False))
        return await converse(grant, asyncio.get_running_loop().time(), receive, send)

    async def app(scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await receive()  # lifespan.startup
            behind_it = asyncio.ensure_future(behind()) if build else None
            await send({"type": "lifespan.startup.complete"})
            await receive()  # lifespan.shutdown
            if behind_it:
                behind_it.cancel()
            await send({"type": "lifespan.shutdown.complete"})
        elif scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": BUILDING if building else b""})
        elif scope["type"] == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.accept"})
            # Limit: one conversation at a time. A second connection waits here until the first one has ended.
            async with turn:
                try:
                    try:
                        # Limit: no connection holds the GPU longer than a session lasts, whatever the gateway does.
                        reason = await asyncio.wait_for(session(receive, send), WATCHDOG_S)
                    except asyncio.TimeoutError:
                        reason = "deadline"
                    if reason != "disconnect":
                        await asyncio.wait_for(closed(send, reason), LAST_S)
                except (OSError, asyncio.TimeoutError):  # the gateway has gone, or takes no more
                    pass

    return app
