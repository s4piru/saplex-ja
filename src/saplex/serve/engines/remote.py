"""The engine at the other end of a connection (docs/spec/07-serving.md, section "Worker link").

The relay runs on a CPU and the model on a GPU that only the relay may reach. `worker_app` is what the worker serves
around its engine, and `RemoteEngine` is that engine as the relay sees it. One WebSocket connection is one
conversation:

    relay to worker   text     {"seed": n}                                  a new conversation
    worker to relay   text     {"name": "...", "frame_samples": n}          it has begun
    relay to worker   binary   a frame of the user, float32 little-endian   one step
    worker to relay   binary   the frame of the agent, in the same format
    worker to relay   text     {"token": id or null, "kind": "...", "text": "..."}   what the step gave with it

Neither end keeps or logs a frame. A comment that begins with "Limit:" marks the place where a limit of spec 07 is
enforced.
"""

import asyncio
import json

import numpy as np

from saplex.serve.engines.base import StepOut

START_S = 5.0  # the worker answers the start of a conversation within this time; the handshake has as long
STEP_S = 1.0  # and a step within this one: a frame lasts 80 ms, and the relay closes on input that is 400 ms late
WATCHDOG_S = 190.0  # the worker ends a connection of this age: the 180 s of a session and 10 s for the relay to end it


class RemoteEngine:
    """The engine of the worker, for the relay. `start` opens a connection and `close` ends it.

    connect        returns a new connection to the worker, as `websockets.sync.client.connect` does: an object with
                   `send`, `recv(timeout)` and `close`
    name           of the engine that the worker runs; `start` raises if the worker names another
    frame_samples  of that engine
    """

    def __init__(self, connect, name: str, frame_samples: int) -> None:
        self._connect, self.name, self.frame_samples = connect, name, frame_samples
        self._socket, self._text = None, ""

    def open(self) -> None:
        """Nothing to load: the worker holds the model."""

    def start(self, seed: int) -> None:
        self.close()
        self._socket = self._connect()
        self._socket.send(json.dumps({"seed": seed}))
        began = json.loads(self._socket.recv(START_S))
        if began != {"name": self.name, "frame_samples": self.frame_samples}:
            raise RuntimeError(f"the worker runs {began}, not {self.name} with frames of {self.frame_samples}")

    def step(self, pcm: np.ndarray) -> StepOut:
        self._socket.send(pcm.astype("<f4").tobytes())
        audio = np.frombuffer(self._socket.recv(STEP_S), "<f4")
        told = json.loads(self._socket.recv(STEP_S))
        self._text = told["text"]
        return StepOut(pcm=audio, token=told["token"], kind=told["kind"])

    def token_text(self, token: int) -> str:
        """The text of the token of the last step, which is the only one that the relay asks about."""
        return self._text

    def close(self) -> None:
        """End the conversation. A connection that stays open keeps the worker from scaling to zero."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None


def worker_app(engine, token_text):
    """Return the ASGI app of the worker around `engine`, which the caller has opened.

    An HTTP request is answered with 200: the server listens only when the engine is open, so 200 says that it is
    ready. A WebSocket connection is one conversation. `token_text` gives the text of a token of the engine.
    """
    turn = asyncio.Lock()

    async def app(scope, receive, send) -> None:
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})
        elif scope["type"] == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.accept"})
            # Limit: one conversation at a time. A second connection waits here until the first one has ended.
            async with turn:
                try:
                    # Limit: no connection holds the GPU longer than a session lasts, whatever the relay does.
                    await asyncio.wait_for(_converse(engine, token_text, receive, send), WATCHDOG_S)
                except asyncio.TimeoutError:
                    await send({"type": "websocket.close", "code": 1000})

    return app


async def _converse(engine, token_text, receive, send) -> None:
    """Run one conversation until the relay ends the connection. An error of the engine goes on to the server,
    which closes the connection: the relay reads that as a failed step."""
    message = await receive()
    if message["type"] != "websocket.receive":
        return
    engine.start(json.loads(message["text"])["seed"])
    await send(_text({"name": engine.name, "frame_samples": engine.frame_samples}))
    while (message := await receive())["type"] == "websocket.receive":
        out = engine.step(np.frombuffer(message["bytes"], "<f4").copy())  # writable, as a frame of the relay is
        await send({"type": "websocket.send", "bytes": out.pcm.astype("<f4").tobytes()})
        text = "" if out.token is None else token_text(out.token)
        await send(_text({"token": out.token, "kind": out.kind, "text": text}))


def _text(message: dict) -> dict:
    return {"type": "websocket.send", "text": json.dumps(message)}
