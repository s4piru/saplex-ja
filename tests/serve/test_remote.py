"""Tests of the link between the relay and the worker: `RemoteEngine` and `worker_app` (docs/spec/07-serving.md).

No socket and no network: `Wire` is a connection as the WebSocket client returns one, and behind it the app of the
worker runs through its ASGI interface, on an event loop in a thread of its own.
"""

import asyncio
import json
import queue
import threading

import numpy as np
import pytest
from test_relay import Scripted, fake_clock, mic, now

from saplex.serve.admission import SESSION_S
from saplex.serve.engines.base import StepOut
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.engines.remote import START_S, STEP_S, WATCHDOG_S, RemoteEngine, worker_app

FRAME = 1920
ACCEPT = {"type": "websocket.accept"}


class Wire:
    """One connection to the app of a worker, with the methods of a connection of `websockets.sync.client`."""

    def __init__(self, app):
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.inbox.put({"type": "websocket.connect"})
        self.timeouts = []  # of every `recv`
        self.thread = threading.Thread(target=asyncio.run, args=(self.serve(app),), daemon=True)
        self.thread.start()
        assert self.outbox.get(timeout=5) == ACCEPT

    async def serve(self, app):
        async def send(event):
            self.outbox.put(event)

        scope = {"type": "websocket", "path": "/", "headers": []}
        try:
            # 5 s at most: a read that waits for good keeps a failing test from ending
            await app(scope, lambda: asyncio.to_thread(self.inbox.get, timeout=5), send)
        except Exception as error:  # a server closes the connection when its app fails
            self.error = error
        self.outbox.put({"type": "websocket.close"})

    def send(self, data):
        key = "text" if isinstance(data, str) else "bytes"
        self.inbox.put({"type": "websocket.receive", "text": None, "bytes": None, key: data})

    def recv(self, timeout):
        self.timeouts.append(timeout)
        event = self.outbox.get(timeout=5)
        if event["type"] != "websocket.send":
            raise ConnectionError("the worker has closed the connection")
        return event["text"] if event.get("text") is not None else event["bytes"]

    def close(self):
        self.inbox.put({"type": "websocket.disconnect"})
        self.thread.join(5)
        assert not self.thread.is_alive()


class Worker:
    """The app of a worker around `engine`, and every connection that was made to it."""

    def __init__(self, engine, token_text=str):
        self.app, self.wires = worker_app(engine, token_text), []

    def connect(self):
        self.wires.append(Wire(self.app))
        return self.wires[-1]


class Talker(FakeEngine):
    """The fake engine, which also gives a token with every second step and notes the seeds of its conversations."""

    def __init__(self):
        self.seeds, self.steps = [], 0

    def start(self, seed):
        self.seeds.append(seed)
        self.steps = 0
        super().start(seed)

    def step(self, pcm):
        self.steps += 1
        out = super().step(pcm)
        return StepOut(out.pcm, 100 + self.steps, "content") if self.steps % 2 == 0 else out


def link(engine, token_text=str):
    """A worker around `engine`, and the engine of the relay that is connected to it."""
    worker = Worker(engine, token_text)
    return worker, RemoteEngine(worker.connect, engine.name, engine.frame_samples)


def test_the_remote_engine_gives_bit_for_bit_what_the_engine_of_the_worker_gives():
    worker, remote = link(Talker(), token_text=lambda token: f"<{token}>")
    reference = Talker()
    frames = (mic(False, True, True, False, True, seed=5) / 32768).astype(np.float32).reshape(5, FRAME)

    assert (remote.name, remote.frame_samples) == ("fake", FRAME)  # known before the first conversation
    remote.open()
    remote.start(7)
    reference.start(7)
    answered, tokens = [], []
    for frame in frames:
        got, expected = remote.step(frame), reference.step(frame)
        assert got.pcm.dtype == np.float32 and np.array_equal(got.pcm, expected.pcm)
        assert (got.token, got.kind) == (expected.token, expected.kind)
        answered.append(bool(got.pcm.any()))
        tokens.append(got.token and remote.token_text(got.token))
    remote.close()

    assert answered == [False, True, True, False, True]
    assert tokens == [None, "<102>", None, "<104>", None]
    assert worker.wires[0].timeouts == [START_S] + 5 * [STEP_S, STEP_S]  # no wait for the worker is without an end


def test_a_step_without_a_token_has_no_text_and_asks_nobody_for_one():
    def token_text(token):
        raise AssertionError("the fake engine gives no token")

    worker, remote = link(FakeEngine(), token_text)
    remote.start(0)
    out = remote.step(np.zeros(FRAME, np.float32))
    assert (out.token, out.kind) == (None, "none")
    remote.close()


def test_every_start_is_a_new_connection_and_a_new_conversation_and_close_ends_it():
    engine = Talker()
    worker, remote = link(engine)
    loud = np.full(FRAME, 0.5, np.float32)

    remote.start(3)
    first = [remote.step(loud).pcm for _ in range(3)]
    remote.start(4)  # without a `close` between them: the relay may have failed to say that a session ended
    assert not worker.wires[0].thread.is_alive() and worker.wires[1].thread.is_alive()
    second = [remote.step(loud).pcm for _ in range(3)]
    remote.close()
    remote.close()  # a second one does nothing

    assert engine.seeds == [3, 4] and len(worker.wires) == 2
    assert not worker.wires[1].thread.is_alive()  # the worker saw the connection end: nothing keeps it awake
    assert np.array_equal(np.concatenate(first), np.concatenate(second))  # the clock of the tone started again


@pytest.mark.parametrize(("name", "frame_samples"), [("llm-jp-moshi-v1", FRAME), ("fake", 3200)])
def test_start_fails_when_the_worker_runs_another_engine_than_the_relay_was_told(name, frame_samples):
    worker = Worker(FakeEngine())
    remote = RemoteEngine(worker.connect, name, frame_samples)
    with pytest.raises(RuntimeError, match="the worker runs"):
        remote.start(0)
    remote.close()


def test_an_engine_that_fails_in_the_worker_fails_the_step_of_the_relay():
    worker, remote = link(Scripted([StepOut(np.zeros(3200, np.float32), 5, "content"), ValueError("out of memory")]))
    remote.start(0)
    assert remote.step(np.zeros(3200, np.float32)).token == 5
    with pytest.raises(ConnectionError):
        remote.step(np.zeros(3200, np.float32))
    assert str(worker.wires[0].error) == "out of memory"
    remote.close()


def test_a_frame_of_the_wrong_size_fails_in_the_engine_of_the_worker():
    worker, remote = link(FakeEngine())
    remote.start(0)
    with pytest.raises(ConnectionError):
        remote.step(np.zeros(FRAME + 1, np.float32))
    assert "expected a frame of 1920 samples" in str(worker.wires[0].error)
    remote.close()


class Peer:
    """One connection to the app of a worker on the event loop of the test."""

    def __init__(self, app, type="websocket"):
        self.inbox, self.events = asyncio.Queue(), []
        self.inbox.put_nowait({"type": "websocket.connect"})
        self.app = asyncio.ensure_future(app({"type": type, "path": "/", "headers": []}, self.inbox.get, self.send))

    async def send(self, event):
        self.events.append(event)

    def start(self, seed=0):
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps({"seed": seed})})

    def leave(self):
        self.inbox.put_nowait({"type": "websocket.disconnect"})


@fake_clock
async def test_the_worker_holds_one_conversation_at_a_time():
    engine = Talker()
    app = worker_app(engine, str)
    first, second = Peer(app), Peer(app)
    first.start(1)
    second.start(2)
    await asyncio.sleep(1)
    began = {"type": "websocket.send", "text": json.dumps({"name": "fake", "frame_samples": FRAME})}
    assert first.events == [ACCEPT, began] and second.events == [ACCEPT] and engine.seeds == [1]

    first.leave()
    await first.app
    await asyncio.sleep(1)
    assert second.events == [ACCEPT, began] and engine.seeds == [1, 2]
    second.leave()
    await second.app


@fake_clock
async def test_the_worker_ends_a_connection_that_outlives_a_session():
    app = worker_app(FakeEngine(), str)
    peer = Peer(app)
    peer.start()
    await peer.app  # the relay never ends it
    assert now() == WATCHDOG_S and peer.events[-1] == {"type": "websocket.close", "code": 1000}
    assert SESSION_S < WATCHDOG_S <= SESSION_S + 10  # after the relay would have ended it, and not much later

    after = Peer(app)  # the worker is free for the next conversation
    after.start()
    await asyncio.sleep(1)
    assert len(after.events) == 2
    after.leave()
    await after.app


@fake_clock
async def test_a_connection_that_ends_before_it_starts_a_conversation_starts_none():
    engine = Talker()
    peer = Peer(worker_app(engine, str))
    peer.leave()
    await peer.app
    assert peer.events == [ACCEPT] and engine.seeds == []


def test_the_worker_answers_an_http_request_with_200():
    peer = None

    async def ask():
        nonlocal peer
        peer = Peer(worker_app(FakeEngine(), str), type="http")
        await peer.app

    asyncio.run(ask())
    assert peer.events == [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b""},
    ]
