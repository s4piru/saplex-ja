"""Tests of the worker: the conversation of a session beside its engine, as the gateway reaches it
(docs/spec/07-serving.md, section "Worker link").

No socket and no network: a `Peer` drives the ASGI interface of the app of the worker as a server does for one
connection of the gateway, on an event loop with the fake clock of the tests of the relay. `Link` is such a
connection with the methods of the WebSocket client of the gateway.
"""

import asyncio
import json
from collections import deque

import numpy as np
import pytest
from test_relay import (
    ACCEPT,
    CLOSE,
    FRAME,
    PACKET,
    Browser,
    Headed,
    Scripted,
    Spy,
    audio,
    fake_clock,
    kinds,
    mic,
    now,
    script,
    told,
)

from saplex.serve.admission import SESSION_S
from saplex.serve.engines.base import StepOut
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.protocol import MIC, pack_audio, pack_control
from saplex.serve.worker import BUILDING, LAST_S, WATCHDOG_S, worker_app


class Peer(Browser):
    """One connection to the app of a worker, as the gateway holds one: what the ticket grants first, then what
    the browser sends."""

    def grant(self, epoch=7, seconds=180.0):
        self.text(json.dumps({"epoch": epoch, "seconds": seconds}))

    def leave(self):
        self.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})


class Link:
    """A connection to the app of a worker with the methods of a connection of `websockets.asyncio.client`. A
    message takes `delay` seconds on its way, in either direction, and the messages of a direction stay in order."""

    def __init__(self, app, delay=0.0):
        self.delay, self.closed = delay, False
        self.stuck = False  # set to make `close` wait, as it does while the way to the worker takes no more
        self.transport = self  # `transport.abort()` cuts the connection off
        self.inbox, self.outbox = asyncio.Queue(), asyncio.Queue()
        self.on_the_way = {self.inbox: deque(), self.outbox: deque()}
        self.inbox.put_nowait({"type": "websocket.connect"})
        self.app = asyncio.ensure_future(self.serve(app))

    async def serve(self, app):
        try:
            await app({"type": "websocket", "path": "/", "headers": []}, self.inbox.get, self.answer)
        finally:  # a server closes the connection when its app returns or fails
            self.later(self.outbox, {"type": "websocket.close"})

    async def answer(self, event):
        if self.closed:
            raise OSError("the gateway has gone")
        self.later(self.outbox, event)

    def later(self, queue, event):
        on_the_way = self.on_the_way[queue]  # two timers of the same moment may fire in either order
        on_the_way.append(event)
        asyncio.get_running_loop().call_later(self.delay, lambda: queue.put_nowait(on_the_way.popleft()))

    async def send(self, data):
        if self.app.done():
            raise ConnectionError("the worker has closed the connection")
        self.later(self.inbox, {"type": "websocket.receive", "text" if isinstance(data, str) else "bytes": data})

    async def recv(self):
        while (event := await self.outbox.get())["type"] != "websocket.send":
            if event["type"] == "websocket.close":
                self.outbox.put_nowait(event)  # for every later call
                raise ConnectionError("the worker has closed the connection")
        return event["text"] if event.get("text") is not None else event["bytes"]

    async def close(self):
        if self.stuck:
            await asyncio.sleep(3600)
        self.abort()

    def abort(self):
        if not self.closed:
            self.closed = True
            self.later(self.inbox, {"type": "websocket.disconnect", "code": 1000})


class Worker:
    """The app of a worker around `engine`, and every connection that was made to it."""

    def __init__(self, engine, token_text=str):
        self.app, self.links = worker_app(engine, "r1", token_text), []

    def connect(self, delay=0.0):
        self.links.append(Link(self.app, delay))
        return self.links[-1]


class Building(Spy):
    """The spy with what it has left to build behind its start: `build` does a piece of `piece` seconds on the clock
    `clock`, `count` in all, the second of which fails if `fails`, and notes when each began and whether a
    conversation ran."""

    def __init__(self, clock, count=6, fails=False, piece=0.5):
        super().__init__()
        self.clock, self.left, self.fails, self.pieces, self.running = clock, count, fails, [], False
        self.piece = piece

    def start(self, seed):
        self.running, self.began = True, self.clock.now
        super().start(seed)

    def end(self):
        self.running, self.ended = False, self.clock.now
        return {}

    def build(self):  # in a thread, which the loop waits for (`Joined`): its clock moves on by the piece alone
        self.pieces.append((self.clock.now, self.running))
        self.clock.now += self.piece
        if self.fails and len(self.pieces) == 2:
            raise RuntimeError("out of memory")
        self.left -= 1
        return self.left > 0


class Lifespan:
    """The start and the end of the server around an app (the ASGI lifespan), as uvicorn drives them."""

    def __init__(self, app):
        self.inbox, self.said = asyncio.Queue(), []
        self.inbox.put_nowait({"type": "lifespan.startup"})
        self.task = asyncio.ensure_future(app({"type": "lifespan"}, self.inbox.get, self.send))

    async def send(self, event):
        self.said.append(event["type"])

    async def stop(self):
        self.inbox.put_nowait({"type": "lifespan.shutdown"})
        await self.task
        return self.said


async def answered(app):
    """The body of the app's answer to an HTTP request, whose status is 200."""
    events = []

    async def send(event):
        events.append(event)

    await app({"type": "http", "path": "/", "headers": []}, None, send)
    assert events[0] == {"type": "http.response.start", "status": 200, "headers": []}
    return events[1]["body"]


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


@fake_clock
async def test_the_worker_holds_the_conversation_that_the_gateway_grants():
    engine = Spy(start_seconds=0.25)
    peer = Peer(worker_app(engine, "r1", str))
    await asyncio.sleep(1)
    peer.grant(epoch=7, seconds=100.0)
    await asyncio.sleep(0.25)
    sent = mic(False, True, True, False)
    await peer.speak(sent)
    peer.text(pack_control("end"))
    events = await peer.closed()

    assert kinds(events) == "aR....Cc" and events[0] == ACCEPT and events[-1] == CLOSE
    # The seconds of the grant count from its arrival: the engine took 0.25 s of them to start.
    assert told(events) == [
        {"type": "ready", "engine": "fake", "revision": "r1", "frame_samples": FRAME, "deadline": 99.75},
        {"type": "closed", "reason": "end"},
    ]
    assert engine.seeds == [7] and engine.times == pytest.approx([1.31 + 0.08 * k for k in range(4)])
    assert np.array_equal(np.concatenate(engine.heard), sent / 32768)
    reference = FakeEngine()
    reference.start(0)
    answer = np.concatenate([reference.step(frame).pcm for frame in engine.heard])
    assert np.array_equal(np.concatenate([packet[3] for packet in audio(events)]), np.rint(answer * 32768))


@pytest.mark.parametrize(("granted", "chosen"), [({"head": True}, True), ({"head": False}, False), ({}, False)])
@fake_clock
async def test_the_head_comes_with_the_grant_and_a_grant_without_it_is_head_off(granted, chosen):
    engine = Headed()
    peer = Peer(worker_app(engine, "r1", str))
    peer.text(json.dumps({"epoch": 7, "seconds": 60.0} | granted))
    await peer.speak(mic(True))
    peer.text(pack_control("end"))
    assert told(await peer.closed())[-1] == {"type": "closed", "reason": "end"} and engine.chosen == [chosen]


@fake_clock
async def test_a_token_of_the_engine_goes_out_with_its_text():
    peer = Peer(worker_app(Talker(), "r1", "<{}>".format))
    peer.grant()
    await peer.speak(mic(True, True))
    peer.text(pack_control("end"))
    events = await peer.closed()
    assert kinds(events) == "aR..TCc"
    assert told(events)[1] == {"type": "token", "frame": 1, "id": 102, "kind": "content", "text": "<102>"}


async def stalls(peer):
    await peer.speak(mic(True)[: 2 * PACKET])
    await asyncio.sleep(1.45)  # the fourth packet of the frame would arrive at 1.51
    await peer.speak(mic(True)[2 * PACKET :])


async def stays_quiet(peer):
    await peer.speak(mic(*[False] * 260))  # 20.8 s


async def sends_a_long_packet(peer):
    peer.binary(pack_audio(MIC, 0, 0, np.zeros(PACKET + 1, np.int16)))


async def skips_a_packet(peer):
    peer.binary(pack_audio(MIC, 1, PACKET, mic(True)[:PACKET]))


@pytest.mark.parametrize(
    ("does", "reason", "closes_at"),
    [
        (stalls, "stale", 1.5),
        (stays_quiet, "silence", 20.0),
        (sends_a_long_packet, "protocol", 0.0),
        (skips_a_packet, "sequence", 0.0),
    ],
)
@fake_clock
async def test_the_limits_of_a_conversation_hold_in_the_worker(does, reason, closes_at):
    peer = Peer(worker_app(Spy(), "r1", str))
    peer.grant()
    speaking = asyncio.ensure_future(does(peer))
    events = await peer.closed()
    assert told(events)[-1] == {"type": "closed", "reason": reason} and events[-1] == CLOSE
    assert now() == pytest.approx(closes_at)
    await speaking


@pytest.mark.parametrize("start_error", [None, RuntimeError("no state")])
@fake_clock
async def test_an_engine_that_fails_closes_the_conversation_with_engine(caplog, start_error):
    engine = Scripted(script((0.0, 5, "content"), RuntimeError("out of memory")), start_error)
    peer = Peer(worker_app(engine, "r1", str))
    peer.grant()
    await peer.speak(mic(*[True] * 20, frame=PACKET))  # three frames of 3200 samples
    events = await peer.closed()
    assert kinds(events) == ("aCc" if start_error else "aR.TCc")
    assert told(events)[-1] == {"type": "closed", "reason": "engine"}
    assert ("RuntimeError: no state" if start_error else "RuntimeError: out of memory") in caplog.text


@fake_clock
async def test_the_worker_holds_one_conversation_at_a_time():
    engine = Talker()
    app = worker_app(engine, "r1", str)
    first, second = Peer(app), Peer(app)
    first.grant(1)
    second.grant(2)
    await asyncio.sleep(1)
    assert kinds(first.events) == "aR" and second.events == [ACCEPT] and engine.seeds == [1]

    first.leave()
    await first.closed()
    await asyncio.sleep(1)
    assert kinds(first.events) == "aR" and kinds(second.events) == "aR" and engine.seeds == [1, 2]
    second.leave()
    await second.closed()


@fake_clock
async def test_the_worker_ends_a_connection_that_outlives_a_session():
    engine = Spy()
    app = worker_app(engine, "r1", str)
    peer = Peer(app)
    peer.grant(seconds=3600.0)  # whatever the gateway grants and however long it lets the browser speak
    speaking = asyncio.ensure_future(peer.speak(mic(*[True] * 2500)))  # 200 s
    events = await peer.closed()
    assert now() == pytest.approx(WATCHDOG_S) and told(events)[-1] == {"type": "closed", "reason": "deadline"}
    assert SESSION_S < WATCHDOG_S <= SESSION_S + 10  # after the gateway would have ended it, and not much later
    speaking.cancel()

    silent = Peer(app)  # a connection that never says what it was granted has as long
    assert told(await silent.closed()) == [{"type": "closed", "reason": "deadline"}]
    assert now() == pytest.approx(2 * WATCHDOG_S) and engine.seeds == [7]

    after = Peer(app)  # the worker is free for the next conversation
    after.grant(8)
    await asyncio.sleep(1)
    assert kinds(after.events) == "aR" and engine.seeds == [7, 8]
    after.leave()
    await after.closed()


@fake_clock
async def test_a_gateway_that_reads_no_more_does_not_keep_the_worker_past_the_watchdog():
    engine = Spy()
    app = worker_app(engine, "r1", str)
    stuck = Peer(app)
    stuck.grant(seconds=3600.0)
    await asyncio.sleep(1)
    stuck.reads = False  # from now on a `send` of the worker waits: also the one of its `closed`
    speaking = asyncio.ensure_future(stuck.speak(mic(*[True] * 2500)))
    await stuck.closed()
    assert now() == pytest.approx(WATCHDOG_S + LAST_S) and kinds(stuck.events) == "aR"  # it was told nothing more
    speaking.cancel()

    after = Peer(app)  # the worker is free for the next conversation
    after.grant(8)
    await asyncio.sleep(1)
    assert kinds(after.events) == "aR" and engine.seeds == [7, 8]
    after.leave()
    await after.closed()


@fake_clock
async def test_a_connection_that_ends_before_it_starts_a_conversation_starts_none():
    engine = Talker()
    peer = Peer(worker_app(engine, "r1", str))
    peer.leave()
    assert await peer.closed() == [ACCEPT] and engine.seeds == []


@fake_clock
async def test_a_gateway_that_has_gone_ends_the_conversation_and_frees_the_worker():
    engine = Talker()
    app = worker_app(engine, "r1", str)
    peer = Peer(app)
    peer.grant(1)
    await peer.speak(mic(True))
    peer.gone = True  # a `send` to it fails from now on
    await peer.speak(mic(True, seed=1))
    assert kinds(await peer.closed()) == "aR."  # nobody is left to tell, and nothing is raised

    after = Peer(app)
    after.grant(2)
    after.text(pack_control("end"))
    assert told(await after.closed())[-1] == {"type": "closed", "reason": "end"} and engine.seeds == [1, 2]


@fake_clock
async def test_a_first_message_that_grants_nothing_fails_the_connection_and_frees_the_worker():
    engine = Talker()
    app = worker_app(engine, "r1", str)
    peer = Peer(app)
    peer.hello()  # what a browser says first: only the gateway talks to the worker
    with pytest.raises(KeyError):  # the server closes the connection, and the gateway reads that as `engine`
        await peer.closed()
    assert engine.seeds == []

    after = Peer(app)
    after.grant()
    await asyncio.sleep(1)
    assert kinds(after.events) == "aR"
    after.leave()
    await after.closed()


def test_the_worker_answers_an_http_request_with_200():
    events = []

    async def ask():
        async def send(event):
            events.append(event)

        await worker_app(FakeEngine(), "r1", str)({"type": "http", "path": "/", "headers": []}, None, send)

    asyncio.run(ask())
    assert events == [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b""},
    ]


@fake_clock
async def test_the_worker_builds_behind_its_start_a_piece_at_a_time_and_never_while_a_conversation_runs():
    engine = Building(asyncio.get_running_loop().clock)
    app = worker_app(engine, "r1", str, engine.build)
    assert await answered(app) == BUILDING
    life = Lifespan(app)
    await asyncio.sleep(0.7)
    assert await answered(app) == BUILDING and life.said == ["lifespan.startup.complete"]  # the server serves
    peer, asked = Peer(app), now()
    peer.grant(epoch=7, seconds=60.0)
    await peer.speak(mic(True, False, True))
    peer.text(pack_control("end"))
    assert told(await peer.closed())[-1] == {"type": "closed", "reason": "end"}
    await asyncio.sleep(5)
    assert engine.began - asked <= 0.5  # the conversation waited for the piece that ran, no more
    began = [at for at, _ in engine.pieces]
    assert len(began) == 6 and min(began) < engine.began < max(began)  # it came between two pieces
    assert not any(running for _, running in engine.pieces)  # none ran while it ran
    assert await answered(app) == b""  # built
    assert await life.stop() == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


@fake_clock
async def test_after_a_cold_start_a_visitor_who_waits_for_the_head_behind_a_first_session_has_it_within_60_s():
    """Spec 07, "While the head is built": the build moves whenever no conversation runs. A first visitor starts at
    once without the head, 2 s after the worker listens (the page asks every 2 s), and talks the 60 s; the next one
    wants the head and waits for it from the end of that session. The build's 151 pieces as measured: 32.6 s in all
    (docs/reports/M7-C7-cold-start.md)."""
    engine = Building(asyncio.get_running_loop().clock, count=151, piece=32.6 / 151)
    app = worker_app(engine, "r1", str, engine.build)
    life = Lifespan(app)
    await asyncio.sleep(2)
    first = Peer(app)
    first.grant(epoch=1, seconds=60.0)
    speaking = asyncio.ensure_future(first.speak(mic(*[True] * 800)))
    while not hasattr(engine, "began"):
        await asyncio.sleep(0.01)
    await asyncio.sleep(engine.began + 60 - now())
    first.text(pack_control("end"))  # the gateway ends the session at its 60 s
    assert told(await first.closed())[-1] == {"type": "closed", "reason": "end"}
    ended = engine.ended
    while await answered(app) == BUILDING:  # the next visitor's page asks every 2 s
        await asyncio.sleep(2)
    built = engine.pieces[-1][0] + engine.piece
    before = sum(at < engine.began for at, _ in engine.pieces)
    assert (before, not any(running for _, running in engine.pieces)) == (11, True)  # 2.4 s before the session
    assert ended - engine.began == pytest.approx(60.0, abs=0.1)
    assert built - ended == pytest.approx(32.6 - before * engine.piece, abs=0.01)  # 30.2 s: within the 60 s
    assert now() - ended <= 32.2  # and the page has seen it 2 s later at most
    speaking.cancel()
    await life.stop()


@fake_clock
async def test_a_piece_that_fails_ends_the_build_and_the_worker_serves_on_without_it(caplog):
    engine = Building(asyncio.get_running_loop().clock, fails=True)
    app = worker_app(engine, "r1", str, engine.build)
    life = Lifespan(app)
    await asyncio.sleep(5)
    # Built no further: it no longer says BUILDING, so that admission holds nobody to wait for the head.
    assert len(engine.pieces) == 2 and await answered(app) == b""
    assert [record.getMessage() for record in caplog.records] == [
        "the rest of the engine's start failed: it serves without it"
    ]
    peer = Peer(app)
    peer.grant(epoch=7, seconds=60.0)
    peer.text(pack_control("end"))
    assert told(await peer.closed())[-1] == {"type": "closed", "reason": "end"} and engine.seeds == [7]
    assert await life.stop() == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


@fake_clock
async def test_a_link_carries_a_conversation_to_the_worker_and_back_with_its_delay():
    worker = Worker(Talker())
    link = worker.connect(delay=0.15)
    await link.send(json.dumps({"epoch": 3, "seconds": 60.0}))
    assert json.loads(await link.recv())["type"] == "ready" and now() == pytest.approx(0.3)
    await link.send(pack_control("end"))
    assert json.loads(await link.recv()) == {"type": "closed", "reason": "end"} and now() == pytest.approx(0.6)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            await link.recv()
    with pytest.raises(ConnectionError):
        await link.send(pack_control("end"))
    await link.close()
