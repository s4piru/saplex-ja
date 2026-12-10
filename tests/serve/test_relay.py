"""Tests of the relay with the fake engine and an in-process client (docs/spec/07-serving.md).

The client drives the ASGI interface of the relay as a server does for one browser: no socket, no network. Every
test runs on an event loop with a fake clock, which jumps to the next timer where a real loop would sleep: a session
of 20 s takes milliseconds, and the times that the tests assert are exact up to the rounding of floating point.
"""

import asyncio
import functools
import inspect
import json
import logging
import re
import selectors
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines.base import StepOut
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.protocol import AGENT, MAX_CONTROL_BYTES, MIC, VERSION, pack_audio, pack_control, unpack_audio
from saplex.serve.relay import MIC_PEAK, Grant, _turns, conversation, relay_app

SPEC_07 = Path(__file__).resolve().parents[2] / "docs" / "spec" / "07-serving.md"
ORIGIN = "https://demo.example"
PACKET = 480  # samples of a mic packet, 20 ms
FRAME = 1920  # samples of a frame of the fake engine, 80 ms
ACCEPT = {"type": "websocket.accept"}
CLOSE = {"type": "websocket.close", "code": 1000}


class Clock(selectors.DefaultSelector):
    """The selector of an event loop on a fake clock: where the loop would sleep, the clock jumps ahead."""

    now = 0.0
    turns = 0  # turns of the loop in a row that did not move the clock

    def select(self, timeout=None):
        if timeout is None:
            raise RuntimeError("no timer is set: the relay and the test wait for each other")
        self.turns = 0 if timeout else self.turns + 1
        if self.turns > 100_000:
            raise RuntimeError("the clock stands still: the relay or the test spins")
        self.now += timeout
        return super().select(0)


class Joined(ThreadPoolExecutor):
    """The threads of a loop on the fake clock: the loop waits for the work that it hands to one, so the clock
    does not move meanwhile."""

    def submit(self, *work):
        future = super().submit(*work)
        wait([future])
        return future


def fake_clock(test):
    """Run an async test on an event loop whose time is a fake clock that starts at 0."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        clock = Clock()
        loop = asyncio.SelectorEventLoop(clock)
        loop.clock = clock
        loop.time = lambda: clock.now
        loop.set_default_executor(Joined(1))
        try:
            loop.run_until_complete(test(*args, **kwargs))
        finally:
            loop.close()

    return run


def now():
    return asyncio.get_running_loop().time()


class Desk:
    """Stands in for admission and the ledger: one ticket, the epoch of the slot, and what the relay reports."""

    def __init__(self, seconds=180.0):
        self.tickets = {"ticket-1": Grant("lease-1", 7, seconds)}
        self.epoch = 7
        self.asked = []  # every ticket that the relay tried to redeem
        self.ended = []  # every (lease, reason, seconds) that the relay reported

    def redeem(self, ticket):
        self.asked.append(ticket)
        return self.tickets.pop(ticket, None)


class Spy(FakeEngine):
    """The fake engine, which also notes what the relay asks of it and when. Its start and each of its steps take
    the given seconds, and like those of a real engine they hold up the event loop for that time."""

    def __init__(self, start_seconds=0.0, step_seconds=0.0):
        self.start_seconds, self.step_seconds = start_seconds, step_seconds
        self.seeds, self.heard, self.times = [], [], []

    def start(self, seed):
        self.seeds.append(seed)
        asyncio.get_running_loop().clock.now += self.start_seconds
        super().start(seed)

    def step(self, pcm):
        self.heard.append(pcm)
        self.times.append(now())
        asyncio.get_running_loop().clock.now += self.step_seconds
        return super().step(pcm)


class Scripted:
    """An engine with frames of 3200 samples that plays a script: what each step returns or raises."""

    name = "scripted"
    frame_samples = 3200

    def __init__(self, script, start_error=None):
        self.script, self.start_error, self.heard = script, start_error, []

    def start(self, seed):
        if self.start_error:
            raise self.start_error
        self.steps = iter(self.script)

    def step(self, pcm):
        self.heard.append(pcm)
        out = next(self.steps)
        if isinstance(out, Exception):
            raise out
        return out


def relay(engine, desk, token_text=str):
    return relay_app(
        conversation(engine, "r1", token_text),
        origins={ORIGIN},
        redeem=desk.redeem,
        slot_epoch=lambda: desk.epoch,
        ended=lambda *told: desk.ended.append(told),
    )


class Browser:
    """One connection to the relay, through the ASGI interface: scope, receive and send."""

    def __init__(self, app, origin=ORIGIN):
        self.packets = 0  # mic packets sent so far
        self.gone = False  # set to make `send` fail, as a server does once the browser has gone
        self.reads = True  # clear to make `send` wait, as a server does when the browser has stopped reading
        self.inbox = asyncio.Queue()  # events for the relay
        self.events = []  # events from the relay
        self.inbox.put_nowait({"type": "websocket.connect"})
        headers = [(b"host", b"relay.example")] + ([(b"origin", origin.encode())] if origin is not None else [])
        scope = {"type": "websocket", "path": "/ws", "headers": headers}
        self.app = asyncio.ensure_future(app(scope, self.inbox.get, self.send))

    async def send(self, event):
        if self.gone:
            raise OSError("the browser has gone")
        if not self.reads:
            await asyncio.sleep(3600)
        self.events.append(event)

    def text(self, text):
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": None, "text": text})

    def binary(self, data):
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": data})

    def hello(self, ticket="ticket-1", head=False):
        self.text(pack_control("hello", v=VERSION, ticket=ticket, head=head))

    def packet(self, pcm):
        """Send the next mic packet now."""
        self.binary(pack_audio(MIC, self.packets, self.packets * PACKET, pcm))
        self.packets += 1

    async def speak(self, pcm):
        """Send the samples in real time, a packet of 20 ms every 20 ms from now on, whatever the relay is doing."""
        start = now()
        for k, chunk in enumerate(pcm.reshape(-1, PACKET), 1):
            self.packet(chunk)
            await asyncio.sleep(start + k * 0.02 - now())

    async def closed(self):
        """Wait until the relay is done with the connection, and return the events that it sent."""
        await self.app
        return self.events


def mic(*loud, frame=FRAME, seed=0):
    """Seeded noise as int16 samples, a frame per argument: loud enough to count as speech, or too quiet."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.integers(-level, level, frame, dtype=np.int16) for level in np.where(loud, 20000, 200)])


def told(events):
    """The control messages among the events of the relay."""
    return [json.loads(event["text"]) for event in events if event.get("text") is not None]


def audio(events):
    """The audio packets among the events of the relay, unpacked."""
    return [unpack_audio(event["bytes"]) for event in events if event.get("bytes") is not None]


def kinds(events):
    """The events of the relay as one string: (a)ccept, (c)lose, a dot per audio packet, and per control message the
    first letter of its type as a capital."""

    def letter(event):
        if event.get("bytes") is not None:
            return "."
        if event.get("text") is not None:
            return json.loads(event["text"])["type"][0].upper()
        return event["type"][len("websocket.")]

    return "".join(letter(event) for event in events)


def test_spec_07_shows_the_interface_of_the_relay_as_the_code_declares_it():
    section = SPEC_07.read_text(encoding="utf-8").split("## Relay interface\n")[1]
    block = section.split("```python\n")[1].split("```")[0]
    assert block.startswith("@dataclass(frozen=True)\nclass Grant:") and "def relay_app(" in block
    assert block in Path(inspect.getsourcefile(relay_app)).read_text(encoding="utf-8")


def test_spec_07_names_the_level_that_the_relay_takes_for_speech():
    # The page reads the same row (`tests/web/page.test.mjs` of pull request #37): the two judge speech alike.
    row = re.search(
        r"^\| `silence` \|.* a sample beyond ±(\d+), which is 1/128 of full scale", SPEC_07.read_text("utf-8"), re.M
    )
    assert int(row[1]) / 32768 == MIC_PEAK == 1 / 128


LOUD = (False, True, True, False, True, False, True, True)


@fake_clock
async def test_a_normal_session_carries_the_mic_to_the_engine_and_its_answer_back():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = np.concatenate([mic(*LOUD), mic(True)[:PACKET]])  # eight frames and the first packet of a ninth
    await browser.speak(sent)
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR........Cc" and events[0] == ACCEPT and events[-1] == CLOSE
    assert told(events) == [
        {"type": "ready", "engine": "fake", "revision": "r1", "frame_samples": FRAME, "deadline": 180.0},
        {"type": "closed", "reason": "end"},
    ]
    assert desk.asked == ["ticket-1"] and desk.ended == [("lease-1", "end", pytest.approx(33 * 0.02))]

    # The engine was started once, with the epoch of the lease as its seed, and heard the mic frame by frame, each
    # frame as soon as its fourth packet was there.
    assert engine.seeds == [7]
    assert engine.times == pytest.approx([0.06 + 0.08 * k for k in range(8)])
    heard = np.concatenate(engine.heard)
    assert heard.dtype == np.float32 and np.array_equal(heard, sent[: 8 * FRAME] / 32768)

    # The browser got what a fake engine answers to those frames: a tone where the frame was loud.
    reference = FakeEngine()
    reference.start(0)
    answer = np.concatenate([reference.step(frame).pcm for frame in engine.heard])
    packets = audio(events)
    assert [packet[:3] for packet in packets] == [(AGENT, k, k * FRAME) for k in range(8)]
    got = np.concatenate([packet[3] for packet in packets])
    assert np.array_equal(got, np.rint(answer * 32768))
    assert [bool(frame.any()) for frame in got.reshape(8, FRAME)] == list(LOUD)


@pytest.mark.parametrize(
    ("seq", "first_sample"),
    [
        (7, 7 * PACKET),  # a gap: packet 6 is missing
        (5, 5 * PACKET),  # a duplicate: packet 5 again
        (0, 0),  # the stream starts again
        (7, 6 * PACKET),  # a gap in seq only
        (6, 7 * PACKET),  # a gap on the sample clock only
        (6, 5 * PACKET),  # samples sent twice
        (6, 6 * PACKET + 1),
        (6, 6 * PACKET - 1),
    ],
)
@fake_clock
async def test_a_gap_or_a_duplicate_closes_the_session(seq, first_sample):
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(True, True)[: 6 * PACKET])  # packets 0 to 5
    browser.binary(pack_audio(MIC, seq, first_sample, mic(True)[:PACKET]))
    events = await browser.closed()

    assert kinds(events) == "aR.Cc" and told(events)[-1] == {"type": "closed", "reason": "sequence"}
    assert desk.ended == [("lease-1", "sequence", pytest.approx(0.12))]
    assert len(engine.heard) == 1


@pytest.mark.parametrize(
    ("seq", "first_sample"),
    [
        (1, PACKET),  # the stream starts at packet 1
        (1, 0),  # in seq only
        (0, PACKET),  # on the sample clock only
    ],
)
@fake_clock
async def test_the_first_packet_is_packet_0(seq, first_sample):
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    browser.binary(pack_audio(MIC, seq, first_sample, mic(True)[:PACKET]))
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "sequence"}
    assert desk.ended == [("lease-1", "sequence", 0.0)] and engine.heard == []


@fake_clock
async def test_input_that_arrives_300_ms_late_is_read_300_ms_late_for_the_rest_of_the_session():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(True, True, True)
    await browser.speak(sent[: 2 * PACKET])
    await asyncio.sleep(0.3)  # the network stalls
    await browser.speak(sent[2 * PACKET :])
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR...Cc" and told(events)[-1] == {"type": "closed", "reason": "end"}
    assert engine.times == pytest.approx([0.36, 0.44, 0.52])  # 0.06, 0.14 and 0.22 without the stall
    assert np.array_equal(np.concatenate(engine.heard), sent / 32768)


@fake_clock
async def test_input_that_waits_one_and_a_half_seconds_is_stale_and_closes_the_session():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(True, True, True)
    await browser.speak(sent[: 2 * PACKET])  # the first sample is due at 0
    await asyncio.sleep(1.45)  # the stall: the fourth packet of the frame would arrive at 1.51
    await browser.speak(sent[2 * PACKET :])
    events = await browser.closed()

    assert kinds(events) == "aRCc" and told(events)[-1] == {"type": "closed", "reason": "stale"}
    assert desk.ended == [("lease-1", "stale", pytest.approx(1.5))]
    assert engine.heard == []


@pytest.mark.parametrize("behind", [0.0, 0.5])
@fake_clock
async def test_an_uplink_gap_of_the_load_test_of_m6_03_is_inside_the_slack(caplog, behind):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(*[True] * 30)
    await browser.speak(sent[:PACKET])  # the earliest packet, then every one `behind` later (decision 0113)
    await asyncio.sleep(behind)
    await browser.speak(sent[PACKET : 6 * PACKET])
    await asyncio.sleep(0.93)  # the gap of a failed session, 1 s of slack would end it at 0.94 at most
    await browser.speak(sent[6 * PACKET :])
    browser.text(pack_control("end"))
    events = await browser.closed()

    # The session runs late by the gap and by `behind`, and every frame of it is read.
    assert told(events)[-1] == {"type": "closed", "reason": "end"} and len(engine.heard) == 30
    assert np.array_equal(np.concatenate(engine.heard), sent / 32768)


@fake_clock
async def test_late_input_is_never_replayed_fast():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(*[True] * 10)
    await browser.speak(sent[: 4 * PACKET])  # frame 0, in time
    await asyncio.sleep(0.28)  # the network stalls until 0.36,
    for chunk in sent[4 * PACKET : 19 * PACKET].reshape(-1, PACKET):
        browser.packet(chunk)  # then delivers at once the 15 packets that were due meanwhile
    await asyncio.sleep(0.02)
    await browser.speak(sent[19 * PACKET :])  # and the browser goes on in real time until 0.80
    browser.text(pack_control("end"))
    events = await browser.closed()

    # The frames that came in one burst are read one frame time apart, and so is every frame after them.
    assert told(events)[-1] == {"type": "closed", "reason": "end"}
    assert engine.times == pytest.approx([0.06, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76])
    assert np.array_equal(np.concatenate(engine.heard), sent[: 7 * FRAME] / 32768)


async def late(browser, sent, stall, more=()):
    """Send `sent` as a browser whose packets are held back once for `stall` seconds after the first frame, and
    for each (packets, seconds) of `more` again after that many more packets; else in real time. Then end."""
    at = 4 * PACKET
    await browser.speak(sent[:at])
    for packets, seconds in [(0, stall), *more]:
        await browser.speak(sent[at : at + packets * PACKET])
        at += packets * PACKET
        await asyncio.sleep(seconds)  # the network stalls,
        held = (round(seconds / 0.02) + 1) * PACKET
        for chunk in sent[at : at + held].reshape(-1, PACKET):
            browser.packet(chunk)  # then delivers at once the packets that were due meanwhile
        at += held
        await asyncio.sleep(0.02)
    await browser.speak(sent[at:])
    browser.text(pack_control("end"))
    return await browser.closed()


@fake_clock
async def test_late_silence_is_left_out_down_to_what_is_kept(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(True, *[False] * 19)
    events = await late(browser, sent, 0.60)  # silence that comes 600 ms late, at 0.68

    # Frame 1 follows speech and is read. Frames 2 to 5 are left out: from then on less than 380 ms wait, a
    # frame is read 200 ms after it was whole and not 600 ms, and no step waited for its input.
    assert told(events)[-1] == {"type": "closed", "reason": "end"}
    assert engine.times == pytest.approx([0.06, *(0.68 + 0.08 * k for k in range(12))])
    frames = sent.reshape(-1, FRAME) / 32768
    assert np.array_equal(np.array(engine.heard), frames[[0, 1, *range(6, 17)]])
    # The packets of the agent count its steps: its audio has no gap.
    assert [(seq, first) for _, seq, first, _ in audio(events)] == [(k, k * FRAME) for k in range(13)]
    assert "13 frames, 4 late frames of silence left out" in caplog.text


@fake_clock
async def test_the_frames_beside_speech_are_read_however_late():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(True, False, False, False, True, *[False] * 15)
    events = await late(browser, sent, 0.60)  # a pause, a word and silence come 600 ms late

    # The pause before the word, the word (frame 4) and the frame after it are read; then frames 6 to 9 are
    # left out.
    assert told(events)[-1] == {"type": "closed", "reason": "end"}
    frames = sent.reshape(-1, FRAME) / 32768
    assert np.array_equal(np.array(engine.heard), frames[[*range(6), *range(10, 17)]])
    assert engine.times == pytest.approx([0.06, *(0.68 + 0.08 * k for k in range(12))])


@fake_clock
async def test_what_is_kept_carries_the_steps_over_the_next_hiccup(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(True, *[False] * 24)
    events = await late(browser, sent, 0.28, more=[(20, 0.20)])  # 280 ms late at 0.36, a gap of 220 ms from 0.76

    # 280 ms are inside what is kept: nothing is left out, and the second gap makes no step late.
    assert told(events)[-1] == {"type": "closed", "reason": "end"} and "0 late frames of silence" in caplog.text
    assert engine.times == pytest.approx([0.06, *(0.36 + 0.08 * k for k in range(len(engine.times) - 1))])
    assert np.array_equal(np.concatenate(engine.heard), sent[: len(engine.heard) * FRAME] / 32768)


@fake_clock
async def test_silence_behind_an_engine_slower_than_real_time_is_left_out(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(step_seconds=0.09), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[False] * 300))  # 24 s
    events = await browser.closed()

    # A step of 90 ms for a frame of 80 ms: what the engine falls behind waits in the connection, each step takes
    # it from there, and the session ends for its silence, not as `stale` after 13 s.
    assert told(events)[-1] == {"type": "closed", "reason": "silence"}
    assert desk.ended == [("lease-1", "silence", pytest.approx(20.04))]
    assert "222 frames, 24 late frames of silence left out" in caplog.text


@fake_clock
async def test_the_log_tells_how_long_the_steps_of_the_engine_took(caplog):
    class Uneven(Spy):
        def step(self, pcm):
            self.step_seconds = {2: 0.2, 6: 0.1}.get(len(self.heard), 0.01)
            return super().step(pcm)

    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    browser = Browser(relay(Uneven(), Desk()))
    browser.hello()
    await browser.speak(mic(*[True] * 20))
    browser.text(pack_control("end"))
    await browser.closed()

    # `end` comes while the engine is 0.14 s behind: 18 of the 20 frames were stepped, 16 of them in 10 ms
    assert caplog.records[-3].getMessage() == (
        "steps: 18, of 10.0 ms at the median, 100.0 at p90, 200.0 at p95, 200.0 at p99; the longest 200.0 ms at"
        " frame 2; 140 ms beyond a frame time in 2 steps"
    )


@fake_clock
async def test_an_engine_that_rests_is_given_the_time_until_the_next_frame_is_due():
    class Rests(Spy):
        rested = []

        def rest(self, seconds):
            self.rested.append((now(), seconds))

    engine = Rests(step_seconds=0.05)
    browser = Browser(relay(engine, Desk()))
    browser.hello()
    await browser.speak(mic(*[True] * 5))
    browser.text(pack_control("end"))
    await browser.closed()

    # A step that begins when its frame has come takes 50 ms: 30 ms are left of the frame time, every time.
    assert engine.times == pytest.approx([0.06, 0.14, 0.22, 0.30, 0.38])
    assert engine.rested == [(pytest.approx(at + 0.05), pytest.approx(0.03)) for at in engine.times]


@fake_clock
async def test_the_time_of_a_step_longer_than_a_frame_time_is_never_made_up():
    class Hiccups(Spy):
        def step(self, pcm):
            self.step_seconds = 0.2 if len(self.heard) in (2, 6) else 0.0
            return super().step(pcm)

    engine, desk = Hiccups(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 16))  # 1.28 s in real time
    browser.text(pack_control("end"))
    events = await browser.closed()

    # The steps at 0.22 and at 0.66 take 200 ms. Each time the next frame is read when the step is over and the
    # frames after it one frame time apart: also after the second step, when a whole frame waits in the ring already.
    assert told(events)[-1] == {"type": "closed", "reason": "end"}
    assert engine.times == pytest.approx([0.06, 0.14, 0.22, 0.42, 0.50, 0.58, 0.66, 0.86, 0.94, 1.02, 1.10, 1.18, 1.26])


@fake_clock
async def test_input_faster_than_real_time_is_stale_before_the_buffer_is_full():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    for chunk in mic(*[True] * 50).reshape(-1, PACKET):
        browser.packet(chunk)  # 4 s of audio at once
    events = await browser.closed()

    assert kinds(events) == "aR.Cc" and told(events)[-1] == {"type": "closed", "reason": "stale"}
    assert desk.ended == [("lease-1", "stale", 0.0)]
    # The engine read one frame, at once. The relay closed when 1.5 s were unread: it took 80 packets of the 200
    # (81 if the rounding of the times goes the other way).
    assert len(engine.heard) == 1
    assert 200 - browser.inbox.qsize() in (80, 81)


@fake_clock
async def test_silence_faster_than_real_time_is_stale_too():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    for chunk in mic(*[False] * 100).reshape(-1, PACKET):
        browser.packet(chunk)  # 8 s of silence at once
    events = await browser.closed()

    # Input that comes before it can have been spoken is not late: after the first 1.5 s of it nothing more is
    # left out, and the next 1.5 s are stale.
    assert told(events)[-1] == {"type": "closed", "reason": "stale"} and desk.ended == [("lease-1", "stale", 0.0)]
    assert len(engine.heard) == 1 and 400 - browser.inbox.qsize() in (136, 137)


@fake_clock
async def test_the_session_ends_at_the_deadline_of_its_grant():
    engine, desk = Spy(), Desk(seconds=2.0)
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 30))  # 2.4 s
    events = await browser.closed()

    assert kinds(events) == "aR" + "." * 25 + "Cc"  # the frames read at 0.06, 0.14, ... 1.98
    assert told(events)[0]["deadline"] == 2.0 and told(events)[-1] == {"type": "closed", "reason": "deadline"}
    assert desk.ended == [("lease-1", "deadline", pytest.approx(2.0))]


@fake_clock
async def test_a_packet_that_arrives_in_the_moment_of_the_deadline_does_not_keep_the_session_open():
    # The deadline comes a picosecond after packet 100 arrives, so in the same turn of the event loop: the relay is
    # told to stop while it takes the packet.
    engine, desk = Spy(), Desk(seconds=2.0 + 1e-12)
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 30))  # 2.4 s
    events = await browser.closed()

    assert kinds(events) == "aR" + "." * 25 + "Cc" and told(events)[-1] == {"type": "closed", "reason": "deadline"}
    assert desk.ended == [("lease-1", "deadline", pytest.approx(2.0))]


@fake_clock
async def test_the_seconds_of_a_grant_count_from_the_redemption_of_its_ticket():
    engine, desk = Spy(start_seconds=0.25), Desk(seconds=2.0)
    browser = Browser(relay(engine, desk))
    await asyncio.sleep(3)  # the hello comes 3 s after the handshake
    browser.hello()
    await asyncio.sleep(0.25)  # a browser sends its first packet when it has `ready`
    await browser.speak(mic(*[True] * 30))
    events = await browser.closed()

    # The engine took 0.25 s to start: `ready` says that 1.75 s are left, and the session ends 2 s after the hello.
    assert told(events)[0]["deadline"] == 1.75 and told(events)[-1] == {"type": "closed", "reason": "deadline"}
    assert engine.times == pytest.approx([3.31 + 0.08 * k for k in range(22)])
    assert desk.ended == [("lease-1", "deadline", pytest.approx(2.0))]


@fake_clock
async def test_the_session_ends_at_the_deadline_even_if_the_browser_has_stopped_reading():
    engine, desk = Spy(), Desk(seconds=2.0)
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 6))
    browser.reads = False  # from 0.48 on, a `send` of the relay takes an hour
    await browser.speak(mic(*[True] * 24, seed=1))
    await browser.closed()

    assert len(engine.heard) == 7  # the audio of the seventh frame is the `send` that holds the relay up
    assert desk.ended == [("lease-1", "deadline", pytest.approx(2.0))]


@fake_clock
async def test_an_engine_slower_than_real_time_leaves_input_unread_until_it_is_stale():
    engine, desk = Spy(step_seconds=0.13), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 50))  # 4 s
    events = await browser.closed()

    # A step of 130 ms for a frame of 80 ms: the engine reads every frame 50 ms later than the frame before it, and
    # the first sample of the 30th frame, due at 2.32, is still unread at 3.82.
    assert told(events)[-1] == {"type": "closed", "reason": "stale"}
    assert engine.times == pytest.approx([0.06 + 0.13 * k for k in range(29)])
    assert desk.ended == [("lease-1", "stale", pytest.approx(3.83))]


@fake_clock
async def test_a_whole_frame_that_waits_in_the_buffer_is_not_read_once_it_is_stale():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(*[True] * 11)
    await browser.speak(sent[: 4 * PACKET])  # frame 0 is read at 0.06
    engine.step_seconds = 0.25  # from now on a step takes 250 ms
    for chunk in sent[4 * PACKET :].reshape(-1, PACKET):
        browser.packet(chunk)  # ten frames at once at 0.08: the first sample of frame 5 is due at -0.38
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "stale"}
    # frame 5 waits whole and is to be read at 1.14, stale since 1.12
    assert engine.times == pytest.approx([0.06, 0.14, 0.39, 0.64, 0.89])
    assert desk.ended == [("lease-1", "stale", pytest.approx(1.14))]


@pytest.mark.parametrize(
    ("peak", "closes_at"),
    [(None, 20.0), (256, 20.0), (257, 30.0), (-257, 30.0), (-32768, 30.0)],
)
@fake_clock
async def test_the_session_ends_20_s_after_the_last_packet_with_a_sample_above_one_128th_of_full_scale(peak, closes_at):
    engine, desk = Spy(start_seconds=0.25), Desk()  # the 20 s count from the ticket, not from `ready`
    browser = Browser(relay(engine, desk))
    browser.hello()
    await asyncio.sleep(10)
    if peak is not None:  # one frame, with one sample at the peak
        frame = mic(False)
        frame[1000] = peak
        for chunk in frame.reshape(-1, PACKET):
            browser.packet(chunk)
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "silence"} and events[-1] == CLOSE
    assert desk.ended == [("lease-1", "silence", pytest.approx(closes_at))]


@fake_clock
async def test_a_mic_that_stays_quiet_for_20_s_ends_the_session():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 6))  # the last packet with speech arrives at 0.46
    await browser.speak(mic(*[False] * 260))  # 20.8 s
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "silence"}
    assert desk.ended == [("lease-1", "silence", pytest.approx(20.46))]


@fake_clock
async def test_a_ticket_opens_one_session_only():
    engine, desk = Spy(), Desk()
    app = relay(engine, desk)
    first = Browser(app)
    first.hello()
    await first.speak(mic(True))
    again = Browser(app)  # the same ticket while its session runs
    again.hello()
    assert kinds(await again.closed()) == "aCc" and told(again.events) == [{"type": "closed", "reason": "ticket"}]
    await first.speak(mic(True, seed=1))
    first.text(pack_control("end"))
    assert kinds(await first.closed()) == "aR..Cc"
    after = Browser(app)  # and after it
    after.hello()
    assert kinds(await after.closed()) == "aCc" and told(after.events) == [{"type": "closed", "reason": "ticket"}]

    assert desk.asked == ["ticket-1"] * 3
    assert engine.seeds == [7] and len(engine.heard) == 2  # nothing but the one session reached the engine
    assert desk.ended == [("lease-1", "end", pytest.approx(0.16))]


@pytest.mark.parametrize(
    ("first", "reason", "asked"),
    [
        ({"text": '{"type": "hello", "v": 2, "head": false}'}, "protocol", []),
        ({"text": '{"type": "hello", "v": 2, "ticket": null, "head": false}'}, "protocol", []),
        ({"text": '{"type": "hello", "v": 1, "ticket": "ticket-1"}'}, "protocol", []),  # an old client
        ({"text": '{"type": "hello", "v": 2, "ticket": "ticket-1"}'}, "protocol", []),  # no choice of the head
        ({"text": '{"type": "end"}'}, "protocol", []),
        ({"bytes": pack_audio(MIC, 0, 0, np.zeros(PACKET, np.int16))}, "protocol", []),
        ({"text": '{"type": "hello", "v": 2, "ticket": "", "head": false}'}, "ticket", [""]),
        ({"text": '{"type": "hello", "v": 2, "ticket": "ticket-2", "head": true}'}, "ticket", ["ticket-2"]),
    ],
)
@fake_clock
async def test_a_connection_without_a_ticket_starts_nothing(first, reason, asked):
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.inbox.put_nowait({"type": "websocket.receive", **first})
    browser.hello()  # too late: the relay has closed
    events = await browser.closed()

    assert events == [ACCEPT, {"type": "websocket.send", "text": pack_control("closed", reason=reason)}, CLOSE]
    assert (desk.asked, desk.ended, engine.seeds, engine.heard) == (asked, [], [], [])
    assert now() == 0


@fake_clock
async def test_a_connection_that_does_not_say_hello_is_closed_after_10_s():
    engine, desk = Spy(), Desk()
    events = await Browser(relay(engine, desk)).closed()

    assert kinds(events) == "aCc" and told(events) == [{"type": "closed", "reason": "ticket"}]
    assert (desk.asked, desk.ended, engine.seeds) == ([], [], [])
    assert now() == 10


@fake_clock
async def test_the_ticket_of_a_lease_that_lost_the_slot_starts_nothing():
    engine, desk = Spy(), Desk()
    desk.epoch = 8  # the ledger gave the slot to a later lease
    browser = Browser(relay(engine, desk))
    browser.hello()
    events = await browser.closed()

    assert kinds(events) == "aCc" and told(events) == [{"type": "closed", "reason": "ticket"}]
    assert (desk.asked, desk.ended, engine.seeds) == (["ticket-1"], [], [])


@pytest.mark.parametrize("origin", [None, "", "https://evil.example", ORIGIN + ".evil.example", ORIGIN.upper(), "null"])
@fake_clock
async def test_a_connection_from_another_origin_is_refused_before_it_is_accepted(origin):
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk), origin)
    browser.hello()
    events = await browser.closed()

    assert events == [{"type": "websocket.close"}]
    assert (desk.asked, desk.ended, engine.seeds) == ([], [], [])


@fake_clock
async def test_a_browser_that_leaves_ends_the_session():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(True))
    browser.inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
    events = await browser.closed()

    assert kinds(events) == "aR."  # nobody is left to tell
    assert desk.ended == [("lease-1", "disconnect", pytest.approx(0.08))]


@fake_clock
async def test_a_send_that_fails_because_the_browser_has_gone_ends_the_session(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(True))
    browser.gone = True
    await browser.speak(mic(True, True, seed=1))
    events = await browser.closed()

    assert kinds(events) == "aR." and len(engine.heard) == 2
    assert desk.ended == [("lease-1", "disconnect", pytest.approx(0.14))]
    assert caplog.records[-1].getMessage().startswith("conversation: disconnect after ")  # as the ledger hears it


@fake_clock
async def test_the_line_of_a_stale_session_has_the_wait_that_ended_it(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    browser = Browser(relay(Spy(), Desk()))
    browser.hello()
    await browser.speak(mic(*[True] * 12))
    await browser.speak(mic(True)[:PACKET])  # a packet short of a frame, and then nothing more comes
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "stale"}
    assert caplog.records[-1].getMessage() == (
        "conversation: stale after 2.5 s, the head off; 49 mic packets, the largest gap 1500 ms at 2.5 s, a packet"
        " at most 1480 ms later than the earliest; 12 frames, 0 late frames of silence left out"
    )  # the packet that was due is 1480 ms late, and the 20 ms that wait for a whole frame make the 1.5 s of `stale`


@fake_clock
async def test_a_browser_that_leaves_before_hello_starts_nothing():
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})

    assert await browser.closed() == [ACCEPT]
    assert (desk.asked, desk.ended, engine.seeds) == ([], [], [])


@pytest.mark.parametrize(
    "event",
    [
        {"bytes": pack_audio(MIC, 4, 4 * PACKET, np.zeros(PACKET - 1, np.int16))},
        {"bytes": pack_audio(MIC, 4, 4 * PACKET, np.zeros(PACKET + 1, np.int16))},
        {"bytes": pack_audio(MIC, 4, 4 * PACKET, np.zeros(FRAME, np.int16))},
        {"bytes": pack_audio(AGENT, 4, 4 * PACKET, np.zeros(PACKET, np.int16))},
        {"bytes": b"\x01" + pack_audio(MIC, 4, 4 * PACKET, np.zeros(PACKET, np.int16))[1:]},  # version 1
        {"bytes": pack_audio(MIC, 4, 4 * PACKET, np.zeros(PACKET, np.int16))[:-1]},
        {"bytes": b""},
        {"text": ""},
        {"text": "end"},
        {"text": pack_control("hello", v=1, ticket="ticket-1")},
        {"text": pack_control("hello", v=VERSION, ticket="ticket-1", head=True)},  # no switch in mid-conversation
        {"text": pack_control("closed", reason="end")},
        {"text": pack_control("end") + " " * MAX_CONTROL_BYTES},
        {},
    ],
)
@fake_clock
async def test_a_message_that_is_not_a_mic_packet_of_480_samples_or_end_closes_the_session(event):
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(True))
    browser.inbox.put_nowait({"type": "websocket.receive", **event})
    events = await browser.closed()

    assert kinds(events) == "aR.Cc" and told(events)[-1] == {"type": "closed", "reason": "protocol"}
    assert desk.ended == [("lease-1", "protocol", pytest.approx(0.08))]


def script(*steps):
    """A script for the scripted engine: per step the level of its audio and its token, or the error it raises."""
    return [
        step if isinstance(step, Exception) else StepOut(np.full(3200, step[0], np.float32), *step[1:])
        for step in steps
    ]


@fake_clock
async def test_a_burst_of_990_ms_fills_the_buffer_and_is_read_whole():
    engine, desk = Scripted(script(*[(0.0, None, "none")] * 7)), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    sent = mic(*[True] * 92, frame=PACKET)
    await browser.speak(sent[: 2 * PACKET])
    await asyncio.sleep(0.95)  # the network stalls until 0.99,
    for chunk in sent[2 * PACKET : 50 * PACKET].reshape(-1, PACKET):
        browser.packet(chunk)  # then delivers at once the 48 packets that were due meanwhile
    await asyncio.sleep(0.01)
    await browser.speak(sent[50 * PACKET :])  # and the browser goes on in real time until 1.84
    browser.text(pack_control("end"))
    events = await browser.closed()

    # The engine reads every frame 990 ms after it was due. When it reads the second one, 24160 samples wait in the
    # ring: more than 1 s, less than 1 s and a packet.
    assert kinds(events) == "aR.......Cc" and told(events)[-1] == {"type": "closed", "reason": "end"}
    assert np.array_equal(np.concatenate(engine.heard), sent[: 7 * 3200] / 32768)


@fake_clock
async def test_frames_of_3200_samples_and_tokens():
    steps = script(
        (0.0, None, "none"),
        (0.25, 42, "content"),
        (-0.25, 7, "pause"),
        (0.5, 0, "ss"),
        (0.0, None, "pause"),
        (1 / 3, None, "none"),
        (0.125, 9, "se"),
    )
    engine, desk = Scripted(steps), Desk()
    browser = Browser(relay(engine, desk, token_text="<{}>".format))
    browser.hello()
    sent = mic(*[True] * 47, frame=PACKET)  # 47 packets: 7 frames and 160 samples
    await browser.speak(sent)
    browser.text(pack_control("end"))
    events = await browser.closed()

    # A token follows the audio of its frame; a step without a token sends none.
    assert kinds(events) == "aR..T.T.T...TCc"
    assert told(events) == [
        {"type": "ready", "engine": "scripted", "revision": "r1", "frame_samples": 3200, "deadline": 180.0},
        {"type": "token", "frame": 1, "id": 42, "kind": "content", "text": "<42>"},
        {"type": "token", "frame": 2, "id": 7, "kind": "pause", "text": "<7>"},
        {"type": "token", "frame": 3, "id": 0, "kind": "ss", "text": "<0>"},
        {"type": "token", "frame": 6, "id": 9, "kind": "se", "text": "<9>"},
        {"type": "closed", "reason": "end"},
    ]
    # A frame of 3200 samples is six packets and two thirds: the ring cuts the frames across the packets.
    assert np.array_equal(np.concatenate(engine.heard), sent[: 7 * 3200] / 32768)
    packets = audio(events)
    assert [packet[:3] for packet in packets] == [(AGENT, k, k * 3200) for k in range(7)]
    levels = (0, 8192, -8192, 16384, 0, 10923, 4096)
    assert [packet[3].tolist() for packet in packets] == [[level] * 3200 for level in levels]


@fake_clock
async def test_agent_audio_is_rounded_to_int16_and_clipped():
    levels = (1.0, -1.0, 2.0, -2.0, 32766.6 / 32768, 0.4 / 32768, 0.6 / 32768, -0.6 / 32768, -32767.6 / 32768)
    engine, desk = Scripted(script(*[(level, None, "none") for level in levels])), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 60, frame=PACKET))  # 9 frames
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert [packet[3][0] for packet in audio(events)] == [32767, -32768, 32767, -32768, 32767, 0, 1, -1, -32768]


@fake_clock
async def test_an_engine_error_closes_the_session(caplog):
    engine, desk = Scripted(script((0.0, None, "none"), RuntimeError("out of memory"))), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    await browser.speak(mic(*[True] * 20, frame=PACKET))  # three frames
    events = await browser.closed()

    assert kinds(events) == "aR.Cc" and told(events)[-1] == {"type": "closed", "reason": "engine"}
    assert desk.ended == [("lease-1", "engine", pytest.approx(0.26))] and len(engine.heard) == 2
    assert "the engine failed" in caplog.text and "RuntimeError: out of memory" in caplog.text


@fake_clock
async def test_an_engine_that_does_not_start_closes_the_session(caplog):
    engine, desk = Scripted([], start_error=RuntimeError("no state")), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello()
    events = await browser.closed()

    assert kinds(events) == "aCc" and told(events) == [{"type": "closed", "reason": "engine"}]
    assert desk.ended == [("lease-1", "engine", 0.0)]
    assert "the engine did not start" in caplog.text and "RuntimeError: no state" in caplog.text


@fake_clock
async def test_the_ledger_hears_of_a_session_that_the_relay_itself_fails():
    def token_text(token):
        raise KeyError(token)

    engine, desk = Scripted(script((0.0, 42, "content"))), Desk()
    browser = Browser(relay(engine, desk, token_text))
    browser.hello()
    await browser.speak(mic(*[True] * 7, frame=PACKET))
    with pytest.raises(KeyError):
        await browser.closed()

    assert desk.ended == [("lease-1", "error", pytest.approx(0.12))]


def front(converse, desk):
    """The relay around a conversation of the test."""
    return relay_app(
        converse,
        origins={ORIGIN},
        redeem=desk.redeem,
        slot_epoch=lambda: desk.epoch,
        ended=lambda *told: desk.ended.append(told),
    )


@pytest.mark.parametrize(
    ("ends", "reason", "seen"),
    [
        ("silence", "silence", "aTCc"),  # whatever the conversation returns is the reason
        ("disconnect", "disconnect", "aT"),  # the browser has left: nobody is left to tell
        (OSError("the browser has gone"), "disconnect", "aT"),
        (KeyError("a bug"), "error", "aT"),
    ],
)
@fake_clock
async def test_the_front_hands_a_session_to_its_conversation_and_reports_how_it_ended(ends, reason, seen):
    desk, held = Desk(seconds=5.0), []

    async def converse(grant, began, receive, send):
        held.append((grant, began))
        await send({"type": "websocket.send", "text": pack_control("token", frame=0, id=1, kind="content", text="a")})
        assert await receive() == {"type": "websocket.receive", "bytes": None, "text": "the next message"}
        await asyncio.sleep(1.5)
        if isinstance(ends, Exception):
            raise ends
        return ends

    browser = Browser(front(converse, desk))
    await asyncio.sleep(2)
    browser.hello()
    browser.text("the next message")  # the front reads `hello` and nothing after it
    if reason == "error":
        with pytest.raises(KeyError):
            await browser.closed()
    else:
        await browser.closed()

    assert held == [(Grant("lease-1", 7, 5.0), 2.0)]  # the session began when the ticket was redeemed
    assert kinds(browser.events) == seen
    assert told(browser.events)[1:] == ([{"type": "closed", "reason": reason}] if seen.endswith("Cc") else [])
    assert desk.ended == [("lease-1", reason, 1.5)]


@fake_clock
async def test_the_front_ends_a_conversation_that_outlasts_the_seconds_of_its_grant():
    desk, ended_at = Desk(seconds=5.0), []

    async def converse(grant, began, receive, send):
        try:
            await asyncio.sleep(3600)
        finally:
            ended_at.append(now())

    browser = Browser(front(converse, desk))
    browser.hello()
    events = await browser.closed()

    assert ended_at == [5.0] and kinds(events) == "aCc" and told(events) == [{"type": "closed", "reason": "deadline"}]
    assert desk.ended == [("lease-1", "deadline", 5.0)]


@fake_clock
async def test_the_calls_of_the_ledger_run_in_a_thread_each_and_not_on_the_event_loop():
    desk, threads = Desk(), []

    def off_the_loop(call):
        def run(*args):
            threads.append(threading.get_ident())
            return call(*args)

        return run

    app = relay_app(
        conversation(Spy(), "r1", str),
        origins={ORIGIN},
        redeem=off_the_loop(desk.redeem),
        slot_epoch=off_the_loop(lambda: desk.epoch),
        ended=off_the_loop(lambda *told: desk.ended.append(told)),
    )
    browser = Browser(app)
    browser.hello()
    browser.text(pack_control("end"))
    assert told(await browser.closed())[-1] == {"type": "closed", "reason": "end"}
    assert len(threads) == 3 and threading.get_ident() not in threads and desk.ended == [("lease-1", "end", 0.0)]


@fake_clock
async def test_a_ledger_that_waits_for_its_store_does_not_hold_up_the_event_loop():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))  # the loop goes on while a thread works
    desk, answered = Desk(), threading.Event()

    def redeem(ticket):
        assert answered.wait(5)
        return desk.redeem(ticket)

    app = relay_app(
        conversation(Spy(), "r1", str),
        origins={ORIGIN},
        redeem=redeem,
        slot_epoch=lambda: desk.epoch,
        ended=lambda *told: desk.ended.append(told),
    )
    waiting = Browser(app)
    waiting.hello()
    other = Browser(app)  # another connection is served meanwhile: its first message is not `hello`
    other.text(pack_control("end"))
    while not other.app.done():
        await asyncio.sleep(0.001)
    assert told(other.events) == [{"type": "closed", "reason": "protocol"}] and waiting.events == [ACCEPT]

    answered.set()
    waiting.text(pack_control("end"))
    while not waiting.app.done():
        await asyncio.sleep(0.001)
    assert told(waiting.events)[-1] == {"type": "closed", "reason": "end"}


@fake_clock
async def test_the_end_of_a_conversation_is_three_lines_of_numbers_about_its_steps_its_turns_and_its_input(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    desk = Desk()
    browser = Browser(relay(Spy(), desk))
    browser.hello()
    await browser.speak(mic(*[True] * 12))
    await asyncio.sleep(0.25)  # the microphone holds its packets back for a moment: all later ones are that late
    await browser.speak(mic(*[True] * 13, seed=1))
    browser.text(pack_control("end"))
    await browser.closed()

    assert [record.getMessage() for record in caplog.records] == [
        "steps: 25, of 0.0 ms at the median, 0.0 at p90, 0.0 at p95, 0.0 at p99; the longest 0.0 ms at frame 0;"
        " 0 ms beyond a frame time in 0 steps",
        # The fake engine speaks while the user does: it takes no turn behind the one of the user.
        "turns: 1 of the user, answered 0; 0 SS, 0 SE; room tone None dBFS",
        "conversation: end after 2.2 s, the head off; 100 mic packets, the largest gap 270 ms at 1.2 s, a packet"
        " at most 250 ms later than the earliest; 25 frames, 0 late frames of silence left out",
    ]
    assert caplog.records[0].levelno == logging.INFO and "lease" not in caplog.text and "ticket" not in caplog.text


class Headed(Spy):
    """The spy with a head pack: it offers the visitor its head, and notes the choice of every start."""

    head_pack = "head.pt"

    def __init__(self):
        super().__init__()
        self.chosen = []

    def start(self, seed, head):
        self.chosen.append(head)
        super().start(seed)


class Building(Headed):
    """The spy with a head pack, while it builds its head behind its start, as the paper engine does (`beside`)."""

    beside = None


@pytest.mark.parametrize(
    ("engine", "head", "chosen", "ran"),
    [
        (Headed, True, [True], "on"),
        (Headed, False, [False], "off"),
        (Spy, False, [], "off"),  # an engine without a head pack offers no choice: it starts as ever, without one
        (Building, True, [False], "off, not built yet"),  # chosen before it is built: it runs with the head off
        (Building, False, [False], "off"),
    ],
)
@fake_clock
async def test_the_head_is_chosen_in_hello_and_the_line_of_the_conversation_says_whether_it_ran(
    caplog, engine, head, chosen, ran
):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = engine(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello(head=head)
    await browser.speak(mic(True))
    browser.text(pack_control("hello", v=VERSION, ticket="ticket-1", head=not head))  # a switch: refused
    events = await browser.closed()

    assert told(events)[-1] == {"type": "closed", "reason": "protocol"} and engine.seeds == [7]
    assert getattr(engine, "chosen", []) == chosen
    assert caplog.records[-1].getMessage().startswith(f"conversation: protocol after 0.1 s, the head {ran}; ")


@pytest.mark.parametrize("head", [True, False])
@fake_clock
async def test_a_conversation_that_begins_while_the_head_is_built_runs_with_the_head_off_and_ready_says_so(head):
    engine = Building()
    for built in (False, True):
        desk = Desk()
        browser = Browser(relay(engine, desk))
        browser.hello(head=head)  # the head chosen while the engine builds it: never refused, run with the head off
        await browser.speak(mic(True))
        browser.text(pack_control("end"))
        ready, closed = told(await browser.closed())
        assert closed == {"type": "closed", "reason": "end"} and engine.chosen[-1] == (head and built)
        assert ready == {"type": "ready", "engine": "fake", "revision": "r1", "frame_samples": FRAME} | {
            "deadline": ready["deadline"]
        } | ({} if built else {"building": True})
        engine.beside = "the head"  # built: the next conversation has the head if it is chosen, and `ready` is as ever


@fake_clock
async def test_the_head_chosen_of_an_engine_without_a_head_pack_starts_nothing_and_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine, desk = Spy(), Desk()
    browser = Browser(relay(engine, desk))
    browser.hello(head=True)  # the page offers the head and the worker has no head pack
    events = await browser.closed()

    assert told(events) == [{"type": "closed", "reason": "protocol"}] and engine.seeds == []  # no `ready`
    assert desk.ended == [("lease-1", "protocol", 0.0)]
    said = [record.getMessage() for record in caplog.records]
    assert said[0].startswith("the head is chosen and the engine has no head pack")
    assert caplog.records[0].levelno == logging.ERROR and said[-1].startswith("conversation: protocol after 0.0 s")


@fake_clock
async def test_the_log_tells_which_turns_of_the_user_were_answered_and_the_engine_hears_of_the_end(caplog):
    class Answers:
        """Answers the first turn of the user after 3 quiet frames with 15 frames of speech, and no other."""

        name, frame_samples = "answers", FRAME

        def __init__(self):
            self.ended = 0

        def start(self, seed):
            self.frame, self.quiet, self.left = 0, 0, None

        def step(self, pcm):
            loud = np.abs(pcm).max() > 1 / 32
            self.quiet = 0 if loud else self.quiet + 1
            took = self.left is None and self.frame > 3 and self.quiet == 3
            self.left = 15 if took else self.left and self.left - 1
            self.frame += 1
            kind = "se" if took else "ss" if self.left == 0 and self.quiet > 3 else "none"
            if kind == "ss":
                self.left = -1
            return StepOut(np.full(FRAME, 0.25 if self.left and self.left > 0 else 0.0, np.float32), None, kind)

        def end(self):
            self.ended += 1
            return {"floor": -70.5}

    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine = Answers()
    browser = Browser(relay(engine, Desk()))
    browser.hello()
    # Two turns of 10 frames, 25 quiet frames behind each; a cough of 3 frames is no turn.
    await browser.speak(mic(*[True] * 10, *[False] * 25, *[True] * 3, *[False] * 10, *[True] * 10, *[False] * 25))
    browser.text(pack_control("end"))
    await browser.closed()
    assert caplog.records[-2].getMessage() == (
        "turns: 2 of the user, answered 10, after 0.16 s at the median, 0.16 at p90; 1 SS, 1 SE; room tone -70.5 dBFS"
    )
    assert engine.ended == 1


def test_the_line_of_the_turns_says_what_the_head_did_in_a_conversation_with_it():
    seen = {"user": [False] * 4, "agent": [False] * 4, "ss": 0, "se": 0}
    line = "turns: 0 of the user, answered -; 0 SS, 0 SE; room tone None dBFS"
    assert _turns(seen, 0.08, {"floor": None}) == line
    head = {"delegated": 3, "scripts": 2, "confirmed": 1}
    assert _turns(seen, 0.08, {"floor": None} | head) == line + "; the head: 3 delegated, 2 scripts, 1 confirmed"


@pytest.mark.parametrize(("burst", "reason", "frames", "late"), [(25, "end", 68, 480), (75, "stale", 18, 1480)])
@fake_clock
async def test_a_microphone_that_sends_in_bursts_is_inside_the_slack_or_stale(caplog, burst, reason, frames, late):
    caplog.set_level(logging.INFO, logger="saplex.serve.relay")
    engine = Spy()
    browser = Browser(relay(engine, Desk()))
    browser.hello()
    for held in mic(*[True] * 75).reshape(-1, burst, PACKET):  # 6 s, in bursts of 0.5 s or of 1.5 s
        await asyncio.sleep(0.02 * burst)
        for chunk in held:
            browser.packet(chunk)
    browser.text(pack_control("end"))
    events = await browser.closed()

    # Held for 0.5 s, the oldest unread input is at most 0.56 s old: the burst and three packets short of a frame.
    assert told(events)[-1] == {"type": "closed", "reason": reason} and len(engine.times) == frames
    # The log says how late: the first packet of a burst against its last, also when the first burst is the end.
    assert f"a packet at most {late} ms later than the earliest; {frames} frames," in caplog.text
