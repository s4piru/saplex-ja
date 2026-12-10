"""The relay: an ASGI WebSocket app that carries audio between one browser and the engine (docs/spec/07-serving.md).

`relay_app` is the front of a session: the ticket, the lease and the cap. `conversation` is the session itself, paced
beside the engine. A deployment runs the first in the gateway and the second in the worker
(`saplex.serve.gateway.forward`, `saplex.serve.worker`).

A comment that begins with "Limit:" marks the place where a limit of spec 07 is enforced. Every time is in seconds
on the clock of the running event loop, so a test runs a whole session on a loop with a fake clock.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import math
import os
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass

import numpy as np

from saplex.eval import scoring
from saplex.serve.engines.base import Engine
from saplex.serve.protocol import (
    AGENT,
    MIC,
    MIC_SAMPLES,
    SAMPLE_RATE,
    pack_audio,
    pack_control,
    unpack_audio,
    unpack_control,
)

HELLO_S = 10.0  # a connection has this long to say `hello`
STALE_S = 1.5  # input is read within this time of the moment it was due (decision 0113)
KEEP_S = 0.3  # late silence is left out only beyond this much unread input and a frame: a hiccup of the way here
# A session ends after this long without user speech: 20 s unless the deployment names another.
SILENCE_S = float(os.environ.get("SAPLEX_SILENCE_S") or 20)
MIC_PEAK = 1 / 128  # a mic packet with a sample above this level (about -42 dBFS) is user speech
SPEECH_PEAK = 1 / 32  # audio of the agent with a sample above this level (about -30 dBFS) is speech (spec 06)
TURN = 6  # frames: a stretch of user speech that is shorter, about 0.5 s, is no turn in the numbers of the log

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Grant:
    """What a redeemed ticket grants: one session on a lease of the ledger."""

    lease: str  # id of the lease, handed back to `ended`
    epoch: int  # epoch of the slot when the lease claimed it
    seconds: float  # the session ends this long after the ticket was redeemed
    head: bool = False  # the visitor chose the head in `hello`, for the whole conversation


def relay_app(
    converse: Callable[[Grant, float, Callable, Callable], Awaitable[str]],
    *,
    origins: Collection[str],
    redeem: Callable[[str], Grant | None],
    slot_epoch: Callable[[], int],
    ended: Callable[[str, str, float], None],
):
    """Return the ASGI WebSocket app of the relay: the front of every session, around its conversation.

    converse    holds the conversation of a grant: `await converse(grant, began, receive, send)` talks to the
                browser through the ASGI callables of its connection from `ready` on, and returns why it ended
                (a reason of `closed`, or `disconnect`). `began` is when the ticket was redeemed
    origins     the values of the Origin header that may connect
    redeem      takes a ticket out of use and returns its grant, or None if the ticket is unknown, expired or used
    slot_epoch  returns the epoch that the slot of the ledger has now
    ended       is told once after every session: the lease, why the session ended and how many seconds it lasted
    """

    async def app(scope, receive, send) -> None:
        loop = asyncio.get_running_loop()
        await receive()  # websocket.connect
        # Limit: Origin check. A close in place of the accept makes the server answer the handshake with 403.
        if dict(scope["headers"]).get(b"origin", b"").decode("latin-1") not in origins:
            await send({"type": "websocket.close"})
            return
        await send({"type": "websocket.accept"})
        # Limit: no connection stays open without a ticket.
        message = await _next(receive, HELLO_S)
        if message is None:
            return await closed(send, "ticket")
        if message["type"] == "websocket.disconnect":
            return
        hello = _control(message)
        if hello is None or hello["type"] != "hello":
            return await closed(send, "protocol")
        # Limit: single-use ticket, and lease epoch: a lease that lost the slot to a later one starts nothing.
        # The three calls of the ledger wait for its store in a thread, not on the loop.
        grant = await asyncio.to_thread(redeem, hello["ticket"])
        if grant is None or grant.epoch != await asyncio.to_thread(slot_epoch):
            return await closed(send, "ticket")
        grant = dataclasses.replace(grant, head=hello["head"])
        began = loop.time()
        reason = "error"  # what `ended` hears if the relay itself fails
        try:
            # Limit: the cap of the session. The wait ends at the deadline whatever the conversation is doing then,
            # even if it is held up in a `send` to a browser that has stopped reading.
            reason = await asyncio.wait_for(converse(grant, began, receive, send), grant.seconds)
        except asyncio.TimeoutError:
            reason = "deadline"
        except OSError:  # raised by `send` when the browser is gone
            reason = "disconnect"
        finally:
            await asyncio.to_thread(ended, grant.lease, reason, loop.time() - began)
        if reason != "disconnect":
            await closed(send, reason)

    return app


def conversation(engine: Engine, revision: str, token_text: Callable[[int], str]):
    """Return `converse` of `relay_app` for `engine`, which the caller opens and closes and which runs in this
    process: its `start` and its steps run on the event loop.

    revision    revision of the weights of the engine, shown on the page next to `engine.name`
    token_text  the text of a token of the engine, for display
    """

    return functools.partial(_converse, engine, revision, token_text)


async def _converse(engine, revision, token_text, grant, began, receive, send) -> str:
    """Run the conversation of one grant and return why it ended. Its end is three lines of the log, of numbers
    only: how long the engine took for a step, which turns of the user the agent answered (`_turns`), and how the
    mic packets came, which is what `stale` judges, with whether the head ran: on, off, or off but chosen while the
    paper engine was still building it. An engine with `end` is told there that the conversation is over; what it
    returns is of the second line."""
    loop = asyncio.get_running_loop()
    seen = {"packets": 0, "gap": 0.0, "gap_at": 0.0, "earliest": 0.0, "latest": 0.0, "frames": 0, "left out": 0}
    seen |= {"user": [], "agent": [], "ss": 0, "se": 0}  # by step: whether each side spoke; the turn tokens
    seen["head"] = "off"  # whether the conversation runs with the head, in words
    steps = seen["steps"] = []  # the seconds that the engine took for each step
    reason = "cut off"  # from outside: the cap of the session, or the watchdog of the worker
    try:
        reason = await _paced(engine, revision, token_text, grant, began, receive, send, seen)
        return reason
    except OSError:  # of a `send`: the peer has gone
        reason = "disconnect"
        raise
    finally:
        if steps:
            ordered, frame_s = sorted(steps), engine.frame_samples / SAMPLE_RATE
            over = [taken - frame_s for taken in steps if taken > frame_s]
            log.info(
                "steps: %d, of %.1f ms at the median, %.1f at p90, %.1f at p95, %.1f at p99; the longest %.1f ms at"
                " frame %d; %.0f ms beyond a frame time in %d steps",
                len(steps),
                *(1000 * ordered[math.ceil(share * len(steps)) - 1] for share in (0.5, 0.9, 0.95, 0.99)),
                1000 * ordered[-1],
                steps.index(ordered[-1]),
                1000 * sum(over),
                len(over),
            )
            log.info(_turns(seen, frame_s, getattr(engine, "end", dict)()))
        # Packets times 20 ms against the seconds says whether the microphone kept up with the clock; the largest
        # gap and the lateness say whether its packets came in bursts.
        log.info(
            "conversation: %s after %.1f s, the head %s; %d mic packets, the largest gap %.0f ms at %.1f s, a packet"
            " at most %.0f ms later than the earliest; %d frames, %d late frames of silence left out",
            reason,
            loop.time() - began,
            seen["head"],
            seen["packets"],
            1000 * seen["gap"],
            seen["gap_at"],
            1000 * (seen["latest"] - seen["earliest"]),
            seen["frames"],
            seen["left out"],
        )


def _turns(seen, frame_s, noted) -> str:
    """The line of the log about the turns of a conversation, numbers only: the turns of the user (stretches of
    speech of TURN frames or more), which of them the agent answered before the next one, in their order (1 or 0),
    the audible delay of the answers, how many SS and SE the engine emitted, and the level of the room tone that
    the engine `noted` (`floor`, in dBFS; None: it lays none); with the head, how often the mouth delegated and
    how many scripts it was fed and confirmed."""
    turns = [(first, last - 1) for first, last in scoring.stretches(seen["user"]) if last - first >= TURN]
    found = scoring.answers(turns, seen["agent"])
    delays = [frame_s * (at - end - 1) for end, at, _ in found if at is not None]
    marks = "".join("01"[at is not None] for _, at, _ in found) or "-"
    if delays:
        middle, late = (scoring.quantile(delays, q) for q in (0.5, 0.9))
        marks += f", after {middle:.2f} s at the median, {late:.2f} at p90"
    turn_tokens = f"{seen['ss']} SS, {seen['se']} SE"
    line = f"turns: {len(turns)} of the user, answered {marks}; {turn_tokens}; room tone {noted.get('floor')} dBFS"
    if "scripts" in noted:
        line += "; the head: {delegated} delegated, {scripts} scripts, {confirmed} confirmed".format(**noted)
    return line


async def _paced(engine, revision, token_text, grant, began, receive, send, seen) -> str:
    """Hold the conversation of `_converse`, and note in `seen` how its input came."""
    loop = asyncio.get_running_loop()
    frame = engine.frame_samples
    # Limit: the input buffer is a ring of fixed size, 1.5 s and one packet. A packet finds no room only
    # when more than 1.5 s are unread, and then the oldest of it is stale: the session closes before the engine reads
    # what the packet has overwritten.
    ring = np.zeros(int(STALE_S * SAMPLE_RATE) + MIC_SAMPLES, np.float32)
    received = read = 0  # samples that the browser has sent, samples that the engine has read or that were left out
    voiced = 0  # where the last mic packet with speech ends, on the sample clock
    keep = frame + int(KEEP_S * SAMPLE_RATE)  # unread samples from which late silence is left out
    origin = math.inf  # when sample 0 was due: the earliest arrival of a packet minus its place on the sample clock
    spoke = began  # when the user last spoke
    last = None  # when the last mic packet came
    due = began  # the engine reads its next frame no earlier
    woke = began  # the time that the last wait which ran out was to end at
    rest = getattr(engine, "rest", None)
    # Limit: no switch in mid-conversation. The head is chosen once, in `hello`; an engine without a head pack
    # offers no choice, and a visitor who chose the head is not given a conversation without it, but one that
    # begins while the paper engine builds its head behind its start: that one runs with the head off, and `ready`
    # says so (`building`), never refused.
    offered = getattr(engine, "head_pack", None) is not None
    if grant.head and not offered:
        log.error("the head is chosen and the engine has no head pack: the page offers what the worker lacks")
        return "protocol"
    building = offered and getattr(engine, "beside", True) is None
    head = grant.head and not building
    seen["head"] = "on" if head else "off, not built yet" if grant.head else "off"
    try:
        engine.start(grant.epoch, head=head) if offered else engine.start(grant.epoch)
    except Exception:
        log.exception("the engine did not start")
        return "engine"
    left = began + grant.seconds - loop.time()
    told = {"building": True} if building else {}
    await _say(send, "ready", engine=engine.name, revision=revision, frame_samples=frame, deadline=left, **told)
    while True:
        now = max(loop.time(), woke)  # a timer may run out a tick of the clock early: its time has come all the same
        # Limits: SILENCE_S without user speech, and input that has waited 1.5 s to be read.
        stale = origin + read / SAMPLE_RATE + STALE_S if received > read else math.inf
        limit, reason = min((spoke + SILENCE_S, "silence"), (stale, "stale"))
        if now >= limit:
            if last is not None:  # the wait that ends the session is its last gap, and the packet due is as late
                if now - last > seen["gap"]:
                    seen["gap"], seen["gap_at"] = now - last, now - began
                seen["latest"] = max(seen["latest"], now - received / SAMPLE_RATE)
            return reason
        # Limit: late input is never replayed fast. Late silence is left out instead: while a frame and KEEP_S wait
        # and neither they nor the frame before them hold speech, the oldest frame is not read. What is kept
        # carries the steps over the next hiccup, and the user's pause is that much shorter for the engine. Input
        # faster than real time is not late (it moves `origin` before the session): it waits until it is stale.
        if received - read >= keep and voiced <= read - frame and origin >= began - STALE_S:
            read += frame
            seen["left out"] += 1
            continue
        # A step that is due first takes what has come already, up to `keep`: behind steps of a frame time or more
        # the late input waits in the connection, and only in the ring does the rule above see it.
        step = received - read >= frame and now >= due
        wake = now if step else min(limit, due) if received - read >= frame else limit
        message = None if step and received - read >= keep else await _next(receive, wake - now)
        if message is None and step:
            stepped = seen["frames"]  # the packets of the agent count the steps: nothing of its audio is left out
            at = loop.time()
            heard = ring[np.arange(read, read + frame) % ring.size]
            try:
                out = engine.step(heard)
            except Exception:
                log.exception("the engine failed")
                return "engine"
            seen["steps"].append(loop.time() - at)
            seen["user"].append(bool(np.abs(heard).max() > MIC_PEAK))
            seen["agent"].append(bool(np.abs(out.pcm).max() > SPEECH_PEAK))
            if out.kind in ("ss", "se"):
                seen[out.kind] += 1
            await send(
                {
                    "type": "websocket.send",
                    "bytes": pack_audio(
                        AGENT, stepped, stepped * frame, np.clip(np.rint(out.pcm * 32768), -32768, 32767)
                    ),
                }
            )
            if out.token is not None:
                await _say(send, "token", frame=stepped, id=out.token, kind=out.kind, text=token_text(out.token))
            read += frame
            seen["frames"] += 1
            due += max(frame / SAMPLE_RATE, loop.time() - now)  # a slow step or send moves the frame times too
            if rest is not None:  # the time until then is the engine's: the head of the paper engine works in it
                rest(due - loop.time())
            continue
        if message is None:
            woke = wake
            continue
        if message["type"] == "websocket.disconnect":
            return "disconnect"
        if message.get("bytes") is None:
            return "end" if _control(message) == {"type": "end"} else "protocol"
        try:
            kind, seq, first_sample, pcm = unpack_audio(message["bytes"])
        except ValueError:
            return "protocol"
        # Limit: the size of a message. A mic packet has exactly 480 samples.
        if kind != MIC or pcm.size != MIC_SAMPLES:
            return "protocol"
        # Limit: no gap and no duplicate, in `seq` or on the sample clock.
        if (seq, first_sample) != (received // MIC_SAMPLES, received):
            return "sequence"
        now = loop.time()
        origin = min(origin, now - received / SAMPLE_RATE)
        if last is not None and now - last > seen["gap"]:
            seen["gap"], seen["gap_at"] = now - last, now - began
        last = now
        seen["packets"] += 1
        # When each packet came against its place on the sample clock: the earliest is the origin, and the latest
        # is compared with it at the end, since a later packet may still become the earliest.
        came = now - received / SAMPLE_RATE
        seen["earliest"] = origin
        seen["latest"] = came if seen["packets"] == 1 else max(seen["latest"], came)
        samples = pcm.astype(np.float32) / 32768
        if np.abs(samples).max() > MIC_PEAK:
            spoke, voiced = now, received + MIC_SAMPLES
        # The engine reads one frame per frame time; when it has to wait
        # for input, the frame times count from the arrival of that input, and when a step and its sends took longer
        # than a frame time, from their end (`due` above), so lost time is never made up by reading faster.
        if received - read < frame:
            due = max(due, now)
        ring[np.arange(received, received + MIC_SAMPLES) % ring.size] = samples
        received += MIC_SAMPLES


async def _next(receive, timeout: float) -> dict | None:
    """Return the next event of the connection, or None if `timeout` seconds pass without one.

    Not `asyncio.wait_for`: before Python 3.12 it loses a cancellation that comes in the moment an event arrives,
    and the cancellation is how the deadline ends a session.
    """
    event = asyncio.ensure_future(receive())
    try:
        await asyncio.wait({event}, timeout=timeout)
        return event.result() if event.done() else None
    finally:
        event.cancel()


def _control(message: dict) -> dict | None:
    """Return the control message that an event of the connection carries, or None if it carries none."""
    try:
        return unpack_control(message.get("text") or "")
    except ValueError:
        return None


async def _say(send, type: str, **fields) -> None:
    await send({"type": "websocket.send", "text": pack_control(type, **fields)})


async def closed(send, reason: str) -> None:
    """Say why and close: the relay ends every connection it accepted with `closed{reason}` and close code 1000."""
    await _say(send, "closed", reason=reason)
    await send({"type": "websocket.close", "code": 1000})
