"""What the adapters of fdb-ja do without a model (docs/spec/06-evaluation.md, "fdb-ja"): what an item gives a system
(`source`: its stored input, `Fixed`, or the closed loop of multi_qa, `protocol.Loop`), a system that runs frame by
frame driven over it (`drive`, `Session`), a remote one fed in real time in 20 ms chunks and heard as its chunks
arrive (`converse`), the two calibration systems (`Silent`, `Babble`), Silero-VAD on the input's clock (`speech`), a
clip at the set's rate (`at_rate`), and the files of the eval volume: an item's input (`write_wav`, `read_wav`,
`read_track`) and a system's output (`save`, `load`), one item after the other (`run_items`). numpy only: the models
are given."""

import asyncio
import base64
import json
import wave
from pathlib import Path

import numpy as np

from saplex.datagen.augment import resampled
from saplex.eval.fdb import CONFIG
from saplex.eval.fdb.protocol import Loop, Output, run
from saplex.serve.engines.base import StepOut

RATE = CONFIG["rate"]
CHUNK = RATE // 50  # samples of a 20 ms chunk sent to a remote system: 960 bytes of PCM16, an even length


def pcm16(samples) -> np.ndarray:
    """Float samples, full scale 1.0, in 16 bits."""
    return np.clip(np.rint(np.asarray(samples) * 32768), -32768, 32767).astype("<i2")


class Fixed:
    """The input of an item that does not depend on the model, its stored `audio`, as `protocol.Loop` gives one:
    `input(at, size)` (past its end, silence), `length`, and nothing to hear or judge."""

    starts = None

    def __init__(self, audio):
        self.audio, self.length = np.asarray(audio, np.float32), len(audio)

    def input(self, at, size) -> np.ndarray:
        return np.pad(self.audio[at : at + size], (0, max(0, at + size - max(at, self.length))))

    def heard(self, at, chunk) -> None:
        pass

    def advance(self, now) -> None:
        pass


def source(item) -> "Fixed | Loop":
    """What `item` gives a system: its stored input `audio` (`Fixed`), or of a multi_qa item the closed loop over its
    question `clips` with the room tone `track` under it (`protocol.Loop`)."""
    return Loop(item["clips"], item["track"]) if "clips" in item else Fixed(item["audio"])


def drive(engine, given, seed) -> Output:
    """The output of `engine`, an open engine that runs frame by frame (`saplex.serve.engines.base`, `frame_samples`
    a frame), for the input `given` (`source`): started with `seed`, then given the input frame by frame until it
    ends (the last frame filled with silence). A step's chunk is sent once that step's frame of input has come in:
    at its end on the input's clock, and heard from then on. A chunk that `start` gives (a model that speaks before
    it hears, as Haru-4B) is sent at 0. The text is that of its tokens (`token_text`, else `str`). ValueError unless
    every chunk is one frame (the engine's audio is at RATE, `saplex.serve.engines.base`): a chunk of another length
    would shift every later one on the clock."""
    size, said = engine.frame_samples, getattr(engine, "token_text", str)
    first = engine.start(seed)
    outs, times = ([first], [0.0]) if first is not None else ([], [])
    if first is not None:
        given.heard(0, first.pcm)
    at = 0
    while given.length is None or at < given.length:
        out = engine.step(given.input(at, size))
        at += size
        outs.append(out)
        times.append(at / RATE)
        given.heard(at, out.pcm)
        given.advance(at)
    chunks = [np.asarray(out.pcm, np.float32) for out in outs]
    text = "".join(said(out.token) for out in outs if out.token is not None)
    lengths = [len(chunk) for chunk in chunks]
    if set(lengths) != {size}:
        raise ValueError(f"chunks of {sorted(set(lengths))} samples, not one frame of {size} at {RATE} Hz each")
    output = Output(audio=np.concatenate(chunks), times=times, lengths=lengths, fed=at / RATE, text=text)
    return output | ({} if given.starts is None else {"starts": [start / RATE for start in given.starts]})


class Silent:
    """The calibration system that never speaks: a frame of silence for every frame it hears."""

    frame_samples = 1920

    def start(self, seed) -> None:
        return None

    def step(self, pcm) -> StepOut:
        return StepOut(pcm=np.zeros(self.frame_samples, np.float32), token=None, kind="none")


class Babble(Silent):
    """The calibration system that talks all the time: its `clip` (floats at RATE) over and over, from its start."""

    def __init__(self, clip):
        self.clip, self.at = np.asarray(clip, np.float32), 0

    def start(self, seed) -> None:
        self.at = 0

    def step(self, pcm) -> StepOut:
        self.at += self.frame_samples
        return StepOut(
            pcm=self.clip[np.arange(self.at - self.frame_samples, self.at) % len(self.clip)], token=None, kind="none"
        )


class Session:
    """A system that is a session as Haru-4B's `DuplexSession` is, as an engine for `drive`: `make(seed)` gives a
    new session, whose `start()` gives its first frame before it hears anything and `step(pcm)` the next one, each
    with `audio` and `text` ("" for none)."""

    def __init__(self, make, frame_samples):
        self.make, self.frame_samples, self.session = make, frame_samples, None

    def start(self, seed) -> StepOut:
        self.session = self.make(seed)
        return self.out(self.session.start())

    def step(self, pcm) -> StepOut:
        return self.out(self.session.step(pcm))

    @staticmethod
    def out(frame) -> StepOut:
        return StepOut(pcm=frame.audio, token=frame.text or None, kind="content" if frame.text else "none")


def heard(arrived, fed, text) -> Output:
    """The output of a remote system: `arrived`, its chunks of PCM16 as they came with the second on the input's
    clock at which each came (an odd byte waits for the next chunk), `fed` s of input sent, its `text`."""
    times, chunks, carry = [], [], b""
    for at, data in arrived:
        data = carry + data
        whole = len(data) - len(data) % 2
        chunks.append(np.frombuffer(data[:whole], "<i2").astype(np.float32) / 32768)
        times.append(at)
        carry = data[whole:]
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    return Output(audio=audio, times=times, lengths=[len(chunk) for chunk in chunks], fed=fed, text=text)


async def converse(ws, given, session, wait=15.0, every=1.0) -> tuple[Output, dict]:
    """One session of the GPT-Live primary WebSocket on the open connection `ws` (`send`, `recv`, `ping` and
    iteration, as `websockets` has them): `session.start` with `session`; once `session.started` has come, the
    input `given` (`source`) in real time in CHUNK pieces of PCM16 until it ends (the last one filled with silence),
    each sent once its 20 ms have passed on the input's clock, as a frame system's step comes at its frame's end;
    then `session.close`, and the events until `session.closed`, at most `wait` s more. Every audio delta is kept
    with the second at which it came and heard as a player plays it, in the order it came (the primary WebSocket
    sends no timing, no end of an answer and no signal to drop audio already sent: `protocol.timeline`); the input
    is judged on that before each chunk is made. The output transcript is the text. Returns the output and
    `session` (its id), `usage` (of `session.closed`), `rtt_ms` (the round trip of a ping every `every` s while the
    session runs) and `events` (every other event, with `at`, the second at which it came). RuntimeError if the
    session does not start, if an `error` event comes, or if `session.closed` has no usage: a failed session is
    never kept as an output."""
    loop = asyncio.get_running_loop()
    await ws.send(json.dumps({"type": "session.start", "event_id": "start", "session": session}))
    found = {"session": None, "usage": None, "rtt_ms": [], "events": []}
    while found["session"] is None:
        event = json.loads(await ws.recv())
        if event["type"] == "error":
            raise RuntimeError(f"the session did not start: {event.get('error')}")
        if event["type"] == "session.started":
            found["session"] = event["session"]["id"]
            found["events"].append({"at": 0.0} | event)  # the input's clock starts as it comes
    arrived, said, sent = [], [], [0]
    origin = loop.time()

    async def send():
        while given.length is None or sent[0] < given.length:
            await asyncio.sleep(max(0.0, origin + (sent[0] + CHUNK) / RATE - loop.time()))
            given.advance(sent[0])
            piece = base64.b64encode(pcm16(given.input(sent[0], CHUNK)).tobytes()).decode("ascii")
            await ws.send(json.dumps({"type": "session.input_audio.append", "audio": piece}))
            sent[0] += CHUNK
        await ws.send(json.dumps({"type": "session.close", "event_id": "close"}))

    async def receive():
        carry = b""
        async for message in ws:
            event, at = json.loads(message), loop.time() - origin
            if event["type"] == "session.output_audio.delta":
                data = carry + base64.b64decode(event["delta"])
                whole = len(data) - len(data) % 2
                arrived.append((at, data[len(carry) :]))
                given.heard(round(at * RATE), np.frombuffer(data[:whole], "<i2").astype(np.float32) / 32768)
                carry = data[whole:]
                continue
            found["events"].append({"at": round(at, 4)} | event)
            if event["type"] == "session.output_transcript.delta":
                said.append(event["delta"])
            elif event["type"] == "error":
                raise RuntimeError(f"the session failed: {event.get('error')}")
            elif event["type"] == "session.closed":
                found["usage"] = event.get("usage")
                return

    async def ping():
        while True:
            began = loop.time()
            await (await ws.ping())
            found["rtt_ms"].append(round(1000 * (loop.time() - began), 1))
            await asyncio.sleep(every)

    receiving, pinging = asyncio.create_task(receive()), asyncio.create_task(ping())
    try:
        await send()
        await asyncio.wait_for(receiving, wait)
    finally:
        for task in (receiving, pinging):
            task.cancel()
    if not found["usage"]:
        raise RuntimeError("the session ended without the usage of session.closed")
    output = heard(arrived, sent[0] / RATE, "".join(said))
    return output | ({} if given.starts is None else {"starts": [start / RATE for start in given.starts]}), found


def speech(samples, detect, quiet) -> list[tuple[int, int]]:
    """Silero-VAD's speech in `samples` at RATE as (start, end) in samples at RATE: `detect` is its
    `get_speech_timestamps` with the model bound, given the samples at vad.rate with the config's threshold,
    least speech and pad, and `quiet`, the least silence in s (vad.min_silence.input or .output)."""
    rules = CONFIG["vad"]
    low = resampled(np.asarray(samples, np.float32), len(samples) * rules["rate"] // RATE).astype(np.float32)
    found = detect(
        low,
        threshold=rules["threshold"],
        sampling_rate=rules["rate"],
        min_speech_duration_ms=round(1000 * rules["min_speech"]),
        min_silence_duration_ms=round(1000 * quiet),
        speech_pad_ms=round(1000 * rules["pad"]),
    )
    scale = RATE / rules["rate"]
    return [(round(one["start"] * scale), min(len(samples), round(one["end"] * scale))) for one in found]


def at_rate(samples, rate) -> np.ndarray:
    """A clip of `samples` at `rate` Hz, at RATE (Irodori-TTS writes 48 kHz)."""
    samples = np.asarray(samples, np.float32).reshape(-1)
    return samples if rate == RATE else resampled(samples, round(len(samples) * RATE / rate)).astype(np.float32)


def write_wav(path, samples) -> None:
    """`samples` as a mono PCM16 file at RATE."""
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm16(samples).tobytes())


def read_wav(path) -> np.ndarray:
    """The samples of a mono PCM16 file at RATE; ValueError for another kind of file."""
    with wave.open(str(path)) as file:
        if (shape := (file.getnchannels(), file.getsampwidth(), file.getframerate())) != (1, 2, RATE):
            raise ValueError(f"{path}: {shape}, expected mono, 16 bits and {RATE} Hz")
        return np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768


def read_track(path) -> np.ndarray:
    """The room tone stored with a set (`protocol.noise`), in 16 bits as written."""
    return np.rint(read_wav(path) * 32768).astype("<i2")


def save(path, output, **extra) -> None:
    """`output` as the file `path` (.npz): its audio in 16 bits, times, lengths, fed, text and the starts of a
    multi_qa item's questions, and `extra` (what else a system reports of the item, as GPT-Live's usage) as JSON."""
    np.savez(
        path,
        **({"starts": np.asarray(output["starts"], np.float64)} if "starts" in output else {}),
        audio=pcm16(output["audio"]),
        times=np.asarray(output["times"], np.float64),
        lengths=np.asarray(output["lengths"], np.int64),
        fed=output["fed"],
        text=json.dumps(output["text"], ensure_ascii=False),
        extra=json.dumps(extra, ensure_ascii=False),
    )


def load(path) -> Output:
    """The output in the file `path` that `save` wrote."""
    with np.load(path) as file:
        return Output(
            audio=file["audio"].astype(np.float32) / 32768,
            times=file["times"].tolist(),
            lengths=file["lengths"].tolist(),
            fed=float(file["fed"]),
            text=json.loads(str(file["text"])),
        ) | ({"starts": file["starts"].tolist()} if "starts" in file.files else {})


def noted(path) -> dict:
    """The `extra` that `save` wrote with the output in the file `path`."""
    with np.load(path) as file:
        return json.loads(str(file["extra"]))


def given(item, folder) -> dict:
    """`item` with what a system is given (`source`): its input `<id>.wav` in `folder` as `audio`; of a multi_qa item
    its question clips `<id>-<k>.wav` (k from 1) as `clips` and the set's room tone (`noise.wav` beside `folder`) as
    `track`."""
    if "sizes" not in item:
        return item | {"audio": read_wav(Path(folder, f"{item['id']}.wav"))}
    clips = [read_wav(Path(folder, f"{item['id']}-{k + 1}.wav")) for k in range(len(item["sizes"]))]
    return item | {"clips": clips, "track": read_track(Path(folder).parent / "noise.wav")}


def run_items(system, items, folder, out, done=lambda: None) -> list[str]:
    """`protocol.run(system, item)` for each of `items` (an item of the set, with what it gives a system from
    `folder`, `given`) that has no output in `out` yet, each written there as `<id>.npz` as soon as it is made, then
    `done()` (the commit of the volume): a restart loses nothing. Returns the ids it ran."""
    out, ran = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    for item in items:
        if (out / f"{item['id']}.npz").exists():
            continue
        output = run(system, given(item, folder))
        save(out / f"{item['id']}.part.npz", output, **output.pop("extra", {}))
        (out / f"{item['id']}.part.npz").replace(out / f"{item['id']}.npz")
        done()
        ran.append(item["id"])
    return ran
