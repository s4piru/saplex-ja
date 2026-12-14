"""What the adapters of fdb-ja do without a model (docs/spec/06-evaluation.md, "fdb-ja"): a system that runs frame by
frame driven over an item's input (`drive`, `Session`), a remote one fed in real time in 20 ms chunks and heard as
its chunks arrive (`converse`), Silero-VAD on the input's clock (`speech`), a clip at the set's rate (`at_rate`), and
the files of the eval volume: an item's input (`write_wav`, `read_wav`) and a system's output (`save`, `load`), one
item after the other (`run_items`). numpy only: the models are given."""

import asyncio
import base64
import json
import wave
from pathlib import Path

import numpy as np

from saplex.datagen.augment import resampled
from saplex.eval.fdb import CONFIG
from saplex.eval.fdb.protocol import Output, run
from saplex.serve.engines.base import StepOut

RATE = CONFIG["rate"]
CHUNK = RATE // 50  # samples of a 20 ms chunk sent to a remote system: 960 bytes of PCM16, an even length


def padded(audio, size) -> np.ndarray:
    """`audio` with silence behind it up to a whole number of pieces of `size` samples."""
    return np.pad(np.asarray(audio, np.float32), (0, -len(audio) % size))


def pcm16(samples) -> np.ndarray:
    """Float samples, full scale 1.0, in 16 bits."""
    return np.clip(np.rint(np.asarray(samples) * 32768), -32768, 32767).astype("<i2")


def drive(engine, audio, seed) -> Output:
    """The output of `engine`, an open engine that runs frame by frame (`saplex.serve.engines.base`, `frame_samples`
    a frame), for the input `audio`: started with `seed`, then given every frame of `audio`, the last one filled
    with silence. A step's chunk is sent once that step's frame of input has come in: at its end on the input's
    clock. A chunk that `start` gives (a model that speaks before it hears, as Haru-4B) is sent at 0. The text is
    that of its tokens (`token_text`, else `str`). ValueError unless every chunk is one frame (the engine's audio is
    at RATE, `saplex.serve.engines.base`): a chunk of another length would shift every later one on the clock."""
    size, said = engine.frame_samples, getattr(engine, "token_text", str)
    audio = padded(audio, size)
    first = engine.start(seed)
    outs, times = ([first], [0.0]) if first is not None else ([], [])
    for at in range(0, len(audio), size):
        outs.append(engine.step(audio[at : at + size]))
        times.append((at + size) / RATE)
    chunks = [np.asarray(out.pcm, np.float32) for out in outs]
    text = "".join(said(out.token) for out in outs if out.token is not None)
    lengths = [len(chunk) for chunk in chunks]
    if set(lengths) != {size}:
        raise ValueError(f"chunks of {sorted(set(lengths))} samples, not one frame of {size} at {RATE} Hz each")
    return Output(audio=np.concatenate(chunks), times=times, lengths=lengths, fed=len(audio) / RATE, text=text)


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


async def converse(ws, audio, session, wait=15.0, every=1.0) -> tuple[Output, dict]:
    """One session of the GPT-Live primary WebSocket on the open connection `ws` (`send`, `recv`, `ping` and
    iteration, as `websockets` has them): `session.start` with `session`; once `session.started` has come,
    `audio` in real time in CHUNK pieces of PCM16 (the last one filled with silence), each sent once its 20 ms
    have passed on the input's clock, as a frame system's step comes at its frame's end; then `session.close`, and
    the events until `session.closed`, at most `wait` s more. Every audio delta is kept with the second at which it
    came; the output transcript is the text. Returns the output and `session` (its id), `usage` (of
    `session.closed`) and `rtt_ms` (the round trip of a ping every `every` s while the session runs). RuntimeError
    if the session does not start, if an `error` event comes, or if `session.closed` has no usage: a failed session
    is never kept as an output."""
    loop = asyncio.get_running_loop()
    await ws.send(json.dumps({"type": "session.start", "event_id": "start", "session": session}))
    found = {"session": None, "usage": None, "rtt_ms": []}
    while found["session"] is None:
        event = json.loads(await ws.recv())
        if event["type"] == "error":
            raise RuntimeError(f"the session did not start: {event.get('error')}")
        if event["type"] == "session.started":
            found["session"] = event["session"]["id"]
    pcm, arrived, said = pcm16(padded(audio, CHUNK)).tobytes(), [], []
    origin = loop.time()

    async def send():
        for number, at in enumerate(range(0, len(pcm), 2 * CHUNK)):
            await asyncio.sleep(max(0.0, origin + (number + 1) * CHUNK / RATE - loop.time()))
            piece = base64.b64encode(pcm[at : at + 2 * CHUNK]).decode("ascii")
            await ws.send(json.dumps({"type": "session.input_audio.append", "audio": piece}))
        await ws.send(json.dumps({"type": "session.close", "event_id": "close"}))

    async def receive():
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "session.output_audio.delta":
                arrived.append((loop.time() - origin, base64.b64decode(event["delta"])))
            elif event["type"] == "session.output_transcript.delta":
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
    return heard(arrived, len(pcm) / 2 / RATE, "".join(said)), found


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


def save(path, output, **extra) -> None:
    """`output` as the file `path` (.npz): its audio in 16 bits, times, lengths, fed and text, and `extra` (what
    else a system reports of the item, as GPT-Live's usage) as JSON."""
    np.savez(
        path,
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
        )


def noted(path) -> dict:
    """The `extra` that `save` wrote with the output in the file `path`."""
    with np.load(path) as file:
        return json.loads(str(file["extra"]))


def run_items(system, items, folder, out, done=lambda: None) -> list[str]:
    """`protocol.run(system, item)` for each of `items` (an item of the set, its input `<id>.wav` in `folder`) that
    has no output in `out` yet, each written there as `<id>.npz` as soon as it is made, then `done()` (the commit of
    the volume): a restart loses nothing. Returns the ids it ran."""
    out, ran = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    for item in items:
        if (out / f"{item['id']}.npz").exists():
            continue
        output = run(system, item | {"audio": read_wav(Path(folder, f"{item['id']}.wav"))})
        save(out / f"{item['id']}.part.npz", output, **output.pop("extra", {}))
        (out / f"{item['id']}.part.npz").replace(out / f"{item['id']}.npz")
        done()
        ran.append(item["id"])
    return ran
