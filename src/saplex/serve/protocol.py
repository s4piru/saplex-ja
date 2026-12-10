"""Wire protocol v2 between the browser and the relay (docs/spec/07-serving.md, section "Wire protocol v2")."""

import json
import struct

import numpy as np

VERSION = 2  # 2: `hello` carries the visitor's choice of the head (`head`)
MIC, AGENT = 1, 2  # kind of an audio packet: uplink, downlink
SAMPLE_RATE = 24_000  # Hz, mono
MIC_SAMPLES = 480  # samples of every uplink packet: 20 ms
MAX_CONTROL_BYTES = 1024  # no message of a client is longer (a mic packet has 976 bytes)

_HEADER = struct.Struct("<BBHIQ")  # version, kind, flags, seq, first_sample


def pack_audio(kind: int, seq: int, first_sample: int, pcm: np.ndarray) -> bytes:
    """Return one binary message: the 16-byte header, then the int16 samples `pcm` as PCM16LE."""
    return _HEADER.pack(VERSION, kind, 0, seq, first_sample) + pcm.astype("<i2").tobytes()


def unpack_audio(data: bytes) -> tuple[int, int, int, np.ndarray]:
    """Return `(kind, seq, first_sample, int16 samples)` of a binary message, or raise ValueError if it is malformed."""
    if len(data) < _HEADER.size or len(data) % 2:
        raise ValueError(f"an audio packet is a 16-byte header and whole samples, got {len(data)} bytes")
    version, kind, flags, seq, first_sample = _HEADER.unpack_from(data)
    if (version, flags) != (VERSION, 0) or kind not in (MIC, AGENT):
        raise ValueError(f"not a header of version {VERSION}: version {version}, kind {kind}, flags {flags}")
    return kind, seq, first_sample, np.frombuffer(data, "<i2", offset=_HEADER.size)


def pack_control(type: str, **fields) -> str:
    """Return one text message: the JSON object of the control message `type` with its fields."""
    return json.dumps({"type": type, **fields})


def unpack_control(text: str) -> dict:
    """Return the control message of a client, `hello{v, ticket, head}` or `end`, or raise ValueError if it is neither.
    A `hello` of another version, an old client's, is neither.

    The error never quotes the message: it may hold a ticket.
    """
    if len(text.encode()) > MAX_CONTROL_BYTES:
        raise ValueError(f"a control message has at most {MAX_CONTROL_BYTES} bytes")
    try:
        message = json.loads(text)
    except RecursionError as error:  # brackets nested deeper than the interpreter follows
        raise ValueError("a control message is one flat JSON object") from error
    if message == {"type": "end"}:
        return message
    if (
        isinstance(message, dict)
        and message.keys() == {"type", "v", "ticket", "head"}
        and message["type"] == "hello"
        and type(message["v"]) is int
        and message["v"] == VERSION
        and isinstance(message["ticket"], str)
        and type(message["head"]) is bool
    ):
        return message
    raise ValueError("neither hello{v, ticket, head} of this version nor end")
