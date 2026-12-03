"""Replay a recording through an engine, offline, and write what the engine answers.

    python scripts/replay.py --engine fake in.wav out.wav

in.wav is mono PCM16 at 24 kHz. The engine reads it frame by frame as one conversation, and out.wav gets the audio
of every step in the same format: both hold the same whole frames (a last part of in.wav shorter than a frame is
left out). The engine `llm_jp_moshi` needs the extra `moshi`, a GPU with 24 GB and the model volume at /models; it
runs in the job of scripts/measure_baseline.py.
"""

import argparse
import time
import wave

import numpy as np

from saplex.cloud import volume
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine
from saplex.serve.protocol import SAMPLE_RATE
from saplex.serve.relay import SPEECH_PEAK
from saplex.text.charset import ALLOWED

SEED = 0  # of every replay
ENGINES = {
    "fake": FakeEngine,
    "llm_jp_moshi": lambda: LlmJpMoshiEngine(volume.snapshot("llm-jp/llm-jp-moshi-v1")),
}


def read_wav(path):
    """The samples of a mono PCM16 file at 24 kHz as float32, full scale 1.0 (the rule of spec 07 for the wire)."""
    with wave.open(str(path), "rb") as f:
        found = (f.getnchannels(), 8 * f.getsampwidth(), f.getframerate())
        if found != (1, 16, SAMPLE_RATE):
            raise ValueError(f"{path}: expected 1 channel, 16 bits, {SAMPLE_RATE} Hz, got {found}")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768


def write_wav(path, pcm):
    """Write float samples, full scale 1.0, as a mono PCM16 file at 24 kHz."""
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2").tobytes())


def replay(engine, pcm, clock=time.perf_counter):
    """One conversation of the open `engine` over the whole frames of `pcm`, with the seed SEED.

    Returns what every step gave, and how many seconds every step took by `clock`.
    """
    n = engine.frame_samples
    engine.start(SEED)
    outs, seconds = [], []
    for first in range(0, pcm.size - n + 1, n):
        began = clock()
        outs.append(engine.step(pcm[first : first + n]))
        seconds.append(clock() - began)
    return outs, seconds


def stats(outs, seconds, token_text):
    """The numbers of a replay: the time of its steps, the level of the reply and the text written with it.

    `outs` and `seconds` are what `replay` returned, and `token_text` gives the text of a token of the engine.
    """
    ms = 1000 * np.array(seconds)
    reply = np.concatenate([step.pcm for step in outs])
    loud = [k for k, step in enumerate(outs) if np.abs(step.pcm).max() > SPEECH_PEAK]  # what the relay calls speech
    text = "".join(token_text(step.token) for step in outs if step.token is not None)
    return {
        "frames": len(outs),
        "step_ms": {
            "mean": float(ms.mean()),
            **dict(zip(("p50", "p90", "p99"), np.percentile(ms, [50, 90, 99]).tolist(), strict=True)),
            "max": float(ms.max()),
            "over_80": int((ms > 80).sum()),
        },
        "reply": {
            "peak": float(np.abs(reply).max()),
            "rms": float(np.sqrt(np.mean(reply**2))),
            "loud_frames": len(loud),
            "first_loud": loud[0] if loud else None,
            "last_loud": loud[-1] if loud else None,
        },
        "text": text,
        "text_tokens": sum(step.token is not None for step in outs),
        "japanese_chars": sum(c in ALLOWED for c in text),
        "other_chars": sum(c not in ALLOWED and not c.isspace() for c in text),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay a mono PCM16 file at 24 kHz through an engine.")
    parser.add_argument("--engine", choices=list(ENGINES), required=True)
    parser.add_argument("infile")
    parser.add_argument("outfile")
    args = parser.parse_args(argv)
    pcm = read_wav(args.infile)
    engine = ENGINES[args.engine]()
    engine.open()
    outs, _ = replay(engine, pcm)
    engine.close()
    write_wav(args.outfile, np.array([out.pcm for out in outs], np.float32).ravel())


if __name__ == "__main__":
    main()
