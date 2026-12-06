"""Replay a recording through an engine, offline, and write what the engine answers.

    python scripts/replay.py --engine fake in.wav out.wav
    python scripts/replay.py --engine fake --pace --numbers numbers.json a.wav a-out.wav b.wav b-out.wav

in.wav is mono PCM16 at 24 kHz. The engine reads it frame by frame as one conversation, and out.wav gets the audio
of every step in the same format: both hold the same whole frames (a last part of in.wav shorter than a frame is
left out). More pairs of files are more conversations of the engine, which is opened once. With `--pace` a frame
is given when it is due, one every frame time; `--numbers` writes how long `open` took and the `stats` of every
conversation, with what the engine reports of it. The engine `llm_jp_moshi` needs the extra `moshi`, a GPU with
24 GB and the model volume at /models; it runs in the job of scripts/measure_baseline.py. The engine `paper_ja`
needs the authors' environment, an H200, the model volume and the files of its profile; it runs in the job of
scripts/run_paper.py.
"""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

from saplex.cloud import volume
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine
from saplex.serve.protocol import SAMPLE_RATE
from saplex.serve.relay import SPEECH_PEAK
from saplex.text.charset import ALLOWED

SEED = 0  # of every replay
MOSHI = "llm-jp/llm-jp-moshi-v1"
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
PROFILE = Path(__file__).resolve().parents[1] / "configs" / "serve" / "profile_ja.yaml"


def paper_ja():
    from saplex.cloud import japanese
    from saplex.serve.engines.paper_ja import PaperJaEngine

    base = {"moshi": volume.snapshot(MOSHI) / "model.safetensors", "qwen": volume.snapshot(QWEN[0]) / QWEN[1]}
    return PaperJaEngine(PROFILE, base, japanese.vocabulary())


ENGINES = {"fake": FakeEngine, "llm_jp_moshi": lambda: LlmJpMoshiEngine(volume.snapshot(MOSHI)), "paper_ja": paper_ja}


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


def replay(engine, pcm, clock=time.perf_counter, pace=False, sleep=time.sleep):
    """One conversation of the open `engine` over the whole frames of `pcm`, with the seed SEED.

    With `pace` frame k is given k frame times after the first, or at once if the steps before it were late.
    Returns what every step gave, and how many seconds every step took by `clock`.
    """
    n = engine.frame_samples
    engine.start(SEED)
    outs, seconds = [], []
    origin = clock() if pace else None
    for first in range(0, pcm.size - n + 1, n):
        if pace:
            sleep(max(0.0, origin + first / SAMPLE_RATE - clock()))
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
            **dict(zip(("p50", "p90", "p95", "p99"), np.percentile(ms, [50, 90, 95, 99]).tolist(), strict=True)),
            "max": float(ms.max()),
            "max_frame": int(ms.argmax()),
            "over_80": int((ms > 80).sum()),
            "over_80_ms": float(np.maximum(ms - 80, 0).sum()),  # the time by which the late steps were late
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
    parser.add_argument("--pace", action="store_true", help="give every frame when it is due")
    parser.add_argument("--numbers", help="a file for the numbers of the conversations, as JSON")
    parser.add_argument("files", nargs="+", metavar="in.wav out.wav", help="a recording and the file for its answer")
    args = parser.parse_args(argv)
    if len(args.files) % 2:
        parser.error("every recording needs a file for its answer")
    recordings = [read_wav(infile) for infile in args.files[::2]]
    engine = ENGINES[args.engine]()
    began = time.perf_counter()
    engine.open()
    numbers = {"open_seconds": time.perf_counter() - began, "conversations": []}
    for pcm, outfile in zip(recordings, args.files[1::2], strict=True):
        outs, seconds = replay(engine, pcm, pace=args.pace)
        write_wav(outfile, np.array([out.pcm for out in outs], np.float32).ravel())
        if args.numbers and outs:
            said = stats(outs, seconds, getattr(engine, "token_text", str))
            numbers["conversations"].append(said | getattr(engine, "report", dict)())
    engine.close()
    if args.numbers:
        Path(args.numbers).write_text(json.dumps(numbers, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
