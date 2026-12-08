"""Tests of scripts/replay.py with the fake engine. Deterministic, CPU only, without torch or moshi."""

import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import replay

from saplex.serve.engines.base import StepOut
from saplex.serve.engines.fake import FakeEngine

ROOT = Path(__file__).resolve().parents[1]
FRAME = 1920
# The recording: the level of each frame, and whether the fake engine answers it. After the eight frames come 100
# samples that fill no frame.
LEVELS = (0.0, 0.5, 0.5, 0.03, 1.0, 0.0, 0.5, 0.5)
ANSWERED = (False, True, True, False, True, False, True, True)
REST = 100


def wav(path, samples, channels=1, width=2, rate=24000):
    """Write a WAV file with the standard library and return its path."""
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())
    return path


def fmt(path):
    """Channels, bytes per sample, sample rate and int16 samples of a WAV file."""
    with wave.open(str(path), "rb") as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2")
        return f.getnchannels(), f.getsampwidth(), f.getframerate(), samples


@pytest.fixture
def recording(tmp_path):
    levels = np.repeat(np.array([*LEVELS, 0.5]), FRAME)[: len(LEVELS) * FRAME + REST]
    return wav(tmp_path / "in.wav", np.rint(levels * 32768).clip(max=32767).astype("<i2"))


def tone():
    """What the fake engine answers to the recording, as the samples of a PCM16 file."""
    sine = 0.125 * np.sin(2 * np.pi * 440 * np.arange(len(LEVELS) * FRAME) / 24000)
    return np.rint(32768 * sine * np.repeat(ANSWERED, FRAME)).astype(np.int16)


def test_the_command_writes_the_answer_of_the_fake_engine_as_a_24_khz_file(recording, tmp_path):
    replay.main(["--engine", "fake", str(recording), str(tmp_path / "out.wav")])
    channels, width, rate, samples = fmt(tmp_path / "out.wav")
    assert (channels, width, rate) == (1, 2, 24000)
    assert samples.size == len(LEVELS) * FRAME  # every whole frame of the recording and nothing of the rest
    assert np.array_equal(samples, tone())


def test_the_script_runs_as_a_command(recording, tmp_path):
    command = [sys.executable, ROOT / "scripts" / "replay.py", "--engine", "fake", recording, tmp_path / "out.wav"]
    subprocess.run(command, check=True, env={"PYTHONPATH": str(ROOT / "src")})
    assert np.array_equal(fmt(tmp_path / "out.wav")[3], tone())


def test_a_recording_shorter_than_a_frame_gives_an_empty_file(tmp_path):
    short = wav(tmp_path / "in.wav", np.full(FRAME - 1, 16384, "<i2"))
    replay.main(["--engine", "fake", str(short), str(tmp_path / "out.wav")])
    assert fmt(tmp_path / "out.wav")[:3] == (1, 2, 24000)
    assert fmt(tmp_path / "out.wav")[3].size == 0


def test_a_recording_of_whole_frames_is_replayed_to_its_last_frame(tmp_path):
    whole = wav(tmp_path / "in.wav", np.full(FRAME, 16384, "<i2"))
    replay.main(["--engine", "fake", str(whole), str(tmp_path / "out.wav")])
    assert fmt(tmp_path / "out.wav")[3].size == FRAME


@pytest.mark.parametrize("arguments", [["in.wav", "out.wav"], ["--engine", "moshi", "in.wav", "out.wav"]])
def test_the_command_wants_one_of_the_engines(arguments, capsys):
    with pytest.raises(SystemExit) as exit:
        replay.main(arguments)
    assert exit.value.code == 2
    assert "--engine" in capsys.readouterr().err


def test_the_baseline_engine_is_given_its_files_on_the_model_volume():
    assert sorted(replay.ENGINES) == ["fake", "llm_jp_moshi", "paper_ja", "paper_ja_live"]
    root = replay.ENGINES["llm_jp_moshi"]().root
    lock = json.loads((ROOT / "locks" / "models.json").read_text(encoding="utf-8"))
    for name in ("model.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors", "tokenizer_spm_32k_3.model"):
        assert str((root / name).relative_to("/models")) in lock


def test_the_paper_engine_is_measured_on_the_profile_of_the_evaluations_and_served_on_the_other(monkeypatch):
    monkeypatch.setattr(replay, "served", lambda profile: profile.name)
    assert replay.ENGINES["paper_ja"]() == "profile_ja.yaml"  # no room tone is added to a record of an evaluation
    assert replay.ENGINES["paper_ja_live"]() == "profile_ja_live.yaml"


@pytest.mark.parametrize(("channels", "width", "rate"), [(2, 2, 24000), (1, 1, 24000), (1, 2, 16000)])
def test_read_wav_takes_mono_pcm16_at_24_khz_only(tmp_path, channels, width, rate):
    path = wav(tmp_path / "in.wav", np.zeros(4 * channels * width, np.uint8), channels, width, rate)
    message = f"expected 1 channel, 16 bits, 24000 Hz, got ({channels}, {8 * width}, {rate})"
    with pytest.raises(ValueError, match=re.escape(message)):
        replay.read_wav(path)


def test_samples_are_written_and_read_by_the_rule_of_the_wire(tmp_path):
    # Spec 07: a sample x is the integer nearest to 32768 * x, limited to -32768..32767, and comes back as s / 32768.
    pcm = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 1.4 / 32768, 1.6 / 32768, -1.6 / 32768], np.float32)
    replay.write_wav(tmp_path / "x.wav", pcm)
    channels, width, rate, samples = fmt(tmp_path / "x.wav")
    assert (channels, width, rate) == (1, 2, 24000)
    assert samples.tolist() == [0, 16384, -16384, 32767, -32768, 32767, -32768, 1, 2, -2]
    back = replay.read_wav(tmp_path / "x.wav")
    assert back.dtype == np.float32
    assert np.array_equal(back, samples / 32768)


class Recorder(FakeEngine):
    """The fake engine, with a list of the calls made to it."""

    def __init__(self):
        self.calls = []

    def open(self):
        self.calls.append("open")

    def close(self):
        self.calls.append("close")

    def start(self, seed):
        self.calls.append(("start", seed))
        super().start(seed)

    def step(self, pcm):
        self.calls.append(("step", pcm.shape, float(pcm[0])))
        return super().step(pcm)


def test_replay_is_one_conversation_over_the_whole_frames_and_times_every_step():
    pcm = np.repeat(np.array([0.5, 0.0, 0.25, 0.75], np.float32), FRAME)[: 3 * FRAME + REST]
    ticks = iter([10.0, 10.02, 20.0, 20.05, 30.0, 30.09])  # the clock is read before and after every step
    engine = Recorder()

    def clock():
        engine.calls.append("clock")
        return next(ticks)

    outs, seconds = replay.replay(engine, pcm, clock)
    steps = [("step", (FRAME,), level) for level in (0.5, 0.0, 0.25)]
    assert engine.calls == [("start", 0), *(call for step in steps for call in ("clock", step, "clock"))]
    assert [bool(out.pcm.any()) for out in outs] == [True, False, True]
    assert seconds == pytest.approx([0.02, 0.05, 0.09])
    assert next(ticks, None) is None  # six readings, no more


def test_a_paced_replay_gives_every_frame_when_it_is_due_or_at_once_if_it_is_late():
    pcm = np.zeros(3 * FRAME, np.float32)
    # The origin, then for every frame: the time before the wait, and the times before and after the step.
    ticks = iter([10.0, 10.0, 10.0, 10.02, 10.02, 10.08, 10.2, 10.2, 10.2, 10.21])
    waits = []
    outs, seconds = replay.replay(Recorder(), pcm, lambda: next(ticks), pace=True, sleep=waits.append)
    assert waits == pytest.approx([0.0, 0.06, 0.0])  # frame 1 is due at 10.08; frame 2 was due at 10.16
    assert len(outs) == 3 and seconds == pytest.approx([0.02, 0.12, 0.01])


def test_more_pairs_of_files_are_more_conversations_of_one_engine_with_their_numbers(tmp_path, monkeypatch):
    engine = Recorder()
    engine.report = lambda: {"frames": 1}
    monkeypatch.setitem(replay.ENGINES, "fake", lambda: engine)
    one = wav(tmp_path / "a.wav", np.zeros(FRAME, "<i2"))
    two = wav(tmp_path / "b.wav", np.full(2 * FRAME, 16384, "<i2"))
    files = [str(one), str(tmp_path / "a-out.wav"), str(two), str(tmp_path / "b-out.wav")]
    replay.main(["--engine", "fake", "--pace", "--numbers", str(tmp_path / "n.json"), *files])
    steps = [("step", (FRAME,), 0.0), ("start", 0), ("step", (FRAME,), 0.5), ("step", (FRAME,), 0.5)]
    assert engine.calls == ["open", ("start", 0), *steps, "close"]
    assert fmt(tmp_path / "b-out.wav")[3].size == 2 * FRAME
    numbers = json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))
    assert numbers["open_seconds"] >= 0 and [one["frames"] for one in numbers["conversations"]] == [1, 1]
    assert numbers["conversations"][1]["reply"]["loud_frames"] == 2 and numbers["conversations"][1]["text"] == ""
    with pytest.raises(SystemExit):
        replay.main(["--engine", "fake", *files[:3]])


def test_the_command_opens_the_engine_before_the_conversation_and_closes_it_after(tmp_path, monkeypatch):
    engine = Recorder()
    monkeypatch.setitem(replay.ENGINES, "fake", lambda: engine)
    one = wav(tmp_path / "in.wav", np.zeros(FRAME, "<i2"))
    replay.main(["--engine", "fake", str(one), str(tmp_path / "out.wav")])
    assert engine.calls == ["open", ("start", 0), ("step", (FRAME,), 0.0), "close"]


def test_stats_are_the_step_times_the_level_of_the_reply_and_its_text():
    # Four steps. The relay takes a frame for speech above 1/32 = 0.03125 of full scale: the two in the middle.
    quiet, loud = np.full(FRAME, 0.03, np.float32), np.full(FRAME, 0.5, np.float32)
    steps = [(quiet, None), (loud, 5), (loud, 6), (quiet, 7)]
    outs = [StepOut(pcm, token, "none" if token is None else "content") for pcm, token in steps]
    numbers = replay.stats(outs, [0.01, 0.02, 0.04, 0.09], {5: "は", 6: " ", 7: "a"}.get)
    times = {"mean": 40, "p50": 30, "p90": 75, "p95": 82.5, "p99": 88.5, "max": 90, "max_frame": 3, "over_80": 1}
    times |= {"over_80_ms": 10}
    assert numbers.pop("step_ms") == pytest.approx(times)
    level = {"peak": 0.5, "rms": ((0.5**2 + 0.03**2) / 2) ** 0.5, "loud_frames": 2, "first_loud": 1, "last_loud": 2}
    assert numbers.pop("reply") == pytest.approx(level)
    assert numbers == {"frames": 4, "text": "は a", "text_tokens": 3, "japanese_chars": 1, "other_chars": 1}
