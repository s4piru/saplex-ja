"""Tests of the engine interface and the fake engine (docs/spec/07-serving.md). Deterministic, CPU only."""

import inspect
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines import base
from saplex.serve.engines.base import Engine, StepOut
from saplex.serve.engines.fake import FakeEngine

SPEC_07 = Path(__file__).resolve().parents[2] / "docs" / "spec" / "07-serving.md"
FRAME = 1920
ABOVE = float(np.nextafter(np.float32(1 / 32), np.float32(1)))  # the smallest float32 above the threshold of the fake

# The test conversation: the level of each input frame, and whether the fake answers it. It begins in silence and
# ends on an answered frame, and backwards it does the opposite. Eight frames, not five or ten: the tone is back at
# phase zero every five frames (176 cycles), so a clock that `start` did not reset would go unnoticed after a
# conversation of that length.
LEVELS = (0.0, 0.5, 0.5, 0.03, 1.0, 0.0, 0.5, 0.5)
ANSWERED = (False, True, True, False, True, False, True, True)
BACKWARDS = LEVELS[::-1]


def converse(engine, levels=LEVELS, seed=0):
    """Run one conversation, a frame of constant level per entry, and return the agent audio of all its frames."""
    engine.start(seed)
    return np.concatenate([engine.step(np.full(FRAME, level, np.float32)).pcm for level in levels])


def test_base_declares_the_interface_exactly_as_spec_07_writes_it():
    block = SPEC_07.read_text(encoding="utf-8").split("## Engine interface\n\n```python\n")[1].split("```")[0]
    after_the_imports = Path(base.__file__).read_text(encoding="utf-8").partition("\n\n\n")[2]
    assert after_the_imports == block


def test_the_fake_engine_has_every_member_of_the_protocol():
    assert (FakeEngine.name, FakeEngine.frame_samples) == ("fake", FRAME)
    for name in ("open", "start", "step", "close"):
        assert inspect.signature(getattr(FakeEngine, name)) == inspect.signature(getattr(Engine, name), eval_str=True)


@pytest.mark.parametrize("level", [0.0, 0.5])
def test_step_returns_one_float32_frame_and_no_token(level):
    engine = FakeEngine()
    engine.start(0)
    out = engine.step(np.full(FRAME, level, np.float32))
    assert isinstance(out, StepOut)
    assert (out.pcm.dtype, out.pcm.shape, out.token, out.kind) == (np.float32, (FRAME,), None, "none")


def test_a_frame_above_the_threshold_is_answered_with_a_440_hz_tone_and_any_other_with_silence():
    audio = converse(FakeEngine())
    answered = np.repeat(ANSWERED, FRAME)
    tone = 0.125 * np.sin(2 * np.pi * 440 * np.arange(audio.size) / 24000)  # one sine over the whole conversation
    np.testing.assert_allclose(audio[answered], tone[answered], rtol=0, atol=1e-7)
    assert not audio[~answered].any()


@pytest.mark.parametrize("position", [0, FRAME // 2, FRAME - 1])
@pytest.mark.parametrize(("peak", "answered"), [(1 / 32, False), (ABOVE, True), (-1 / 32, False), (-ABOVE, True)])
def test_the_level_of_a_frame_is_its_peak_and_the_threshold_is_1_over_32(position, peak, answered):
    frame = np.zeros(FRAME, np.float32)
    frame[position] = peak
    engine = FakeEngine()
    engine.start(0)
    assert engine.step(frame).pcm.any() == answered


@pytest.mark.parametrize("earlier", [LEVELS, BACKWARDS])
@pytest.mark.parametrize("later", [LEVELS, BACKWARDS])
def test_start_clears_all_state_so_two_conversations_give_identical_output(earlier, later):
    engine = FakeEngine()
    engine.open()
    converse(engine, earlier)
    assert np.array_equal(converse(engine, later), converse(FakeEngine(), later))  # as on a new engine
    engine.close()


def test_the_fake_engine_is_fully_deterministic():
    audio = converse(FakeEngine())
    assert np.array_equal(audio, converse(FakeEngine()))  # another instance
    assert np.array_equal(audio, converse(FakeEngine(), seed=1))  # nothing is random: another seed changes nothing


@pytest.mark.parametrize("shape", [(FRAME - 1,), (FRAME + 1,), (3200,), (0,), (), (1, FRAME), (FRAME, 1)])
def test_step_rejects_a_wrong_frame_size(shape):
    engine = FakeEngine()
    engine.start(0)
    with pytest.raises(ValueError, match="expected a frame of 1920 samples"):
        engine.step(np.ones(shape, np.float32))
