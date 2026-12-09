"""`ear.down`, the causal 24 to 16 kHz filter in front of the streaming ear (docs/spec/04-thinker-training.md)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from saplex.model import ear  # noqa: E402

pytestmark = pytest.mark.torch

SECONDS = 2


def through(hz):
    """A sine of `hz` at 24 kHz through `down`, whole, and the same sine at 16 kHz behind DELAY samples."""
    wave = torch.from_numpy(np.sin(2 * np.pi * hz * np.arange(24000 * SECONDS) / 24000)).float()[None]
    found = ear.down(wave, torch.zeros(1, ear.KEEP))[0].double().numpy()
    late = np.sin(2 * np.pi * hz * (np.arange(16000 * SECONDS) - ear.DELAY) / 16000)
    return found[1600:], late[1600:]  # past the first 0.1 s, where the filter fills


def decibels(found):
    return 20 * np.log10(np.sqrt(2 * np.mean(found**2)))


def test_frame_by_frame_is_the_whole_clip():
    wave = torch.randn(2, 1920 * 5)
    whole = ear.down(wave, torch.zeros(2, ear.KEEP))
    history = torch.zeros(2, ear.KEEP)
    steps = [ear.down(frame, history) for frame in wave.split(1920, 1)]
    assert all(step.shape == (2, 1280) for step in steps) and whole.shape == (2, 6400)
    torch.testing.assert_close(torch.cat(steps, 1), whole)
    torch.testing.assert_close(history, wave[:, -ear.KEEP :])


def test_a_sine_of_1_khz_passes_whole_delayed_by_delay():
    found, late = through(1000)
    assert abs(decibels(found)) < 0.1
    assert np.abs(found - late).max() < 1e-3  # the same sine, DELAY samples late
    assert ear.DELAY / 16000 <= 0.002


def test_6_5_khz_passes_and_10_khz_is_stopped():
    assert abs(decibels(through(6500)[0])) < 1
    assert decibels(through(10000)[0]) < -60


def test_samples_must_be_whole_thirds():
    with pytest.raises(ValueError, match="thirds"):
        ear.down(torch.zeros(1, 1000), torch.zeros(1, ear.KEEP))
