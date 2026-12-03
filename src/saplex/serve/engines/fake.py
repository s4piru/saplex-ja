"""The fake engine: a deterministic stand-in for a model, so that the serving stack runs without a GPU."""

import numpy as np

from saplex.serve.engines.base import StepOut

SAMPLE_RATE = 24_000  # Hz
THRESHOLD = 1 / 32  # peak level a frame must exceed to be answered, about -30 dBFS
TONE_HZ = 440
TONE_AMPLITUDE = 1 / 8  # about -18 dBFS


class FakeEngine:
    """Echoes a tone: a frame whose peak level is above THRESHOLD is answered with a sine, any other with silence.

    The sine runs on the sample clock of the conversation, so it continues in phase from one frame to the next
    (and is back at phase zero every five frames). That clock is the only state, and `start` creates it.
    """

    name = "fake"
    frame_samples = 1920

    def open(self) -> None:
        """Nothing to load."""

    def start(self, seed: int) -> None:
        """Nothing is random, so the seed is not used."""
        self._clock = 0  # samples since the start of the conversation

    def step(self, pcm: np.ndarray) -> StepOut:
        n = self.frame_samples
        if pcm.shape != (n,):
            raise ValueError(f"expected a frame of {n} samples, got an array of shape {pcm.shape}")
        t = np.arange(self._clock, self._clock + n) / SAMPLE_RATE
        self._clock += n
        loud = np.abs(pcm).max() > THRESHOLD
        out = TONE_AMPLITUDE * np.sin(2 * np.pi * TONE_HZ * t) if loud else np.zeros(n)
        return StepOut(pcm=out.astype(np.float32), token=None, kind="none")

    def close(self) -> None:
        """Nothing to release."""
