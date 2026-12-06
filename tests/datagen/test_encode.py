import numpy as np
import pytest

from saplex.datagen.encode import CHUNK, RATE, SAMPLES, encode, tone


def fake(calls):
    """In the place of the codec: the code of a frame is the mean of its samples times 1000, in all 8 codebooks."""

    def step(pcm):
        calls.append(pcm.shape)
        frames = pcm.reshape(2, -1, SAMPLES).mean(axis=2)
        return np.repeat(np.rint(1000 * frames)[:, None, :], 8, axis=1)

    return step


def test_encode_gives_each_channel_its_codes_in_calls_of_ten_seconds():
    frames, calls = 2 * CHUNK + 30, []
    user = np.repeat(np.arange(frames) / 1000, SAMPLES).astype(np.float32)
    agent = np.full(frames * SAMPLES, 0.5, np.float32)
    ours, theirs = encode(fake(calls), user, agent)
    assert calls == [(2, CHUNK * SAMPLES)] * 3  # the last one filled up with silence
    assert ours.shape == theirs.shape == (frames, 8) and ours.dtype == theirs.dtype == np.int16
    assert ours[:, 0].tolist() == list(range(frames)) and np.all(theirs == 500)
    with pytest.raises(ValueError, match="not the same whole frames"):
        encode(fake([]), user, agent[:-SAMPLES])
    with pytest.raises(ValueError, match="not the same whole frames"):
        encode(fake([]), user[:-1], agent[:-1])
    with pytest.raises(ValueError, match=r"codes of shape \(2, 8, 3\) for 375 frames"):
        encode(lambda pcm: np.zeros((2, 8, 1)), user, agent)


def test_the_tone_is_on_the_user_channel_and_changes():
    user, agent = tone()
    assert len(user) == len(agent) == 4 * RATE and len(user) % SAMPLES == 0 and not agent.any()
    assert user.dtype == np.float32 and 0.29 < np.abs(user).max() <= 0.3
    crossings = [np.sum(np.diff(np.sign(user[at : at + 4800])) != 0) for at in range(0, len(user), 4800)]
    assert crossings == sorted(crossings) and len(set(crossings)) == 20  # twenty notes, each higher than the last


@pytest.mark.torch
def test_encode_many_gives_each_wave_the_codes_of_its_own_stream():
    pytest.importorskip("torch")
    from contextlib import contextmanager

    from saplex.datagen.encode import encode_many

    class Mimi:
        streams = []

        @contextmanager
        def streaming(self, count):
            self.streams.append(count)
            yield

        def encode(self, pcm):  # a frame's codes: its first sample, in every codebook
            assert pcm.shape == (self.streams[-1], 1, CHUNK * SAMPLES)
            return pcm[:, 0, ::SAMPLES, None].expand(-1, -1, 8).transpose(1, 2).round().long()

    waves = [np.repeat(np.arange(frames, dtype=np.float32) + first, SAMPLES) for frames, first in ((130, 0), (3, 500))]
    first, second = encode_many(Mimi(), waves, "cpu")
    assert Mimi.streams == [2] and first.dtype == np.int16 and first.shape == (130, 8) and second.shape == (3, 8)
    assert first[:, 0].tolist() == list(range(130)) and second[:, 7].tolist() == [500, 501, 502]
    with pytest.raises(ValueError, match="whole frames"):
        encode_many(Mimi(), [waves[0][:-1]], "cpu")
