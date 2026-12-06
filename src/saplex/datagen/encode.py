"""The Mimi codes of the two channels of a timeline (docs/spec/03-data-pipeline.md, "Records")."""

from contextlib import contextmanager

import numpy as np

REPO = "kyutai/moshiko-pytorch-bf16"  # the repository of the codec on the model volume
FILE = "tokenizer-e351c8d8-checkpoint125.safetensors"
RATE = 24000  # Hz
SAMPLES = 1920  # of one frame
CODEBOOKS = 8
CHUNK = 125  # frames of one call of the codec: 10 s


@contextmanager
def streaming(path, device):
    """Mimi from the file `path` on `device`, as a function for `encode`: float32 [2, samples] in, the codes
    [2, 8, frames] out, with the state of the stream kept from one call to the next. A stream of two: the user's
    channel and the agent's."""
    import torch
    from moshi.models import loaders

    mimi = loaders.get_mimi(str(path), device=device)
    mimi.set_num_codebooks(CODEBOOKS)

    def step(pcm):
        return mimi.encode(torch.from_numpy(pcm).to(device)[:, None]).cpu().numpy()

    with torch.no_grad(), mimi.streaming(2):
        yield step


def encode(step, user, agent) -> tuple[np.ndarray, np.ndarray]:
    """The codes of the two channels, int16 [T, 8] each, from a new stream `step` (see `streaming`). The channels
    hold the same whole number T of frames; the last call is filled up with silence, whose codes are dropped."""
    frames = len(user) // SAMPLES
    if len(user) != len(agent) or len(user) != frames * SAMPLES:
        raise ValueError(f"the channels have {len(user)} and {len(agent)} samples, not the same whole frames")
    calls = -(-frames // CHUNK)
    pcm = np.zeros((2, calls * CHUNK * SAMPLES), np.float32)  # every call has one shape: the codec asks for it
    pcm[:, : len(user)] = user, agent
    parts = [step(pcm[:, SAMPLES * CHUNK * at : SAMPLES * CHUNK * (at + 1)]) for at in range(calls)]
    codes = np.concatenate(parts, axis=2).astype(np.int16)
    if codes.shape != (2, CODEBOOKS, calls * CHUNK):
        raise ValueError(f"the codec returned codes of shape {codes.shape} for {calls * CHUNK} frames")
    return codes[0, :, :frames].T, codes[1, :, :frames].T


def encode_many(mimi, waves, device) -> list[np.ndarray]:
    """The codes int16 [T, 8] of each of `waves` (float32, whole frames), each in a stream of its own: `mimi` is the
    codec with CODEBOOKS codebooks on `device`. A shorter wave is filled up with silence, whose codes are dropped."""
    import torch

    frames = [len(wave) // SAMPLES for wave in waves]
    if any(len(wave) != count * SAMPLES for wave, count in zip(waves, frames, strict=True)):
        raise ValueError("a wave does not have whole frames")
    calls = -(-max(frames) // CHUNK)
    pcm = np.zeros((len(waves), calls * CHUNK * SAMPLES), np.float32)
    for row, wave in enumerate(waves):
        pcm[row, : len(wave)] = wave
    with torch.no_grad(), mimi.streaming(len(waves)):
        parts = [
            mimi.encode(torch.from_numpy(pcm[:, SAMPLES * CHUNK * at : SAMPLES * CHUNK * (at + 1)]).to(device)[:, None])
            for at in range(calls)
        ]
    codes = torch.cat(parts, dim=2).cpu().numpy().astype(np.int16)
    return [codes[row, :, :count].T for row, count in enumerate(frames)]


def tone(seconds=4.0) -> tuple[np.ndarray, np.ndarray]:
    """The signal of the tone test (`saplex.datagen.shards`): on the user's channel a note that rises every
    0.2 s, on the agent's channel nothing."""
    time = np.arange(round(seconds * RATE)) / RATE
    pitch = 220.0 * 2.0 ** (np.floor(time / 0.2) / 4.0)
    return (0.3 * np.sin(2 * np.pi * pitch * time)).astype(np.float32), np.zeros(len(time), np.float32)
