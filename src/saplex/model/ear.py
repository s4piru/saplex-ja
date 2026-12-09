"""The streaming ear: a student of the thinker's own audio encoder that hears the stream frame by frame
(docs/spec/04-thinker-training.md, "Streaming ear"; D2, arXiv:2610.17124, Stage I and appendix B.1).

The offline encoder cuts the mel frames (100 a second) into chunks of 100, turns each chunk into 13 positions with
three convolutions of stride 2, adds the position inside the chunk and lets every position read its whole block of
104 positions, later ones too. The student is the same layers, from the same weights, read another way. A chunk is
k frames of the stream (80 ms each, 8 mel frames). At a step the convolutions run over the latest mel frames and
their last k positions are kept, with the positions 13 - k to 12 added: these are the last k positions of the 104
mel frames that D2 convolves, and as they depend on the last 8 k + 8 of them alone, only those are convolved (all
104 for k = 13, the largest chunk). Every
layer then reads the k positions and at most 104 - k before them: both ways inside a chunk, never a later chunk.

`hear` is every step of a clip at once, for training and for measures; `step` is one step on a state of a fixed
size, for the engine. They give the same vectors, in the width that the thinker reads (its own projection is the
end of the encoder). `mel` makes the mel frames of a stream, step by step or of whole clips (`causal`): no later
sample is in a mel frame.

What the frame of step t has heard, for k = 1, in samples at 16 kHz of which the step brings 1280 t to
1280 t + 1279: the stream is delayed by LEAD samples (2.5 ms), so that the last mel frame of the step ends with
the last sample of the step. The convolutions of the frame read the samples 1280 t - 1360 to 1280 t + 1279
(165 ms, centred 2.5 ms before the step), the layers the 103 frames before it (8.3 s back), and nothing behind
the step: no look-ahead. The frame of the Mimi ear at the same step ends with the same sample. With k frames in
a chunk the first frame of a chunk waits for the last one: 80 (k - 1) ms more.

Needs torch.
"""

import functools
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MEL = 8  # mel frames of one frame of the stream: the convolutions take 8 mel frames to one position
BLOCK = 104  # positions that a layer reads at most: the block of the offline encoder, 8 chunks of 13
CHUNK, PER = 100, 13  # mel frames of a chunk of the offline encoder, and its positions
STEP, LEAD = 1280, 40  # samples at 16 kHz of one frame of the stream, and those the stream is delayed by
FFT, HOP, FLOOR = 400, 160, 8.0  # samples of a mel frame and from one to the next; the floor under the largest log


def stream(wave, k=1):
    """The clip `wave` (mono, 16 kHz) as the student hears it: behind LEAD samples of silence, with silence up to
    whole chunks of k frames. Its mel frames are 8 k for every chunk."""
    rest = -(LEAD + len(wave)) % (STEP * k)
    return np.concatenate([np.zeros(LEAD, np.float32), wave, np.zeros(rest, np.float32)]).astype(np.float32)


def mel(filters, samples, peak):
    """The log-mel frames [B, bins, frames] of `samples` [B, FFT - HOP + HOP * frames], the first FFT - HOP of them
    before the first frame, with the mel `filters` [FFT // 2 + 1, bins] of Whisper's extractor: its numbers but for
    the floor. The extractor lifts every value to the largest one of the whole clip less FLOOR, which a stream does
    not know yet; here it is the largest one up to the mel frame, held in `peak` [B] from call to call (changed in
    place; -inf before a stream)."""
    spectrum = torch.fft.rfft(samples.unfold(-1, FFT, HOP) * torch.hann_window(FFT, device=samples.device))
    log = (spectrum.abs() ** 2 @ filters).clamp(min=1e-10).log10()  # [B, frames, bins]
    top = torch.maximum(log.amax(-1).cummax(-1).values, peak[:, None])
    peak.copy_(top[:, -1])
    return ((torch.maximum(log, top[..., None] - FLOOR) + 4) / 4).transpose(1, 2)


TAPS, KEEP = 97, 48  # taps of the low-pass of `down` at 48 kHz, and the samples at 24 kHz before a call it reads
DELAY = 16  # samples at 16 kHz (1 ms) that `down` delays the audio by: (TAPS - 1) / 2 at 48 kHz


@functools.cache
def _lowpass(device, dtype):
    """The two phases [2, 1, KEEP + 2] of a Kaiser-windowed sinc at 48 kHz (cut at 8 kHz, beta 6.8) as `conv1d`
    weights on the 24 kHz samples, three apart: output 2 p reads the even taps, 2 p + 1 the odd ones. Kept for each
    device, so that a step in a CUDA graph copies nothing to the GPU."""
    n = np.arange(TAPS)
    taps = np.sinc((n - KEEP) / 3) * np.kaiser(TAPS, 6.8)
    taps *= 2 / taps.sum()  # x 2: one sample in two of the 48 kHz signal is zero
    weights = np.zeros((2, 1, KEEP + 2))
    weights[0, 0, KEEP - n[::2] // 2] = taps[::2]
    weights[1, 0, KEEP + 1 - n[1::2] // 2] = taps[1::2]
    return torch.from_numpy(weights).to(device, dtype)


def down(samples, history):
    """`samples` [B, 3 n] at 24 kHz as [B, 2 n] at 16 kHz, delayed by DELAY (a frame: 1920 in, 1280 out), with a
    causal polyphase FIR. `history` [B, KEEP] holds the last samples before `samples` (zeros before a stream) and
    is changed in place to the last ones of `samples`: called frame by frame it gives what a whole clip gives, and
    its sizes stay fixed, so a CUDA graph can hold it."""
    if samples.shape[-1] % 3:
        raise ValueError(f"{samples.shape[-1]} samples at 24 kHz are not whole thirds of a millisecond")
    window = torch.cat((history, samples), 1)
    found = F.conv1d(window[:, None], _lowpass(samples.device, samples.dtype), stride=3)  # [B, 2, n]
    history.copy_(window[:, -KEEP:])
    return found.transpose(1, 2).reshape(len(samples), -1)


def causal(extractor):
    """In the place of Whisper's `extractor` for a student, called as it is on clips of `stream`: the mel frames
    of `mel` and which of them are a clip's, each clip as if it were alone. Before the stream is silence, where
    the extractor mirrors the clip (in its first two mel frames)."""
    filters = torch.from_numpy(extractor.mel_filters).float()

    def extract(waves, device="cpu", **_):
        lengths = torch.tensor([len(wave) // HOP for wave in waves])
        clips = [torch.as_tensor(wave, dtype=torch.float32) for wave in waves]
        samples = F.pad(nn.utils.rnn.pad_sequence(clips, batch_first=True).to(device), (FFT // 2, FFT // 2 - HOP))
        found = mel(filters.to(device), samples, torch.full((len(waves),), -torch.inf, device=device))
        return {"input_features": found, "attention_mask": (torch.arange(found.shape[2]) < lengths[:, None]).int()}

    return extract


def target(frames):
    """For each of `frames` frames of the student, the position of the offline encoder on the same mel frames that
    it is taught: the last one whose centre is not behind the frame's (the same mel frame in an even second, 40 ms
    earlier in an odd one, whose position 12 no frame is taught)."""
    mel = MEL * torch.arange(frames)
    return PER * (mel // CHUNK) + mel % CHUNK // MEL


def reach(k) -> int:
    """The mel frames that the convolutions read for a chunk of k frames."""
    if not 1 <= k <= PER:
        raise ValueError(f"a chunk of {k} frames: 1 to {PER}")
    return min(BLOCK, MEL * k + MEL)


def front(encoder, windows, k):
    """The last k positions [N, k, width] of the convolutions over each of `windows` [N, bins, reach(k)], with
    their place in a chunk of the offline encoder added."""
    x = windows[:, None]
    for conv in (encoder.conv2d1, encoder.conv2d2, encoder.conv2d3):
        x = F.gelu(conv(x))
    x = encoder.conv_out(x[..., -k:].permute(0, 3, 1, 2).flatten(2))
    return x + encoder.positional_embedding.positional_embedding[PER - k : PER].to(x.dtype)


def block(layer, x, mask, cache=None):
    """One layer of the encoder over the positions `x` [B, T, width]. `mask` says which keys a position reads;
    `cache` holds the keys and the values of the positions before `x`. Returns the output, and the keys and the
    values of all of them."""
    attention = layer.self_attn
    y = layer.self_attn_layer_norm(x)
    query, key, value = (
        proj(y).unflatten(-1, (attention.num_heads, -1)).transpose(1, 2)
        for proj in (attention.q_proj, attention.k_proj, attention.v_proj)
    )
    if cache is not None:
        key, value = torch.cat((cache[0], key), 2), torch.cat((cache[1], value), 2)
    mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    x = x + attention.out_proj(mixed.transpose(1, 2).flatten(2))
    return x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))), (key, value)


def head(encoder, x):
    """The end of the encoder: its last norm and its projection into the thinker."""
    return encoder.proj2(encoder.act(encoder.proj1(encoder.ln_post(x))))


def visible(frames, k, device=None):
    """[frames, frames]: whether the position of a row reads that of a column: those of its own chunk of k and at
    most BLOCK - k before the chunk."""
    at = torch.arange(frames, device=device)
    first = (at // k * k)[:, None]
    return (at >= first - (BLOCK - k)) & (at < first + k)


def hear(encoder, mel, k=1):
    """The vectors [B, T, out] of the student for the mel frames `mel` [B, bins, 8 T], T whole chunks of k: all
    steps at once. A clip that is padded behind its end gets the vectors of the clip alone up to its end, if it
    ends with a chunk."""
    if mel.shape[2] % (MEL * k):
        raise ValueError(f"{mel.shape[2]} mel frames are not whole chunks of {MEL * k}")
    windows = F.pad(mel, (reach(k) - MEL * k, 0)).unfold(2, reach(k), MEL * k)  # [B, bins, chunks, reach]
    x = front(encoder, windows.transpose(1, 2).flatten(0, 1), k).unflatten(0, (len(mel), -1)).flatten(1, 2)
    mask = visible(x.shape[1], k, x.device)
    for layer in encoder.layers:
        x, _ = block(layer, x, mask)
    return head(encoder, x)


def empty(encoder, k=1, batch=1):
    """What `step` keeps between two steps, before the first one: the last mel frames, of every layer the keys
    and the values of the last BLOCK - k positions, and which of these positions there have been."""
    attention, weight = encoder.layers[0].self_attn, encoder.conv_out.weight
    size = (len(encoder.layers), 2, batch, attention.num_heads, BLOCK - k, weight.shape[0] // attention.num_heads)
    return {
        "mel": weight.new_zeros(batch, encoder.num_mel_bins, reach(k) - MEL * k),
        "cache": weight.new_zeros(size),
        "seen": torch.zeros(BLOCK - k, dtype=torch.bool, device=weight.device),
    }


def step(encoder, mel, state, k=1):
    """The vectors [B, k, out] of the chunk whose mel frames `mel` [B, bins, 8 k] are, behind the steps that
    `state` (see `empty`) has seen; `state` is changed in place and keeps its sizes, so a CUDA graph can hold the
    step."""
    window = torch.cat((state["mel"], mel), 2)
    x = front(encoder, window, k)
    mask = torch.cat((state["seen"], state["seen"].new_ones(k)))
    for layer, cache in zip(encoder.layers, state["cache"], strict=True):
        x, kept = block(layer, x, mask[None], cache)
        cache.copy_(torch.stack(kept)[..., k:, :])
    state["mel"].copy_(window[..., MEL * k :])
    state["seen"].copy_(mask[k:])
    return head(encoder, x)


class Tower(nn.Module):
    """The student in the place of the thinker's `audio_tower`: called as the thinker calls its encoder, with the
    mel frames of all clips in a row, each clip as `stream` gives it. `tokens` are the vectors of a clip, one
    for 8 mel frames, which `saplex.cloud.japanese.features` asks for."""

    def __init__(self, encoder, k=1):
        super().__init__()
        self.encoder, self.k = encoder, k

    def tokens(self, frames) -> int:
        return frames // MEL

    def forward(self, input_features, feature_lens, **_):
        lengths = feature_lens.tolist()
        if any(length % (MEL * self.k) for length in lengths):
            raise ValueError(f"clips of {lengths} mel frames are not whole chunks of {MEL * self.k}")
        clips = [clip.T for clip in input_features.split(lengths, dim=1)]
        mel = nn.utils.rnn.pad_sequence(clips, batch_first=True).transpose(1, 2)
        with torch.autocast(mel.device.type, dtype=torch.bfloat16, enabled=mel.is_cuda):
            heard = hear(self.encoder, mel, self.k)
        kept = [row[: length // MEL] for row, length in zip(heard, lengths, strict=True)]
        return SimpleNamespace(last_hidden_state=torch.cat(kept).to(input_features.dtype))
