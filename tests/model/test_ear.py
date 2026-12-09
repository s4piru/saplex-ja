"""The streaming ear on a tiny random encoder (docs/spec/04-thinker-training.md, "Streaming ear"), on the CPU."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from saplex.cloud.japanese import audio_tokens  # noqa: E402
from saplex.model import ear  # noqa: E402

pytestmark = pytest.mark.torch
BINS, CHANNELS, WIDTH, HEADS, LAYERS, OUT = 16, 8, 32, 4, 2, 24
LOW = BINS // 8  # mel bins behind the three convolutions


class Encoder(nn.Module):
    """The parts of the thinker's audio encoder under their names, small and random."""

    def __init__(self):
        super().__init__()
        self.num_mel_bins = BINS
        self.conv2d1 = nn.Conv2d(1, CHANNELS, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(CHANNELS, CHANNELS, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(CHANNELS, CHANNELS, 3, 2, padding=1)
        self.conv_out = nn.Linear(CHANNELS * LOW, WIDTH, bias=False)
        self.positional_embedding = nn.Module()
        self.positional_embedding.register_buffer("positional_embedding", torch.randn(ear.PER, WIDTH))
        self.layers = nn.ModuleList(self.layer() for _ in range(LAYERS))
        self.ln_post, self.proj1, self.act, self.proj2 = (
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, OUT),
        )

    @staticmethod
    def layer():
        made = nn.Module()
        made.self_attn = nn.Module()
        made.self_attn.num_heads = HEADS
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(made.self_attn, name, nn.Linear(WIDTH, WIDTH))
        made.self_attn_layer_norm, made.final_layer_norm = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        made.fc1, made.fc2, made.activation_fn = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH), nn.GELU()
        return made


def offline(encoder, mel, chunk):
    """The offline encoder as transformers 5.12.1 computes it, for `mel` [bins, frames] of whole chunks of
    `chunk` mel frames that are one block: the convolutions over each chunk, the place in the chunk, every
    position reading all others."""
    x = torch.stack(mel.split(chunk, dim=1))[:, None]
    for conv in (encoder.conv2d1, encoder.conv2d2, encoder.conv2d3):
        x = F.gelu(conv(x))
    b, c, f, t = x.shape
    x = encoder.conv_out(x.permute(0, 3, 1, 2).reshape(b, t, c * f))
    x = (x + encoder.positional_embedding.positional_embedding[:t]).reshape(b * t, -1)
    for layer in encoder.layers:
        attention = layer.self_attn
        y = layer.self_attn_layer_norm(x)
        query, key, value = (
            proj(y).reshape(b * t, HEADS, -1).transpose(0, 1)
            for proj in (attention.q_proj, attention.k_proj, attention.v_proj)
        )
        weights = torch.softmax(query @ key.transpose(1, 2) * (WIDTH // HEADS) ** -0.5, -1)
        x = x + attention.out_proj((weights @ value).transpose(0, 1).reshape(b * t, -1))
        x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
    return encoder.proj2(encoder.act(encoder.proj1(encoder.ln_post(x))))


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return Encoder().eval().requires_grad_(False)


def mel_frames(frames, batch=1, seed=1):
    return torch.randn(batch, BINS, ear.MEL * frames, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_the_steps_give_what_all_steps_at_once_give(encoder, k):
    mel = mel_frames(k * (ear.BLOCK // k + 9), batch=2)  # longer than a block: the cache drops positions
    state = ear.empty(encoder, k, batch=2)
    steps = [ear.step(encoder, part, state, k).clone() for part in mel.split(ear.MEL * k, dim=2)]
    assert state["cache"].shape[-2] == ear.BLOCK - k and state["seen"].all()
    assert torch.allclose(torch.cat(steps, 1), ear.hear(encoder, mel, k), atol=1e-5)


def test_one_chunk_over_the_whole_input_is_the_offline_encoder(encoder):
    mel = mel_frames(ear.PER)  # the 104 mel frames of one chunk of 13 frames
    assert torch.allclose(ear.hear(encoder, mel, ear.PER)[0], offline(encoder, mel[0], ear.MEL * ear.PER), atol=1e-5)
    two = mel_frames(2 * ear.PER)  # of two such chunks, the first has not heard the second
    alone = ear.hear(encoder, two[..., :104], ear.PER)[0]
    assert torch.allclose(ear.hear(encoder, two, ear.PER)[0, : ear.PER], alone, atol=1e-5)
    assert (ear.hear(encoder, two, ear.PER)[0, :13] - offline(encoder, two[0], 104)[:13]).abs().max() > 1e-5


@pytest.mark.parametrize("k", [1, 2])
def test_no_later_chunk_reaches_an_earlier_frame(encoder, k):
    mel, cut = mel_frames(40), 23 // k * k  # frames before `cut` are whole chunks
    other = mel.clone()
    other[..., ear.MEL * cut :] = mel_frames(40, seed=2)[..., ear.MEL * cut :]
    first, second = ear.hear(encoder, mel, k)[0], ear.hear(encoder, other, k)[0]
    assert torch.equal(first[:cut], second[:cut])
    assert not torch.isclose(first[cut:], second[cut:], atol=1e-4).all(-1).any()  # every later frame moves


def test_a_frame_hears_the_rest_of_its_chunk():
    torch.manual_seed(0)
    encoder = Encoder().eval().requires_grad_(False)
    mel = mel_frames(8)
    other = mel.clone()
    other[..., -ear.MEL :] = mel_frames(
        1, seed=2
    )  # the mel frames of the frame 7, which the frame 6 shares a chunk with
    first, second = ear.hear(encoder, mel, 2)[0], ear.hear(encoder, other, 2)[0]
    assert torch.equal(first[:6], second[:6]) and (first[6] - second[6]).abs().max() > 1e-5
    assert torch.equal(ear.hear(encoder, mel, 1)[0, :7], ear.hear(encoder, other, 1)[0, :7])


@pytest.mark.parametrize("k", [1, 2, 13])
def test_the_front_end_gives_the_last_positions_of_the_104_mel_frames_of_d2(encoder, k):
    mel = mel_frames(20)
    for chunk in {0, 10 // k, 20 // k - 1}:  # the first chunk has silence before it
        end = ear.MEL * k * (chunk + 1)
        window = F.pad(mel[..., max(0, end - 104) : end], (max(0, 104 - end), 0))
        x = window[:, None]
        for conv in (encoder.conv2d1, encoder.conv2d2, encoder.conv2d3):
            x = F.gelu(conv(x))
        whole = encoder.conv_out(x.permute(0, 3, 1, 2).flatten(2)) + encoder.positional_embedding.positional_embedding
        found = ear.front(encoder, window[..., -ear.reach(k) :], k)
        assert x.shape[-1] == ear.PER and torch.allclose(found, whole[:, ear.PER - k :], atol=1e-6)


def test_a_layer_reads_its_chunk_and_what_fits_before_it_in_a_block():
    mask = ear.visible(8, 2)
    assert mask[5].tolist() == [True] * 6 + [False] * 2  # the chunk of the frames 4 and 5, and all before
    mask = ear.visible(120, 1)
    assert mask[110].nonzero().flatten().tolist() == list(range(7, 111))  # 104 with itself
    mask = ear.visible(120, 4)
    assert mask[110].nonzero().flatten().tolist() == list(range(8, 112))  # 100 before the chunk of 108 to 111


def test_the_target_of_a_frame_is_the_offline_position_at_or_before_it():
    assert ear.target(26).tolist() == [*range(25), 26]  # the frame 25 opens the third second
    for frames in (1, 12, 13, 25, 38, 375):
        assert ear.target(frames).max() < audio_tokens(ear.MEL * frames)  # of the offline encoder on the same mel
    mel = ear.MEL * np.arange(375)
    centres = 100 * (ear.target(375).numpy() // 13) + 8 * (ear.target(375).numpy() % 13)
    assert ((mel - centres == 0) | (mel - centres == 4)).all()


def test_the_stream_is_delayed_and_ends_with_a_whole_chunk():
    wave = np.ones(3000, np.float32)
    heard = ear.stream(wave)
    assert heard.dtype == np.float32 and len(heard) == 3 * ear.STEP
    assert not heard[: ear.LEAD].any() and heard[ear.LEAD : ear.LEAD + 3000].all() and not heard[3040:].any()
    assert (
        len(ear.stream(wave, 2)) == 4 * ear.STEP and len(ear.stream(np.ones(ear.STEP - ear.LEAD, np.float32))) == 1280
    )


def test_the_tower_hears_every_clip_alone(encoder):
    one, two = mel_frames(5, seed=3)[0], mel_frames(9, seed=4)[0]
    tower = ear.Tower(encoder)
    found = tower(torch.cat((one, two), 1), torch.tensor([40, 72]), return_dict=True).last_hidden_state
    assert tower.tokens(40) == 5 and found.shape == (14, OUT)
    assert torch.allclose(found[:5], ear.hear(encoder, one[None])[0], atol=1e-5)
    assert torch.allclose(found[5:], ear.hear(encoder, two[None])[0], atol=1e-5)
    with pytest.raises(ValueError, match="whole chunks"):
        ear.Tower(encoder, 2)(torch.cat((one, two), 1), torch.tensor([40, 72]))


def extractor(seed=0):
    """In the place of Whisper's extractor: its mel filters, random and of BINS bins."""
    filters = torch.rand(ear.FFT // 2 + 1, BINS, generator=torch.Generator().manual_seed(seed))
    return SimpleNamespace(mel_filters=filters.numpy())


def noise(samples, level, seed):
    return (level * torch.randn(samples, generator=torch.Generator().manual_seed(seed))).numpy()


def whisper(wave, filters):
    """The log-mel [bins, frames] of Whisper's extractor (transformers 5.12.1) for the clip `wave`: frames around
    their centre, the clip mirrored at its ends, and the floor at the largest value of the whole clip less 8."""
    window = torch.hann_window(ear.FFT)
    power = torch.stft(torch.from_numpy(wave), ear.FFT, ear.HOP, window=window, return_complex=True)[:, :-1].abs() ** 2
    log = (torch.from_numpy(filters).T @ power).clamp(min=1e-10).log10()
    return (torch.maximum(log, log.max() - 8) + 4) / 4


def test_no_later_sample_reaches_an_earlier_mel_frame_or_vector(encoder):
    quiet = np.concatenate([np.zeros(4000, np.float32), noise(44000, 1e-3, 1)])  # 3 s that begin with silence
    loud = quiet.copy()
    loud[32000:] *= 300  # the same first two seconds
    mel = ear.causal(extractor())([ear.stream(quiet), ear.stream(loud)], sampling_rate=16000, padding=True)
    first, second = mel["input_features"]
    assert mel["attention_mask"].sum(-1).tolist() == [304, 304] and first.shape == (BINS, 304)
    assert torch.equal(first[:, :200], second[:, :200]) and not torch.equal(first[:, 200:], second[:, 200:])
    assert first[:, :16].eq(-1.5).all()  # silence before any sound stays silence: no floor from behind it
    heard = ear.hear(encoder, mel["input_features"])
    assert torch.equal(heard[0, :25], heard[1, :25]) and not torch.isclose(heard[0, 25:], heard[1, 25:]).all()
    theirs = [whisper(ear.stream(one), extractor().mel_filters) for one in (quiet, loud)]  # the extractor's does
    assert not torch.isclose(theirs[0][:, :200], theirs[1][:, :200], atol=1e-3).all(0)[:25].any()


def test_the_mel_of_a_stream_is_that_of_the_extractor_but_for_the_floor():
    wave = np.concatenate([noise(400, 1.0, 2), noise(20000, 1e-6, 3), np.zeros(8000, np.float32)])  # loudest first
    found = ear.causal(extractor())([ear.stream(wave)])["input_features"][0]
    theirs = whisper(ear.stream(wave), extractor().mel_filters)  # mirrored where the stream has silence before it
    assert found.shape == theirs.shape and torch.allclose(found[:, 2:], theirs[:, 2:], atol=1e-4)
    assert found[:, -8:].min() > -1.5 and found[:, -8:].min() == found[:, -8:].max()  # the floor of the loud start
    late = np.concatenate([np.zeros(8000, np.float32), noise(400, 1.0, 2)])  # the extractor knows it at the start
    found, theirs = (
        ear.causal(extractor())([ear.stream(late)])["input_features"][0],
        whisper(ear.stream(late), extractor().mel_filters),
    )
    assert found[:, 2:40].eq(-1.5).all() and theirs[:, 2:40].min() > -1.0


def test_the_mel_of_the_steps_is_that_of_the_clip_and_of_a_clip_in_a_batch():
    waves = [noise(3000, 0.1, 4) * np.linspace(0.01, 1, 3000, dtype=np.float32), noise(9000, 0.5, 5)]
    made = ear.causal(extractor())
    both = made([ear.stream(wave) for wave in waves])
    assert both["attention_mask"].sum(-1).tolist() == [24, 64] and both["input_features"].shape == (2, BINS, 64)
    filters, alone = torch.from_numpy(extractor().mel_filters), made([ear.stream(waves[0])])["input_features"][0]
    assert torch.allclose(both["input_features"][0, :, :24], alone, atol=1e-6)
    samples = F.pad(torch.from_numpy(waves[0]), (0, 3 * ear.STEP - 3000))  # as the engine gets them: no delay
    tail, peak, steps = torch.zeros(1, ear.FFT - ear.HOP), torch.full((1,), -torch.inf), []
    for step in samples.split(ear.STEP):
        window = torch.cat((tail, step[None]), 1)
        tail = window[:, -tail.shape[1] :]
        steps.append(ear.mel(filters, window, peak))
    assert torch.allclose(torch.cat(steps, 2)[0], alone, atol=1e-6) and peak.item() == pytest.approx(
        4 * alone.max() - 4
    )


def test_one_chunk_is_the_encoder_of_transformers():
    """The same layers under the library's own forward pass, which takes a chunk of 104 mel frames when it is
    given the chunk, its positions and its block."""
    pytest.importorskip("transformers")
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    torch.manual_seed(0)
    config = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=BINS,
        encoder_layers=LAYERS,
        encoder_attention_heads=HEADS,
        encoder_ffn_dim=64,
        d_model=WIDTH,
        output_dim=OUT,
        downsample_hidden_size=CHANNELS,
        n_window=50,
        n_window_infer=800,
    )
    encoder = Qwen3OmniMoeAudioEncoder(config).eval()
    mel = mel_frames(ear.PER)
    theirs = encoder(
        padded_feature=mel,
        chunk_lengths=torch.tensor([104]),
        valid_indices=torch.arange(ear.PER),
        cu_seqlens=torch.tensor([0, ear.PER]),
    ).last_hidden_state
    with torch.no_grad():
        assert torch.allclose(ear.hear(encoder, mel, ear.PER)[0], theirs, atol=1e-5)
