"""The streaming ear on a tiny random encoder (docs/spec/04-thinker-training.md, "Streaming ear"), on the CPU."""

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
