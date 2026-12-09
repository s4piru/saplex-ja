"""The streaming ear of the paper engine against what training hears (docs/spec/07-serving.md, "The streaming
ear"), on a tiny student, on the CPU: the same record through `saplex.serve.engines.paper_step.Hearing`, frame by
frame, and through the record loader and the loss of the trainer."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
from test_thinker_ear import student  # noqa: E402

from saplex.model import ear, lora  # noqa: E402
from saplex.serve.engines import paper_step  # noqa: E402
from saplex.train import duplex_data, thinker_loss  # noqa: E402

pytestmark = pytest.mark.torch
FRAME = 1920
FRAMES = ear.BLOCK + 30  # longer than what a layer reads: the caches drop frames
# What a value of a vector (0.18 in the mean here) may differ by. Training and the engine do the same operations
# on the same numbers, a clip at once or a frame at a time, so they differ by the rounding of float32 alone: at
# most 3e-7 over six records. A stream that is one sample late at 24 kHz differs by 2e-5 or more.
CLOSE = 1e-6


def trained():
    """A thinker with the streaming ear whose LoRA a stage has moved."""
    model = student().eval()
    with torch.no_grad():
        for name, parameter in model.ear.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.05)
    return model


def record(monkeypatch, seed, frames=FRAMES):
    """A record with `frames` frames of the user on channel 0 of its audio, which soundfile reads from its bytes;
    the level rises in steps, so the floor of the mel frames moves on."""
    chance = np.random.default_rng(seed)
    level = np.repeat(np.geomspace(1e-3, 0.3, 10), -(-FRAME * frames // 10))[: FRAME * frames]
    both = (level[:, None] * chance.standard_normal((FRAME * frames, 2))).astype(np.float32)
    read = lambda blob, dtype, always_2d: (both, 24000)  # noqa: E731
    info = lambda blob: SimpleNamespace(samplerate=24000, frames=len(both))  # noqa: E731
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read, info=info))
    return {"audio": b"flac", "user_codes": np.zeros((frames, 8), int), "meta": SimpleNamespace(id="one")}, both[:, 0]


def taught(model, one):
    """What training gives the thinker for the user of the record `one`: the loader's wave through the loss."""
    wave = duplex_data.user_wave(one)
    return thinker_loss.user(model, {"audio": np.ones((1, len(one["user_codes"])), bool), "wave": [wave]})[0]


def served(model):
    """The ear of the engine for `model`: a copy of its ear with every LoRA in the weights."""
    folded = copy.deepcopy(model.ear)
    lora.merge(folded)
    return paper_step.Hearing(folded, model.filters, mimi="theirs")


def stream(heard, channel):
    """The vectors [frames, hidden] of the frames of `channel` (24 kHz), one step after another."""
    frames = np.ascontiguousarray(channel).reshape(-1, FRAME)
    return torch.cat([heard.encode(frame).clone() for frame in frames], 1)[0]


def test_the_steps_of_the_engines_ear_give_what_training_hears_of_the_record(monkeypatch):
    model = trained()
    one, channel = record(monkeypatch, 1)
    wanted, heard = taught(model, one), served(model)
    found = stream(heard, channel)
    assert found.shape == wanted.shape == (FRAMES, 16) and wanted.abs().mean() > 0.1
    assert torch.allclose(found, wanted, atol=CLOSE)
    # The tolerance tells a stream that is one sample late or early from the one that training hears.
    for other in (np.concatenate((np.zeros(1, np.float32), channel[:-1])), np.concatenate((channel[1:], channel[:1]))):
        assert (stream(served(model), other) - wanted).abs().max() > 10 * CLOSE
    assert heard.mimi == "theirs"  # what the authors' warm-up asks of the encoder


def test_a_reset_leaves_nothing_of_the_conversation_before(monkeypatch):
    model = trained()
    other = record(monkeypatch, 2, 40)[1]
    one, channel = record(monkeypatch, 3)
    wanted, heard = taught(model, one), served(model)
    empty = {name: part.clone() for name, part in heard.kept.items()}
    assert empty.pop("peak").tolist() == [-torch.inf] and not any(part.any() for part in empty.values())
    stream(heard, other)
    assert heard.kept["seen"].sum() == 40 and heard.kept["peak"] > -torch.inf
    assert all(heard.kept[name].any() for name in empty)  # samples, mel frames, keys and values of the user
    carried = stream(copy.deepcopy(heard), channel)
    assert (carried - wanted).abs().max() > 1000 * CLOSE  # without a reset the next conversation hears the last
    heard.reset()
    assert heard.kept["peak"].tolist() == [-torch.inf] and all(
        torch.equal(heard.kept[name], empty[name]) for name in empty
    )
    assert torch.allclose(stream(heard, channel), wanted, atol=CLOSE)


def test_a_reset_steps_once_on_silence_for_what_a_graph_holds_of_the_last_frame(monkeypatch):
    heard = served(trained())
    given, step = [], heard._step  # a CUDA graph keeps its own copy of the frame it was called with
    heard._step = lambda frame: given.append(frame.clone()) or step(frame)
    empty = {name: part.clone() for name, part in heard.kept.items()}
    stream(heard, record(monkeypatch, 2, 40)[1])
    assert len(given) == 40 and given[-1].abs().max() > 0.1
    heard.reset()
    assert len(given) == 41 and given[-1].shape == (1, FRAME) and not given[-1].any()
    assert all(torch.equal(heard.kept[name], part) for name, part in empty.items())  # and the step left nothing
    fresh = served(trained())
    fresh.reset()  # the same for an ear that has heard nothing
    assert all(torch.equal(fresh.kept[name], part) for name, part in empty.items())


def test_the_ear_keeps_as_much_after_ten_minutes_as_after_nine_seconds(monkeypatch):
    model = trained()
    heard = served(model)
    one, channel = record(monkeypatch, 4, 7500)
    sizes = {name: part.shape for name, part in heard.kept.items()}
    found = stream(heard, channel)
    assert {name: part.shape for name, part in heard.kept.items()} == sizes
    assert sum(part.numel() for part in heard.kept.values()) < 2 * sum(p.numel() for p in model.ear.layers.parameters())
    # No drift: the last minute is as close to all steps at once as the first.
    wanted = taught(model, one)
    assert torch.allclose(found[:750], wanted[:750], atol=CLOSE) and torch.allclose(
        found[-750:], wanted[-750:], atol=CLOSE
    )
    assert (found[-750:] - wanted[-750:]).abs().mean() < 1.5 * (found[:750] - wanted[:750]).abs().mean()
