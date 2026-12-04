"""Tests of the LLM-jp-Moshi engine (docs/spec/07-serving.md, "Engine interface").

The tests marked `moshi` run the adapter on the code of the `moshi` package with stand-ins for the weights: a small
language model and a codec with random values, on the CPU. They need the extra `moshi` (README, "Quick start");
`make check` leaves them out. Deterministic, no network, no GPU.
"""

import inspect
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines.base import Engine
from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine

FRAME = 1920
ROOT = Path("/models/llm-jp-moshi-v1")  # nothing is read from it: the loaders are stand-ins
SEED = 2  # with it the model of the stand-ins writes both tokens that are no text
FRAMES = 24


def test_the_adapter_imports_without_torch_and_moshi():
    code = (
        "import sys, saplex.serve.engines.llm_jp_moshi; print({'torch', 'moshi', 'sentencepiece'} & set(sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout == "set()\n"


def test_the_engine_has_every_member_of_the_protocol():
    assert (LlmJpMoshiEngine.name, LlmJpMoshiEngine.frame_samples) == ("llm-jp-moshi-v1", FRAME)
    for name in ("open", "start", "step", "close"):
        ours = inspect.signature(getattr(LlmJpMoshiEngine, name))
        assert ours == inspect.signature(getattr(Engine, name), eval_str=True)


@pytest.mark.parametrize("shape", [(FRAME - 1,), (FRAME + 1,), (3200,), (0,), (), (1, FRAME), (FRAME, 1)])
def test_step_rejects_a_wrong_frame_size(shape):
    with pytest.raises(ValueError, match="expected a frame of 1920 samples"):
        LlmJpMoshiEngine(ROOT).step(np.ones(shape, np.float32))


def speech(frames=FRAMES, seed=0):
    """Frames of noise in the place of user audio."""
    return list(np.random.default_rng(seed).uniform(-0.5, 0.5, (frames, FRAME)).astype(np.float32))


@pytest.fixture
def stand_ins(monkeypatch):
    """The loaders of `moshi` and the tokenizer replaced; returns `build`, which makes the models again.

    The language model has the streams, delays and code books of LLM-jp-Moshi-v1 with two small layers and 32 text
    tokens, so that the tokens 0 and 3 come up often. Its values and those of the codec are random but the same in
    every build, and the piece of text token 5 is `▁5`.
    """
    sentencepiece = pytest.importorskip("sentencepiece")
    torch = pytest.importorskip("torch")
    loaders = pytest.importorskip("moshi.models.loaders")
    small = dict(dim=64, num_heads=4, num_layers=2, context=16, text_card=32)
    small |= dict(depformer_dim=32, depformer_num_heads=4, depformer_num_layers=2, depformer_dim_feedforward=132)
    get_mimi, get_moshi_lm = loaders.get_mimi, loaders.get_moshi_lm
    asked = []

    def build():
        torch.manual_seed(1)
        mimi = get_mimi(None)
        for name, buffer in mimi.named_buffers():
            if name.endswith("embedding_sum"):  # a code book: all zero in a codec without weights
                buffer.normal_(std=0.01)  # about the size of what the encoder gives, so that the codes follow the audio
        return mimi, get_moshi_lm(None, lm_kwargs=loaders._lm_kwargs | small, dtype=torch.float32)

    def model(index):
        def load(path, device):
            asked.append((path, device))
            return build()[index]

        return load

    class Pieces:
        def __init__(self, path):
            asked.append(path)

        def id_to_piece(self, token):
            return f"▁{token}"

    monkeypatch.setattr(loaders, "get_mimi", model(0))
    monkeypatch.setattr(loaders, "get_moshi_lm", model(1))
    monkeypatch.setattr(sentencepiece, "SentencePieceProcessor", Pieces)
    build.asked = asked
    return build


@pytest.fixture
def engine(stand_ins):
    engine = LlmJpMoshiEngine(ROOT, device="cpu")
    engine.open()
    yield engine
    engine.close()


def converse(engine, frames, seed=SEED):
    engine.start(seed)
    return [engine.step(frame) for frame in frames]


def run_inference(build, frames):
    """The text token and the audio of every frame as the loop of `moshi.run_inference` gives them.

    That loop steps the first frame twice: "Ensure that the first slice of codes is properly seen by the transformer
    as otherwise the first slice is replaced by the initial tokens."
    """
    import torch
    from moshi.models import LMGen

    mimi, lm = build()
    gen = LMGen(lm)
    torch.manual_seed(SEED)
    out = []
    with torch.no_grad(), mimi.streaming(1), gen.streaming(1):
        for frame in frames:
            codes = mimi.encode(torch.from_numpy(frame)[None, None])
            if not out:
                assert gen.step(codes) is None
            tokens = gen.step(codes)
            out.append((int(tokens[0, 0, 0]), mimi.decode(tokens[:, 1:])[0, 0].numpy()))
    return out


@pytest.mark.moshi
def test_open_loads_the_three_files_of_the_repository_with_the_direct_functions(engine, stand_ins):
    assert stand_ins.asked == [
        (ROOT / "tokenizer-e351c8d8-checkpoint125.safetensors", "cpu"),
        (ROOT / "model.safetensors", "cpu"),
        str(ROOT / "tokenizer_spm_32k_3.model"),
    ]
    assert "moshi.server" not in sys.modules


@pytest.mark.moshi
def test_open_runs_four_warm_up_frames(stand_ins):
    shapes = []

    class Counting(LlmJpMoshiEngine):
        def step(self, pcm):
            shapes.append(pcm.shape)
            return super().step(pcm)

    Counting(ROOT, device="cpu").open()
    assert shapes == [(FRAME,)] * 4


@pytest.mark.moshi
def test_every_step_returns_one_float32_frame_from_the_first_frame_on(engine):
    outs = converse(engine, speech())
    assert len(outs) == FRAMES
    assert all((out.pcm.dtype, out.pcm.shape) == (np.float32, (FRAME,)) for out in outs)
    assert all(np.isfinite(out.pcm).all() and out.pcm.any() for out in outs)


@pytest.mark.moshi
def test_a_conversation_is_the_one_of_run_inference_which_gives_the_first_frame_twice(engine, stand_ins):
    frames = speech()
    theirs = run_inference(stand_ins, frames)
    ours = converse(engine, frames)
    assert all(np.array_equal(out.pcm, pcm) for out, (_, pcm) in zip(ours, theirs, strict=True))
    # The text tokens 0 and 3 are no text: they are not shown.
    texts = [text for text, _ in theirs]
    assert [out.token for out in ours] == [None if text in (0, 3) else text for text in texts]
    assert [out.kind for out in ours] == ["none" if text in (0, 3) else "content" for text in texts]
    assert {0, 3} < set(texts)  # the conversation has both of them, and text
    # The model hears the first frame: with another one the conversation is another.
    other = converse(engine, [frames[1], *frames[1:]])
    assert not np.array_equal(other[1].pcm, ours[1].pcm)


@pytest.mark.moshi
@pytest.mark.parametrize("earlier", [0, 1])
def test_start_clears_all_state_so_two_conversations_give_identical_output(engine, stand_ins, earlier):
    frames = speech(seed=2)
    converse(engine, speech(FRAMES - 5 * earlier, seed=earlier), seed=earlier)
    later = converse(engine, frames)
    fresh = run_inference(stand_ins, frames)  # as on models that have never run
    assert all(np.array_equal(out.pcm, pcm) for out, (_, pcm) in zip(later, fresh, strict=True))


@pytest.mark.moshi
def test_the_seed_of_start_decides_what_is_sampled(engine):
    frames = speech()
    first = np.concatenate([out.pcm for out in converse(engine, frames)])
    assert np.array_equal(first, np.concatenate([out.pcm for out in converse(engine, frames)]))
    assert not np.array_equal(first, np.concatenate([out.pcm for out in converse(engine, frames, seed=SEED + 1)]))


@pytest.mark.moshi
def test_token_text_is_the_piece_with_a_space_for_the_word_mark(engine):
    assert engine.token_text(5) == " 5"


@pytest.mark.moshi
def test_close_frees_the_models(stand_ins):
    engine = LlmJpMoshiEngine(ROOT, device="cpu")
    engine.open()
    models = [weakref.ref(engine._gen.lm_model), weakref.ref(engine._mimi)]
    engine.close()
    assert [model() for model in models] == [None, None]
