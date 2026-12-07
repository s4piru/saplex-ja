"""Tests of the calls into Qwen3-TTS, with stand-ins for its two checkpoints: neither torch nor the package is
needed. The checkpoints themselves run in the jobs of scripts/tts_bakeoff.py."""

from types import SimpleNamespace

import numpy as np
import pytest

from saplex.datagen import tts


class Model:
    """In the place of a checkpoint: it notes the keywords of every call and returns `clips` at `rate` Hz."""

    def __init__(self, clips, rate=24000):
        self.clips, self.rate, self.calls = clips, rate, []

    def generate_voice_design(self, **keywords):
        self.calls.append(("design", keywords))
        return self.clips, self.rate

    def generate_voice_clone(self, **keywords):
        self.calls.append(("clone", keywords))
        return self.clips, self.rate

    def create_voice_clone_prompt(self, **keywords):
        self.calls.append(("prompt", keywords))
        return ["prompt"]


@pytest.mark.parametrize(("morae", "frames"), [(0, 25), (13, 65), (24, 100), (60, 212)])
def test_frame_limit_allows_four_morae_a_second_and_two_seconds(morae, frames):
    assert tts.frame_limit(morae) == frames  # 60 morae: 17 s; the checkpoints would allow 8,192 frames, 655 s


def test_a_clip_at_its_limit_or_one_frame_below_is_capped():
    assert [tts.capped(np.zeros(frames * tts.FRAME), 65) for frames in (2, 63, 64, 65)] == [False, False, True, True]
    assert not tts.capped(np.zeros(64 * tts.FRAME - 1), 65)


def test_design_asks_for_japanese_and_passes_the_limit():
    model = Model([np.ones(3), np.zeros(2)])
    assert tts.design(model, "こんにちは。", "落ち着いた声。", 40) is model.clips[0]
    keywords = {"text": "こんにちは。", "instruct": "落ち着いた声。", "language": "Japanese", "max_new_tokens": 40}
    assert model.calls == [("design", keywords)]


def test_clone_is_one_batch_without_the_simulated_streaming_and_with_the_limit():
    base = Model([np.ones(3), np.zeros(2)])
    assert tts.clone(base, ["prompt"], ["はい。", "いいえ。"], 30) is base.clips
    assert base.calls == [
        (
            "clone",
            {
                "text": ["はい。", "いいえ。"],
                "language": "Japanese",
                "voice_clone_prompt": ["prompt"],
                "non_streaming_mode": True,  # the default of the package is False for this method only
                "max_new_tokens": 30,
            },
        )
    ]


@pytest.mark.parametrize(("icl", "text", "only"), [(True, "参照の文。", False), (False, None, True)])
def test_prompt_has_the_text_of_the_reference_only_when_the_model_continues_it(icl, text, only):
    base, wav = Model([]), np.ones(4)
    assert tts.prompt(base, wav, "参照の文。", icl) == ["prompt"]
    (name, keywords), audio = base.calls[0], base.calls[0][1]["ref_audio"]
    assert name == "prompt" and audio[0] is wav and audio[1] == 24000  # a bare array is refused by the package
    assert (keywords["ref_text"], keywords["x_vector_only_mode"]) == (text, only)


def test_audio_at_another_rate_is_refused():
    with pytest.raises(RuntimeError, match="16000 Hz"):
        tts.design(Model([np.ones(3)], 16000), "こんにちは。", "声。", 40)
    with pytest.raises(RuntimeError, match="16000 Hz"):
        tts.clone(Model([np.ones(3)], 16000), ["prompt"], ["はい。"], 30)


def test_embedding_is_the_vector_of_the_encoder_of_the_base_checkpoint():
    vector, calls = np.array([0.5, -1.0], np.float32), []
    tensor = SimpleNamespace(float=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: vector)))

    def extract_speaker_embedding(**keywords):
        calls.append(keywords)
        return tensor

    base, wav = SimpleNamespace(model=SimpleNamespace(extract_speaker_embedding=extract_speaker_embedding)), np.ones(4)
    assert tts.embedding(base, wav) is vector
    assert calls[0]["audio"] is wav and calls[0]["sr"] == 24000  # the encoder asserts this rate
