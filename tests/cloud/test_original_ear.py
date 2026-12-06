"""The thinker's own ear as the teacher of stage 1b (`saplex.cloud.japanese.heard_logits`), on a stand-in that
writes down what it is asked."""

from types import SimpleNamespace

import pytest

from saplex.cloud import japanese

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch
AUDIO, PAD = japanese.AUDIO, japanese.PAD


class Ear:
    """In the place of the thinker: a clip of n samples has n mel frames; a logit is 100 times the row plus the
    position, in every column."""

    device, dtype = "cpu", torch.float32

    def get_audio_features(self, input_features, feature_attention_mask):
        counts = [japanese.audio_tokens(int(frames)) for frames in feature_attention_mask.sum(-1)]
        return SimpleNamespace(last_hidden_state=torch.zeros(sum(counts) + self.lost, 4))

    def __call__(self, input_ids, attention_mask, input_features, feature_attention_mask):
        self.asked = (input_ids, attention_mask)
        rows, width = input_ids.shape
        value = 100 * torch.arange(rows)[:, None] + torch.arange(width)[None]
        return SimpleNamespace(logits=value[..., None].expand(rows, width, 3))


def extractor(waves, **settings):
    assert settings["sampling_rate"] == 16000 and settings["truncation"] is False
    width = max(map(len, waves))
    mask = torch.tensor([[1] * len(wave) + [0] * (width - len(wave)) for wave in waves])
    return {"input_features": torch.zeros(len(waves), 2, width), "attention_mask": mask}


def test_the_teacher_reads_head_clip_tail_and_what_is_written_and_gives_the_logits_of_each_written_id():
    ear = Ear()
    ear.lost = 0
    waves = [[0.0] * 250, [0.0] * 100]  # 33 and 13 placeholders
    counts = [japanese.audio_tokens(250), japanese.audio_tokens(100)]
    logits = japanese.heard_logits(ear, extractor, waves, [1, 2], [3], [[7, 8, 9], [5, 6]])
    ids, filled = ear.asked
    first = [1, 2, *[AUDIO] * counts[0], 3, 7, 8]
    second = [1, 2, *[AUDIO] * counts[1], 3, 5]
    assert ids[0].tolist() == first and ids[1].tolist() == second + [PAD] * (len(first) - len(second))
    assert filled.sum(-1).tolist() == [len(first), len(second)]
    # 7 is given by the tail, 8 by 7, 9 by 8; in the second row 5 by the tail and 6 by 5
    at = [len(first) - 3, len(first) - 2, len(first) - 1, 100 + len(second) - 2, 100 + len(second) - 1]
    assert logits.shape == (5, 3) and logits[:, 0].tolist() == at
    assert japanese.heard([1], [2, 0], [3]) == [[1, AUDIO, AUDIO, 3], [1, 3]]
    ear.lost = 1
    with pytest.raises(RuntimeError, match="vectors for the placeholders"):
        japanese.heard_logits(ear, extractor, waves, [1, 2], [3], [[7, 8, 9], [5, 6]])
