"""The thinker that reads as the teacher of stage 1b (`saplex.cloud.japanese.written_logits`), on a stand-in that
writes down what it is asked."""

from types import SimpleNamespace

import pytest

from saplex.cloud import japanese

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch
PAD = japanese.PAD


class Reader:
    """In the place of the thinker: a logit is 100 times the row plus the position, in every column."""

    device = "cpu"

    def __call__(self, input_ids, attention_mask):
        self.asked = (input_ids, attention_mask)
        rows, width = input_ids.shape
        value = 100 * torch.arange(rows)[:, None] + torch.arange(width)[None]
        return SimpleNamespace(logits=value[..., None].expand(rows, width, 3))


def test_the_teacher_reads_a_prompt_and_what_is_written_and_gives_the_logits_of_each_written_id():
    reader = Reader()
    logits = japanese.written_logits(reader, [[1, 2, 3, 4], [1, 3]], [[7, 8, 9], [5, 6]])
    ids, filled = reader.asked
    first, second = [1, 2, 3, 4, 7, 8], [1, 3, 5]
    assert ids[0].tolist() == first and ids[1].tolist() == second + [PAD] * (len(first) - len(second))
    assert filled.sum(-1).tolist() == [len(first), len(second)]
    # 7 is given by the end of the prompt, 8 by 7, 9 by 8; in the second row 5 by the prompt and 6 by 5
    at = [len(first) - 3, len(first) - 2, len(first) - 1, 100 + len(second) - 2, 100 + len(second) - 1]
    assert logits.shape == (5, 3) and logits[:, 0].tolist() == at
