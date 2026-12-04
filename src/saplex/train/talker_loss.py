"""The loss of the talker (docs/spec/05-talker.md): the mean cross-entropy over the codes of the 8 codebooks."""

import torch
from torch.nn.functional import cross_entropy

from saplex.model.talker import forward


def masked(logits, mask, codes, keep):
    """The mean cross-entropy of `logits` [B, 8, T, card] against `codes` [B, 8, T] over the codes that count:
    where `mask` [B, 8, T] of `forward` says that there is something to predict, in the frames that `keep` [B, T]
    names (not the voice prompt, the silence after it, or the audio before the first word)."""
    counted = mask & keep[:, None, :]
    return cross_entropy(logits[counted], codes[counted])


def loss(lm, batch, canon=None):
    """`masked` for a batch of `saplex.train.talker_data.batch` on the device of `lm`, under teacher forcing."""
    fed, codes, keep = (torch.as_tensor(batch[name], device=lm.device) for name in ("fed", "codes", "keep"))
    logits, mask = forward(lm, fed, codes, canon)
    return masked(logits, mask, codes, keep)
