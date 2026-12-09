"""The loss of the thinker for the stages with two channels (docs/spec/04-thinker-training.md, "Loss (stage 3
onward)"; design plan, Appendix C.2): the cross-entropy of the label stream, weighted by the class of the target,
and the KL from a reference model at the word pieces.

Needs torch.
"""

from contextlib import contextmanager

import numpy as np
import torch
from torch.nn.functional import cross_entropy, log_softmax

from saplex.model import thinker
from saplex.train import thinker_loss
from saplex.train.duplex_data import WORD


def inputs(model, batch):
    """What the decoder of the thinker `model` reads for a batch of `duplex_data.two_channel`: the row of the token
    in the head, and at a frame `fuse` of the user's audio (`thinker_loss.user`: of the codes, or of the wave for
    the streaming ear) and the row of the token fed before it."""
    device = model.pin.device
    ids, audio = (torch.as_tensor(batch[name], device=device) for name in ("ids", "audio"))
    tokens = model.embed(ids).float()
    return torch.where(audio[..., None], model.fuse(thinker_loss.user(model, batch).float(), tokens), tokens)


def kept(model):
    """The ids of the vocabulary without the 17 control tokens: the KL is over these, normalized again."""
    size, device = model.lm.lm_head.weight.shape[0], model.pin.device
    return torch.cat(
        [torch.arange(model.first, device=device), torch.arange(model.first + thinker.ROWS, size, device=device)]
    )


def loss_terms(h, label, cls, lm_head, ref_logp_words, word_index, w, keep):
    """The sums of Eq. 9 for a micro-batch: (the weighted cross-entropy, the weights, the KL, its positions).

    `h` [B, T, hidden] are the hidden states of the model that is trained, `label` [B, T] its targets and `cls`
    [B, T] their classes: 0 none, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE; `w` [6] weighs a class, `w[0]` is 0.
    `ref_logp_words` [N, kept] are the log-probabilities of the reference at the word pieces, over the ids `keep`,
    and `word_index` [N, 2] the (row, position) of the same word pieces in `h`, in the same order. `lm_head`
    projects to the vocabulary and is called for the positions with a target and for the word pieces alone.
    Without a word piece the KL is zero. The caller divides by the sums of a whole accumulation window.
    """
    at = cls > 0
    weights = w[cls[at]]
    ce = (weights * cross_entropy(lm_head(h[at]).float(), label[at], reduction="none")).sum()
    if not len(word_index):
        return ce, weights.sum(), h.new_zeros((), dtype=torch.float32), 0
    logp = log_softmax(lm_head(h[word_index[:, 0], word_index[:, 1]])[:, keep].float(), -1)
    kl = (ref_logp_words.exp() * (ref_logp_words - logp)).sum()  # KL(reference || student)
    return ce, weights.sum(), kl, len(word_index)


@contextmanager
def as_reference(model, state):
    """Inside the block `model` is the reference model: its trained parts are `state` (the keys of
    `thinker.trainable_state`) and it is in evaluation mode, without the dropout of LoRA. Afterwards the trained
    parts and the mode are what they were: the frozen LLM is held once."""
    mine, training = thinker.trainable_state(model), model.training
    own = {key: parameter.detach().clone() for key, parameter in mine.items()}
    model.eval()
    try:
        with torch.no_grad():
            for key, parameter in mine.items():
                parameter.copy_(state[key])
        yield model
    finally:
        with torch.no_grad():
            for key, parameter in mine.items():
                parameter.copy_(own[key])
        model.train(training)


def reference_logp(model, state, batch, index, read, keep):
    """The log-probabilities [N, kept] of the reference model with the trained parts `state` at the positions
    `index` [N, 2] of `batch`, which it reads with `read` (`inputs`, or `thinker_loss.inputs` for one stream), over
    the ids `keep`. Without a gradient."""
    kind = model.pin.device.type
    with as_reference(model, state), torch.no_grad(), torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        hidden = model(read(model, batch))[index[:, 0], index[:, 1]]
        return log_softmax(model.logits(hidden)[:, keep].float(), -1)


def window(batches, terms, w, beta) -> float | None:
    """Back-propagate Eq. 9 for one update over the micro-batches `batches` and return its value, or None if no
    position of the window carries a loss: then nothing is back-propagated and the caller makes no update.

    The summed weights and the count of the word pieces of the window are taken from `cls` of all its
    micro-batches first; then each micro-batch back-propagates the cross-entropy of `terms(batch)` (the sums of
    `loss_terms`) over the weights, plus `beta` times its KL over the count, so only one graph is alive at a time.
    """
    classes = [np.asarray(one["cls"]) for one in batches]
    weights, words = (
        sum(float(np.asarray(w)[cls].sum()) for cls in classes),
        sum(int((cls == WORD).sum()) for cls in classes),
    )
    if not weights:
        return None
    value = 0.0
    for one in batches:
        ce, _, kl, _ = terms(one)
        part = ce / weights + (beta * kl / words if words else 0.0)
        part.backward()
        value += part.item()
    return value
