"""The loss of the thinker for the stages with two channels (docs/spec/04-thinker-training.md, "Loss (stage 3
onward)"; design plan, Appendix C.2): the cross-entropy of the label stream, weighted by the class of the target,
and the KL from a reference model at the word pieces.

Needs torch.
"""

from contextlib import contextmanager

import numpy as np
import torch
from torch.nn.functional import cross_entropy, kl_div, log_softmax

from saplex.model import thinker
from saplex.train import thinker_loss
from saplex.train.duplex_data import WORD

READ = 7  # the kind of a word piece behind a delegation in the parts of `calm_terms`: beside the classes of `cls`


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


def loss_terms(h, label, cls, lm_head, ref_logp_words, word_index, w, keep, scale):
    """The sums of Eq. 9 for a micro-batch: (the weighted cross-entropy, the weights, the KL, its positions).

    `h` [B, T, hidden] are the hidden states of the model that is trained, `label` [B, T] its targets and `cls`
    [B, T] their classes: 0 none, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE, 8 a PAD inside a pause of the user
    (`duplex_data.HELD`); `w` [6 or, with HELD, 9 entries] weighs a class, `w[0]` is 0, and `scale` [B, T]
    (float32) multiplies that weight at each position: the word-loss weight of a turn (`duplex_data.two_channel`),
    1 elsewhere, so a record without one has the loss it had to the bit. It does not weigh the KL.
    `ref_logp_words` [N, kept] are the log-probabilities of the reference at the word pieces, over the ids `keep`,
    and `word_index` [N, 2] the (row, position) of the same word pieces in `h`, in the same order. `lm_head`
    projects to the vocabulary and is called for the positions with a target and for the word pieces alone.
    Without a word piece the KL is zero. The caller divides by the sums of a whole accumulation window.
    """
    at = cls > 0
    weights = w[cls[at]] * scale[at]
    ce = (weights * cross_entropy(lm_head(h[at]).float(), label[at], reduction="none")).sum()
    if not len(word_index):
        return ce, weights.sum(), h.new_zeros((), dtype=torch.float32), 0
    logp = log_softmax(lm_head(h[word_index[:, 0], word_index[:, 1]])[:, keep].float(), -1)
    kl = (ref_logp_words.exp() * (ref_logp_words - logp)).sum()  # KL(reference || student)
    return ce, weights.sum(), kl, len(word_index)


def calm_terms(h, label, cls, calm, lm_head, ref_logp, w, parts, scale):
    """The sums of Eq. 9 for a micro-batch of the head LoRA, as `loss_terms` gives them (`scale` too): the KL is
    over every id, at the positions `calm` [B, T] (`duplex_data.calm`), which in each row are its first targets;
    `ref_logp` [N, vocabulary] are the log-probabilities of the reference there, row by row. The vocabulary is projected
    once, at the targets, for the cross-entropy and the KL: the positions of the KL are slices of it, not copies
    (all of them at B 2, T 2,560 are 3.1 GB in float32, for each model). ValueError for other positions.

    The list `parts` gains what the micro-batch counts, for the log: `nll` and `targets`, the summed cross-entropy
    without weights and the number of the targets by kind, the class of a target, but READ for a word piece
    behind the first delegation of its row (a filler or a reading); `kl`, its sum, and `calm`, its positions."""
    at = cls > 0
    counts = calm.sum(1, keepdim=True)
    if not torch.equal(calm, at & (at.cumsum(1) <= counts)):
        raise ValueError("the positions of the KL are not the first targets of their rows")
    logp = log_softmax(lm_head(h[at]).float(), -1)
    weights = w[cls[at]] * scale[at]
    nll = -logp.gather(1, label[at][:, None])[:, 0]
    ce = (weights * nll).sum()
    kind = torch.where((cls[at] == WORD) & ~calm[at], READ, cls[at])
    kl, first, seen = h.new_zeros((), dtype=torch.float32), 0, 0
    for targets, count in zip(at.sum(1).tolist(), counts[:, 0].tolist(), strict=True):
        if count:  # KL(reference || student)
            wanted = ref_logp[seen : seen + count]
            kl = kl + kl_div(logp[first : first + count], wanted, reduction="sum", log_target=True)
        first, seen = first + targets, seen + count
    by = torch.zeros(READ + 1, device=nll.device).index_add_(0, kind, nll.detach())
    parts.append({"nll": by.tolist(), "targets": kind.bincount(minlength=READ + 1).tolist(), "kl": float(kl.detach())})
    parts[-1]["calm"] = seen
    return ce, weights.sum(), kl, seen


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

    The summed weights (the class weights times `scale`, as `loss_terms` has them) and the count of the positions
    of the KL of the window are taken from all its micro-batches first, the positions `kl` of a batch that has them
    (the head LoRA) and the word pieces of `cls` of any other; then each micro-batch back-propagates the
    cross-entropy of `terms(batch)` (the sums of `loss_terms`) over the weights, plus `beta` times its KL over the
    count, so only one graph is alive at a time.
    """
    classes = [np.asarray(one["cls"]) for one in batches]
    weights, words = (
        sum(float((np.asarray(w)[cls] * one["scale"]).sum()) for one, cls in zip(batches, classes, strict=True)),
        sum(int(np.asarray(one.get("kl", cls == WORD)).sum()) for one, cls in zip(batches, classes, strict=True)),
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
