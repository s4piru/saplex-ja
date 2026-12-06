"""The losses of the thinker for the stages with one stream (docs/spec/04-thinker-training.md, "Stages" and
"Loss"): the NLL of what is written (1a), the distillation of the original ear (1b), the cross-entropy of the
label stream (2). Each gives a sum and a count; `window` divides by the count of a whole accumulation window.

Needs torch.
"""

import numpy as np
import torch
from torch.nn.functional import cross_entropy, log_softmax

from saplex.stream import IGNORE

TAU = 1.5  # the temperature of the distillation


def inputs(model, batch):
    """What the decoder of the thinker `model` reads for a batch of `saplex.train.thinker_data.batch`: the audio
    adapter at a frame of audio, the row of the token elsewhere."""
    device = model.pin.device
    ids, codes, audio = (torch.as_tensor(batch[name], device=device) for name in ("ids", "codes", "audio"))
    return torch.where(audio[..., None], model.hear(codes).float(), model.embed(ids).float())


def target_logits(model, batch, read=inputs):
    """The logits [N, vocabulary] of `model` at the positions of a batch that have a target, in their order, and
    the targets [N]. Only these positions are projected to the vocabulary. `read` gives what the decoder reads:
    `inputs`, or `duplex_loss.inputs` for a batch of two channels."""
    targets = torch.as_tensor(batch["targets"], device=model.pin.device)
    at = targets != IGNORE
    return model.logits(model(read(model, batch))[at]), targets[at]


def nll(logits, targets):
    """The cross-entropy of `logits` [N, vocabulary] against `targets` [N], summed: zero without a position."""
    return cross_entropy(logits, targets, reduction="sum")


def distill(student, teacher, tau=TAU):
    """`tau`^2 KL(teacher || student) at the temperature `tau`, summed over the positions [N, vocabulary] of the
    teacher's answer: zero without a position. No gradient reaches the teacher."""
    wanted, given = log_softmax(teacher.detach().float() / tau, -1), log_softmax(student.float() / tau, -1)
    return tau**2 * (wanted.exp() * (wanted - given)).sum()


def window(batches, numerator) -> float | None:
    """Back-propagate the loss of one update over the micro-batches `batches` and return it, or None if no
    position of the window has a target: then nothing is back-propagated and the caller makes no update.

    The count of the window is taken from the targets of all its micro-batches first; then each micro-batch
    back-propagates `numerator(batch)`, its summed loss, over that count, so only one graph is alive at a time.
    """
    count = sum(int((np.asarray(one["targets"]) != IGNORE).sum()) for one in batches)
    if not count:
        return None
    value = 0.0
    for one in batches:
        part = numerator(one) / count
        part.backward()
        value += part.item()
    return value
