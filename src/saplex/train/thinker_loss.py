"""The losses of the thinker for the stages with one stream (docs/spec/04-thinker-training.md, "Stages" and
"Loss"): the NLL of what is written (1a), the distillation of the original ear (1b), the cross-entropy of the
label stream (2). Each gives a sum and a count; `window` divides by the count of a whole accumulation window.
`frames` is the frame distillation of stage 1a: the ear against the vectors of the thinker's own ear.

Needs torch.
"""

import numpy as np
import torch
from torch.nn.functional import cosine_similarity, cross_entropy, log_softmax

from saplex.stream import IGNORE

TAU = 1.5  # the temperature of the distillation
LENGTH = 0.1  # of the frame distillation: the weight of the squared distance beside the cosine


def inputs(model, batch):
    """What the decoder of the thinker `model` reads for a batch of `saplex.train.thinker_data.batch`: the audio
    adapter at a frame of audio, the row of the token elsewhere."""
    device = model.pin.device
    ids, codes, audio = (torch.as_tensor(batch[name], device=device) for name in ("ids", "codes", "audio"))
    return torch.where(audio[..., None], model.hear(codes, audio).float(), model.embed(ids).float())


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


def own_places(frames):
    """For each of `frames` frames of the codec that follow each other from the start of a clip, the place of the
    vector of the thinker's own ear that it is paired with, at lag 0. That ear cuts the clip into pieces of 1 s
    (100 mel frames) and gives 13 vectors a piece, centred 80 ms apart from the start of the piece; frame t starts
    at 80 t ms and goes with the last vector centred at or before its start, whose own 165 ms end with the frame.
    So in the even seconds vector and frame start together, in the odd ones the vector is 40 ms early, and the
    thirteenth vector of an odd second has no frame (docs/reports/M7-B2-ear-comparison.md)."""
    mel = 8 * np.arange(frames)
    return 13 * (mel // 100) + mel % 100 // 8


def frames(student, teacher):
    """The frame distillation, a mean over the N frames: what the ear gives, `student` [N, hidden], against the
    vectors of the thinker's own ear for the same frames, `teacher` [N, hidden]. One less the cosine of the two,
    for the direction, plus LENGTH times their squared distance over the squared length of the teacher's vectors,
    for the length: the ear of M4 gives vectors 12 times as long as the own ear, and at that start the second
    part moves the adapter about as much as the transcript loss does (docs/reports/M7-B2-ear-comparison.md).
    No gradient reaches the teacher."""
    student, teacher = student.float(), teacher.detach().float()
    turned = 1 - cosine_similarity(student, teacher, dim=-1).mean()
    return turned + LENGTH * (student - teacher).pow(2).sum() / teacher.pow(2).sum()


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
