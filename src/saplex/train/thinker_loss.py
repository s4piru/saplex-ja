"""The losses of the thinker for the stages with one stream (docs/spec/04-thinker-training.md, "Stages" and
"Loss"): the NLL of what is written (1a), the distillation of the original ear (1b), the cross-entropy of the
label stream (2). Each gives a sum and a count; `window` divides by the count of a whole accumulation window.

Needs torch.
"""

import numpy as np
import torch
from torch.nn.functional import cross_entropy, log_softmax, pad
from torch.nn.utils.rnn import pad_sequence

from saplex.model import ear
from saplex.stream import IGNORE

TAU = 1.5  # the temperature of the distillation


def user(model, batch):
    """The user's audio [B, L, hidden] of a batch at its frames of audio; what stands elsewhere is not read. The
    audio adapter gives it from `codes`. The streaming ear gives it from `wave`, the audio of each example (mono,
    16 kHz, `ear.STEP` samples for each of its frames of audio): every wave from an empty state, behind the
    silence that `ear.mel` takes before the first mel frame, so that a frame has heard its own samples and none
    behind them, as the engine's step has. ValueError for a wave that is not the samples of its frames."""
    device = model.pin.device
    if model.ear is None:
        return model.hear(torch.as_tensor(batch["codes"], device=device))
    audio = torch.as_tensor(batch["audio"], device=device)
    frames = audio.sum(1).tolist()
    waves = [torch.as_tensor(wave) for wave in batch["wave"]]
    if [len(wave) for wave in waves] != [ear.STEP * count for count in frames]:
        raise ValueError(f"waves of {[len(wave) for wave in waves]} samples for {frames} frames of audio")
    samples = pad(pad_sequence(waves, batch_first=True).to(device), (ear.FFT - ear.HOP, 0))
    with torch.autocast(device.type, enabled=False):  # in float32 under the autocast of a loss too, as measured
        mel = ear.mel(model.filters, samples, samples.new_full((len(waves),), -torch.inf))
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        heard = model.hear(mel)
    found = heard.new_zeros(*audio.shape, heard.shape[-1])
    found[audio] = torch.cat([row[:count] for row, count in zip(heard, frames, strict=True)])
    return found


def inputs(model, batch):
    """What the decoder of the thinker `model` reads for a batch of `saplex.train.thinker_data.batch`: the user's
    audio at a frame of audio (`user`), the row of the token elsewhere."""
    device = model.pin.device
    ids, audio = (torch.as_tensor(batch[name], device=device) for name in ("ids", "audio"))
    return torch.where(audio[..., None], user(model, batch).float(), model.embed(ids).float())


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


def distill(student, teacher, tau=TAU, weights=None):
    """`tau`^2 KL(teacher || student) at the temperature `tau`, summed over the positions [N, vocabulary] of the
    teacher's answer: zero without a position. No gradient reaches the teacher. With `weights` [N], a position
    counts so many times."""
    wanted, given = log_softmax(teacher.detach().float() / tau, -1), log_softmax(student.float() / tau, -1)
    apart = (wanted.exp() * (wanted - given)).sum(-1)
    return tau**2 * (apart if weights is None else apart * weights).sum()


def window(batches, numerator) -> float | None:
    """Back-propagate the loss of one update over the micro-batches `batches` and return it, or None if no
    position of the window has a target: then nothing is back-propagated and the caller makes no update.

    The count of the window is taken from the targets of all its micro-batches first; then each micro-batch
    back-propagates `numerator(batch)`, its summed loss, over that count, so only one graph is alive at a time.
    A numerator may give its loss in parts, one after the other (a generator): each is back-propagated before the
    next is made.
    """
    count = sum(int((np.asarray(one["targets"]) != IGNORE).sum()) for one in batches)
    if not count:
        return None
    value = 0.0
    for one in batches:
        made = numerator(one)
        for part in [made] if torch.is_tensor(made) else made:
            part = part / count
            part.backward()
            value += part.item()
    return value
