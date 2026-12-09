"""Training the streaming ear against the offline encoder (docs/spec/04-thinker-training.md, "Streaming ear";
D2, arXiv:2610.17124, Stage I: its Eq. 4 and the settings of its Table 6).

The teacher is the thinker's own audio encoder, frozen, on the same mel frames. The student (`saplex.model.ear`)
starts as a copy of it: its convolutions and attention projections train whole, its MLPs and its projection into
the thinker through LoRA, the rest stays the teacher's. What is matched is the output of the encoder, the vectors
that the thinker reads: each frame of the student against the teacher's position of `ear.target`.

Needs torch.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from saplex.cloud.japanese import audio_tokens
from saplex.model import ear, lora
from saplex.train import loop

RANK = 32  # of the LoRA on MLP, and on the attention of the ear of a thinker
BASE = "M7-B5/20261209T122543Z/model.pt"  # the student that every thinker's ear starts from (decision 0099)
RATES = {"front": 5e-5, "attention": 2e-6, "lora": 1e-4}  # constant learning rates of the groups of `kind`
DECAY, CLIP = 0.01, 1.0  # the weight decay of AdamW, and the norm that a gradient is cut to
FRONT = ("conv2d1", "conv2d2", "conv2d3", "conv_out")
ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")
MLP = ("fc1", "fc2", "proj1", "proj2")


def kind(name):
    """The group of RATES that trains the parameter `name` of a student, or None: it stays the teacher's."""
    parts = name.split(".")
    if parts[0] in FRONT:
        return "front"
    if parts[-2] in ("A", "B"):
        return "lora"
    return "attention" if parts[-2] in ATTENTION else None


def student(encoder) -> dict:
    """Make `encoder`, a copy of the offline encoder, the student, and return its trained parameters by name. They
    are held in float32 (a weight in bf16 does not take a small update); the forward pass runs under autocast."""
    lora.inject(encoder, MLP, RANK)
    named = {name: parameter for name, parameter in encoder.named_parameters() if kind(name)}
    encoder.requires_grad_(False)
    for parameter in named.values():
        parameter.data = parameter.data.float()
        parameter.requires_grad_(True)
    return named


def load(encoder, file) -> dict:
    """Make `encoder` the student with the trained parameters of `file`, which `run` wrote, and return them by name
    as `student` does."""
    named, saved = student(encoder), torch.load(file, map_location="cpu", weights_only=True)
    if saved.keys() != named.keys():
        raise ValueError(f"{file} has {len(saved)} parameters, the student {len(named)}")
    with torch.no_grad():
        for name, parameter in named.items():
            parameter.copy_(saved[name])
    return named


def adopt(encoder, file=None):
    """Make `encoder`, a copy of the offline encoder, the ear of a thinker: the student of `file` (a new one
    without), with LoRA of RANK on its attention projections too, whose weights as the student has them stay the
    frozen base. A new ear hears what the student does."""
    if file:
        load(encoder, file)
    else:
        student(encoder)
    lora.inject(encoder, ATTENTION, RANK)


def trained(encoder) -> list[str]:
    """The names of the parameters of the ear `encoder` (see `adopt`) that the stages of a thinker train (D2's
    Table 7): the convolutions whole and every LoRA, on the MLPs, the projections and the attention."""
    return [name for name, _ in encoder.named_parameters() if kind(name) in ("front", "lora")]


def distance(heard, wanted):
    """Eq. 4 of D2 over frames [N, width]: the mean absolute difference, plus the mean of the negative log-sigmoid
    of the cosine of each frame."""
    heard, wanted = heard.float(), wanted.float()
    return (heard - wanted).abs().mean() - F.logsigmoid(F.cosine_similarity(heard, wanted, dim=-1)).mean()


def compare(encoder, teacher, mel, lengths):
    """The distance of the student `encoder` from `teacher`, the offline encoder as the thinker calls it, on the
    clips `mel` [B, bins, frames]; `lengths` are the mel frames of each clip, whole chunks."""
    with torch.autocast(mel.device.type, dtype=torch.bfloat16, enabled=mel.is_cuda):
        with torch.no_grad():
            flat = torch.cat([clip[:, :length] for clip, length in zip(mel, lengths, strict=True)], 1)
            wanted = teacher(flat, feature_lens=torch.tensor(lengths, device=mel.device)).last_hidden_state
        heard = ear.hear(encoder, mel)
    first, rows, frames = 0, [], []
    for row, length in zip(heard, lengths, strict=True):
        rows.append(first + ear.target(length // ear.MEL))
        frames.append(row[: length // ear.MEL])
        first += audio_tokens(length)
    return distance(torch.cat(frames), wanted[torch.cat(rows).to(wanted.device)])


def run(out, encoder, teacher, batch, steps, seed, manifest, deadline, every, hook=None) -> int:
    """Train the student `encoder` (see `student`) up to step `steps` in the folder `out` and return the step that
    was reached (`saplex.train.loop.train`: a checkpoint every `every` steps and at the deadline, taken up by the
    next call). `batch(step)` gives the step, the mel frames and the lengths of its clips. A batch that the GPU
    memory does not hold is left out and its step is noted in `out`/skipped.txt, again if a run that goes on meets
    it again. When `steps` is reached the trained parameters are written to `out`/model.pt."""
    named = {name: parameter for name, parameter in encoder.named_parameters() if parameter.requires_grad}
    groups = [
        {"params": [parameter for name, parameter in named.items() if kind(name) == group], "lr": rate}
        for group, rate in RATES.items()
    ]
    adam = torch.optim.AdamW(groups, weight_decay=DECAY)

    def loss(found):
        step, mel, lengths = found
        torch.manual_seed(seed * 1_000_003 + step)  # the dropout of a step: the same when a run goes on
        try:
            value = compare(encoder, teacher, mel, lengths)
            value.backward()
            return float(value.detach())
        except torch.OutOfMemoryError:
            with (Path(out) / "skipped.txt").open("a", encoding="utf-8") as noted:
                noted.write(f"{step}\n")
        torch.cuda.empty_cache()  # outside the handler, which holds the tensors of the failed step
        return None

    reached = loop.train(out, named, adam, steps, batch, loss, seed, manifest, deadline, every, hook, None, CLIP)
    if reached == steps:
        save(encoder, Path(out) / "model.pt")
    return reached


def save(encoder, file):
    """Write the trained parameters of the student `encoder` to `file`."""
    torch.save({name: p.detach() for name, p in encoder.named_parameters() if p.requires_grad}, file)


def measure(encoder, teacher, batches) -> float:
    """The mean distance of the student from the teacher over `batches` (mel frames and lengths), without
    dropout."""
    encoder.eval()
    with torch.no_grad():
        found = [float(compare(encoder, teacher, mel, lengths)) for mel, lengths in batches]
    encoder.train()
    return sum(found) / len(found)
