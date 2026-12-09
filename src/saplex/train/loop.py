"""One training loop for every model (docs/spec/05-talker.md, "Training loop"): it can stop at any checkpoint and
go on from it, and it ends at an absolute deadline. A step that fails is not tried again.
"""

import json
import math
import os
import time
from pathlib import Path

import torch

EVERY = 250  # steps between two checkpoints
WARM = 0.05  # of the steps: the linear warm-up before the cosine


def factor(step, steps, warm=WARM) -> float:
    """What the learning rate of step `step` (from 0) of `steps` is multiplied with: a linear warm-up over `warm`
    of the steps, then half a cosine down to zero. Without `warm` the rate is constant."""
    if warm is None:
        return 1.0
    warm = max(1, round(warm * steps))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


def train(
    folder, named, optimizer, steps, batch, loss, seed, manifest, deadline, every=EVERY, hook=None, warm=WARM, clip=None
) -> int:
    """Train up to step `steps` and return the step that was reached: fewer if `deadline` (seconds of the epoch)
    passed, and then the checkpoint holds that step.

    `named` maps a name to each trained parameter, and `optimizer` holds these parameters, each group with the
    learning rate that `factor` scales with `warm`. `batch(step)` gives the batch of a step, a function of the
    step and of `seed` alone; `loss(batch)` back-propagates its loss and returns the value, or None for a batch
    with nothing to learn from: then the step makes no update. With `clip` the norm of the gradient is cut to it.
    `folder/checkpoint.pt` is written every `every` steps, at the end
    and at the deadline, and `hook(step)` is called after each of the first two (the samples for listening);
    `folder/log.jsonl` gets one line for each checkpoint: the step, and of the steps since the one before the mean
    loss and the mean seconds from the start of a step to the start of the next. A checkpoint in `folder` is taken
    up, unless it was made with another `seed`, `manifest` (the hash of the data) or `steps`: ValueError. With a
    constant rate (`warm` None) another `steps` is no other run: the run is made longer.
    """
    folder, step, losses, began = Path(folder), 0, [], []
    folder.mkdir(parents=True, exist_ok=True)
    run = {"seed": seed, "manifest": manifest, "steps": steps}
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    if (folder / "checkpoint.pt").exists():
        saved = torch.load(folder / "checkpoint.pt", weights_only=True)
        if saved["run"] != run | ({"steps": saved["run"]["steps"]} if warm is None else {}):
            raise ValueError(f"the checkpoint of {folder} is of the run {saved['run']}, not of {run}")
        with torch.no_grad():
            for name, parameter in named.items():
                parameter.copy_(saved["named"][name])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]

    def save():
        state = {"run": run, "step": step, "named": {name: p.detach() for name, p in named.items()}}
        torch.save(state | {"optimizer": optimizer.state_dict()}, folder / "checkpoint.tmp")
        os.replace(folder / "checkpoint.tmp", folder / "checkpoint.pt")  # a checkpoint is whole or the old one
        if losses:
            with (folder / "log.jsonl").open("a", encoding="utf-8") as log:
                pace = (began[-1] - began[0]) / max(1, len(began) - 1)
                log.write(json.dumps({"step": step, "loss": sum(losses) / len(losses), "seconds": pace}) + "\n")
            losses.clear()
            began.clear()

    while step < steps:
        now = time.time()
        if now > deadline:
            save()
            break
        began.append(now)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor(step, steps, warm)
        optimizer.zero_grad()
        value = loss(batch(step))
        if value is not None:
            if clip:
                torch.nn.utils.clip_grad_norm_(list(named.values()), clip)
            optimizer.step()
            losses.append(value)
        step += 1
        if step % every == 0 or step == steps:
            save()
            if hook:
                hook(step)
    return step
