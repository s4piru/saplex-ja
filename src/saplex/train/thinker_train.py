"""Training a stage of the thinker over the loop of `saplex.train.loop`, with its checks
(docs/spec/04-thinker-training.md, "Trainer" and "Checks built into the trainer").

Needs torch.
"""

import numpy as np
import torch

from saplex.model import thinker
from saplex.stream import IGNORE
from saplex.train import loop, thinker_data, thinker_loss

BETAS, CLIP = (0.9, 0.95), 1.0
CLOSE = 1e-3  # of the largest hidden value: what a position may differ by when only later inputs changed


def optimizer(model, stage, rates):
    """The parameters that stage `stage` trains, by name, and AdamW over exactly these: one group for each group
    of the stage (`thinker.STAGES`) at its learning rate in `rates`. ValueError unless `rates` names these groups
    and no other."""
    if set(rates) != set(thinker.STAGES[stage]):
        raise ValueError(f"stage {stage} trains {sorted(thinker.STAGES[stage])}, the rates are for {sorted(rates)}")
    named = thinker.set_stage(model, stage)
    groups = {group: [] for group in thinker.STAGES[stage]}
    for name, parameter in named.items():
        group = "lora" if thinker.is_lora(name) else next(g for g, names in thinker.GROUPS.items() if name in names)
        groups[group].append(parameter)
    groups = [{"params": parameters, "lr": rates[group]} for group, parameters in groups.items()]
    adam = torch.optim.AdamW(groups, betas=BETAS, weight_decay=0)
    return named, adam


def check_frozen(model, adam, stage):
    """After a backward pass: RuntimeError unless the optimizer `adam` holds exactly the parameters that stage
    `stage` trains, no other parameter of `model` has a gradient, and the rows of `pin` and `pout` that the stage
    does not train have a gradient of zero."""
    held = {id(parameter) for group in adam.param_groups for parameter in group["params"]}
    names = set(thinker.trainable_parameters(model, stage))
    for name, parameter in model.named_parameters():
        if (id(parameter) in held) != (name in names) or (name not in names and parameter.grad is not None):
            raise RuntimeError(f"stage {stage}: {name} is trained or has a gradient against the rule of the stage")
    rows = list(thinker.FROZEN_ROWS.get(stage, ()))
    for parameter in (model.pin, model.pout):
        if rows and parameter.grad is not None and parameter.grad[rows].any():
            raise RuntimeError(f"stage {stage}: a frozen row of the control tokens has a gradient")


def hidden(model, batch):
    """The hidden states of `model` for a batch, on a GPU with the forward pass in bf16."""
    kind = model.pin.device.type
    with torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        return model(thinker_loss.inputs(model, batch))


def check_causal(model, batch, seed):
    """RuntimeError if a position of `model` sees what comes after it: the inputs of `batch` are drawn anew from
    a position on, drawn with `seed`, and the hidden states before it may not change. Without dropout, without a
    gradient."""
    rng = np.random.default_rng(seed)
    length = batch["ids"].shape[1]
    cut = int(rng.integers(1, length))
    other = {name: np.array(batch[name]) for name in ("ids", "codes", "audio")}
    other["ids"][:, cut:] = rng.integers(model.first, size=(len(other["ids"]), length - cut))
    other["codes"][:, cut:] = rng.integers(thinker.CARD, size=other["codes"][:, cut:].shape)
    other["audio"][:, cut:] = ~other["audio"][:, cut:]
    training = model.training
    model.eval()
    with torch.no_grad():
        first, second = (hidden(model, one)[:, :cut].float() for one in (batch, other))
    model.train(training)
    if (first - second).abs().max() > CLOSE * first.abs().max():
        raise RuntimeError(f"the thinker is not causal: the inputs from position {cut} on change what is before it")


def picks(count, size, seed, step) -> list[int]:
    """The examples of step `step`: `size` of `count`, in passes over all of them, each pass in an order drawn
    with `seed` and the number of the pass."""
    return [
        int(np.random.default_rng([seed, at // count]).permutation(count)[at % count])
        for at in range(step * size, (step + 1) * size)
    ]


def nll(model, batch):
    """The summed cross-entropy of a batch at its targets: the loss of the stages 1a and 2 before its division."""
    kind = model.pin.device.type
    with torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        return thinker_loss.nll(*thinker_loss.target_logits(model, batch))


def accuracies(model, batches, spec) -> dict:
    """How `model` gives the targets of `batches`, without dropout and without a gradient: under `pause` the
    targets that are a pause token (`count`), those that get the highest logit (`exact`) and those for which a
    pause token at most one step away gets it (`near`); under `piece` the same two for the targets that are no
    control token; `written`, for each example its targets of this kind and what gets the highest logit there;
    and `steps`, for each pause target its number of steps and that of the token given, -1 for another token.
    """
    kind, training = model.pin.device.type, model.training
    first, last = spec.pause[0], spec.pause[-1]
    pause, piece, written = dict.fromkeys(("count", "exact", "near"), 0), dict.fromkeys(("count", "exact"), 0), []
    steps = []
    model.eval()
    with torch.no_grad(), torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        for batch in batches:
            logits, targets = thinker_loss.target_logits(model, batch)
            given = logits.argmax(-1)
            timed, plain = (targets >= first) & (targets <= last), targets < spec.pad
            near = timed & (given >= first) & (given <= last) & ((given - targets).abs() <= 1)
            pause["count"] += int(timed.sum())
            pause["exact"] += int((given == targets)[timed].sum())
            pause["near"] += int(near.sum())
            other = (given < first) | (given > last)
            steps += zip(
                (targets - first)[timed].tolist(), torch.where(other, -1, given - first)[timed].tolist(), strict=True
            )
            piece["count"] += int(plain.sum())
            piece["exact"] += int((given == targets)[plain].sum())
            sizes = (torch.as_tensor(batch["targets"]) != IGNORE).sum(-1).tolist()
            for wanted, got in zip(targets.split(sizes), given.split(sizes), strict=True):
                written.append((wanted[wanted < spec.pad].tolist(), got[wanted < spec.pad].tolist()))
    model.train(training)
    return {"pause": pause, "piece": piece, "written": written, "steps": steps}


def write(model, prompts, limit, end, pad) -> list[list[int]]:
    """The ids that `model` writes behind each of `prompts`, examples whose one target is the first id to write:
    the most likely id each time, until `end` or for `limit` ids; a row that has ended is filled with `pad`.

    The ids come from `generate` of the LLM over what the thinker reads, so a control token has the row of the
    LLM's own head: for the stages that write none. Without dropout.
    """
    rows = [thinker_loss.inputs(model, thinker_data.batch([one], pad))[0] for one in prompts]
    width, kind = max(map(len, rows)), model.pin.device.type
    embeds = torch.stack([torch.cat([row.new_zeros(width - len(row), row.shape[1]), row]) for row in rows])
    filled = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows], device=embeds.device)
    limits = {"max_new_tokens": limit, "do_sample": False, "eos_token_id": end, "pad_token_id": pad}
    training = model.training
    model.eval()
    with torch.no_grad(), torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        embeds = embeds.to(model.lm.lm_head.weight.dtype)
        out = model.lm.generate(inputs_embeds=embeds, attention_mask=filled, **limits)
    model.train(training)
    return out.tolist()


def run(out, model, stage, settings, count, example, pad, seed, manifest, deadline, numerator=nll, hook=None) -> int:
    """Train `model` in stage `stage` in the folder `out`, from its checkpoint if it has one, and return the step
    that was reached (`loop.train`).

    `settings` are those of `configs/stages/<stage>.toml`: `steps`, `batch`, `accumulate` (micro-batches of an
    update), `rates` (a learning rate for each group of the stage) and, unless the rate is constant, `warm`.
    `example(index)` makes example `index` of `count` (`saplex.train.thinker_data`), and `numerator(model, batch)`
    is the summed loss of a micro-batch. Before the first step the model is checked to be causal; after every
    backward pass, that nothing frozen has a gradient. The dropout of a step is drawn with the seed and the step,
    as its examples are, so a run that resumes is the run that never stopped.
    """
    named, adam = optimizer(model, stage, settings["rates"])
    size, parts = settings["batch"], settings["accumulate"]

    def batches(step):
        torch.manual_seed(seed * 1_000_003 + step)
        chosen = picks(count, size * parts, seed, step)
        return [thinker_data.batch([example(i) for i in chosen[k * size : (k + 1) * size]], pad) for k in range(parts)]

    def learn(window):
        value = thinker_loss.window(window, lambda batch: numerator(model, batch))
        check_frozen(model, adam, stage)
        return value

    check_causal(model, batches(0)[0], seed)
    warm = settings.get("warm")
    return loop.train(
        out, named, adam, settings["steps"], batches, learn, seed, manifest, deadline, hook=hook, warm=warm, clip=CLIP
    )
