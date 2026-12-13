"""Training a stage of the thinker over the loop of `saplex.train.loop`, with its checks
(docs/spec/04-thinker-training.md, "Trainer" and "Checks built into the trainer").

Needs torch.
"""

import functools

import numpy as np
import torch

from saplex.model import ear, thinker
from saplex.stream import IGNORE
from saplex.train import duplex_data, duplex_loss, loop, thinker_data, thinker_loss

BETAS, CLIP = (0.9, 0.95), 1.0
CLOSE = 1e-3  # of the largest hidden value: what a position may differ by when only later inputs changed
LOUD = 100.0  # of the samples that the causality check draws: a frame that heard a few of them is another frame


def optimizer(model, stage, rates):
    """The parameters that stage `stage` trains, by name, and AdamW over exactly these: one group for each group
    of the stage (`thinker.stages`) at its learning rate in `rates`. ValueError unless `rates` names these groups
    and no other."""
    trained, dense = thinker.stages(model)[stage], thinker.groups(model)
    if set(rates) != set(trained):
        raise ValueError(f"stage {stage} trains {sorted(trained)}, the rates are for {sorted(rates)}")
    named = thinker.set_stage(model, stage)
    groups = {group: [] for group in trained}
    for name, parameter in named.items():
        group = "lora" if thinker.is_lora(name) else next(g for g, names in dense.items() if name in names)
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
    a position on, drawn with `seed`, and the hidden states before it may not change. Through the streaming ear a
    frame of audio stays one, and the samples of every frame from that position on are drawn anew, LOUD: a frame
    before it may have heard none of them, so the vectors of the ear before the position may not change either
    (the hidden states show little of one vector). Without dropout, without a gradient."""
    rng = np.random.default_rng(seed)
    length = batch["ids"].shape[1]
    cut = int(rng.integers(1, length))
    other = {name: np.array(batch[name]) for name in ("ids", "codes", "audio")}
    other["ids"][:, cut:] = rng.integers(model.first, size=(len(other["ids"]), length - cut))
    reads = [hidden]
    if model.ear is None:
        other["codes"][:, cut:] = rng.integers(thinker.CARD, size=other["codes"][:, cut:].shape)
        other["audio"][:, cut:] = ~other["audio"][:, cut:]
    else:
        reads.append(thinker_loss.user)
        kept = (ear.STEP * other["audio"][:, :cut].sum(1)).tolist()
        other["wave"] = [
            np.concatenate([wave[:at], (LOUD * rng.standard_normal(len(wave) - at)).astype(np.float32)])
            for wave, at in zip(batch["wave"], kept, strict=True)
        ]
    training = model.training
    model.eval()
    with torch.no_grad():
        found = [[read(model, one)[:, :cut].float() for one in (batch, other)] for read in reads]
    model.train(training)
    if any((first - second).abs().max() > CLOSE * first.abs().max() for first, second in found):
        raise RuntimeError(f"the thinker is not causal: the inputs from position {cut} on change what is before it")


@functools.lru_cache(maxsize=8)
def order(count, *seed) -> np.ndarray:
    """The numbers 0 to `count` in an order drawn with `seed`."""
    return np.random.default_rng(list(seed)).permutation(count)


def pools(names, counts, shares) -> list[list[int]]:
    """The pools of a run on several sources: [first example, number of examples, share in a thousand] for each
    of the sources `names` with `counts` examples. `shares` gives the share of some of them, a fraction of the
    examples drawn; the others divide the rest by their number of examples. ValueError for a source that is not
    there or has no example, and for shares that leave nothing to the others or do not add up to 1."""
    if unknown := sorted(set(shares) - set(names)):
        raise ValueError(f"shares of sources that are not in the data: {', '.join(unknown)}")
    if empty := [name for name, count in zip(names, counts, strict=True) if not count]:
        raise ValueError(f"no example in {', '.join(empty)}")
    given = {name: round(1000 * shares[name]) for name in shares}
    free = [at for at, name in enumerate(names) if name not in given]
    rest = 1000 - sum(given.values())
    if rest < 0 or (rest > 0) != bool(free) or any(share <= 0 for share in given.values()):
        raise ValueError(f"shares {shares} of {list(names)}: they do not add up to 1 or leave nothing to the others")
    left = sum(counts[at] for at in free)
    share = [given.get(name, 0) for name in names]
    for at in free:
        share[at] = rest * counts[at] // left
    if starved := [names[at] for at in free if not share[at]]:
        raise ValueError(f"the rest of the shares is too small for {', '.join(starved)}: name its share")
    if free:
        share[max(free, key=lambda at: counts[at])] += rest - sum(share[at] for at in free)
    return [[sum(counts[:at]), counts[at], share[at]] for at in range(len(names))]


@functools.lru_cache(maxsize=4)
def pattern(seed, shares) -> tuple[list[int], list[int]]:
    """Of the 1,000 draws of a period, the pool that each is from, and its place among the draws of that pool."""
    labels = np.random.default_rng([seed, 0]).permutation(np.repeat(np.arange(len(shares)), shares)).tolist()
    seen = [0] * len(shares)
    place = []
    for label in labels:
        place.append(seen[label])
        seen[label] += 1
    return labels, place


def picks(count, size, seed, step, pooled=None) -> list[int]:
    """The examples of step `step`: `size` of `count`, in passes over all of them, each pass in an order drawn
    with `seed` and the number of the pass. With `pooled` (see `pools`), each source has its share of every 1,000
    draws and passes over its own examples."""
    draws = range(step * size, (step + 1) * size)
    if not pooled:
        return [int(order(count, seed, at // count)[at % count]) for at in draws]
    labels, place = pattern(seed, tuple(share for _, _, share in pooled))
    chosen = []
    for at in draws:
        first, number, share = pooled[labels[at % 1000]]
        draw = at // 1000 * share + place[at % 1000]
        chosen.append(first + int(order(number, seed, labels[at % 1000] + 1, draw // number)[draw % number]))
    return chosen


def turn(seed, share, step) -> int | None:
    """For a run that sets `share` of every 1,000 steps aside, drawn with `seed` (`pattern`): the number of step
    `step` among the steps set aside, or None if it is none of them."""
    labels, place = pattern(seed, (1000 - share, share))
    return step // 1000 * share + place[step % 1000] if labels[step % 1000] else None


def drawn(count, example, settings, seed, pad, step, first=0) -> list[dict]:
    """The micro-batches of step `step` of a run with the settings `settings` (`run`) on the `count` examples of
    `example`: `accumulate` batches of `batch` examples (`picks`). With `streams`, every second micro-batch is a
    stream batch, the micro-batch 1 - `first` % 2 before the others."""
    size, parts = settings["batch"], settings["accumulate"]
    chosen = picks(count, size * parts, seed, step, settings.get("pools"))
    kinds = [{}, {"stream": True}] if settings.get("streams") else [{}]
    return [
        thinker_data.batch(
            [example(i, **kinds[(first + k) % len(kinds)]) for i in chosen[k * size : (k + 1) * size]], pad
        )
        for k in range(parts)
    ]


def nll(model, batch):
    """The summed cross-entropy of a batch at its targets: the loss of the stages 1a and 2 before its division."""
    kind = model.pin.device.type
    with torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        return thinker_loss.nll(*thinker_loss.target_logits(model, batch))


def accuracies(model, batches, spec, read=thinker_loss.inputs) -> dict:
    """How `model` gives the targets of `batches`, without dropout and without a gradient: under `pause` the
    targets that are a pause token (`count`), those that get the highest logit (`exact`) and those for which a
    pause token at most one step away gets it (`near`); under `piece` the same two for the targets that are no
    control token; under `pad`, `se` and `ss` the same two for the targets that are this token (two channels have
    them); `written`, for each example its targets that are no control token and what gets the highest logit
    there; `steps`, for each pause target its number of steps and that of the token given, -1 for another
    token; and `events`, for each example and each of `se` and `ss` the positions whose target it is and those
    at which it gets the highest logit (`f1`). `read` is what the decoder reads of a batch
    (`thinker_loss.target_logits`).
    """
    kind, training = model.pin.device.type, model.training
    first, last = spec.pause[0], spec.pause[-1]
    pause, piece, written = dict.fromkeys(("count", "exact", "near"), 0), dict.fromkeys(("count", "exact"), 0), []
    steps, control = [], {name: dict.fromkeys(("count", "exact"), 0) for name in ("pad", "se", "ss")}
    events = []
    model.eval()
    with torch.no_grad(), torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        for batch in batches:
            logits, targets = thinker_loss.target_logits(model, batch, read)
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
            for name, found in control.items():
                found["count"] += int((targets == getattr(spec, name)).sum())
                found["exact"] += int((given == targets)[targets == getattr(spec, name)].sum())
            there = torch.as_tensor(batch["targets"]) != IGNORE
            sizes = there.sum(-1).tolist()
            for row, wanted, got in zip(there, targets.split(sizes), given.split(sizes), strict=True):
                written.append((wanted[wanted < spec.pad].tolist(), got[wanted < spec.pad].tolist()))
                at = row.nonzero()[:, 0].to(wanted.device)
                events.append(
                    {name: [at[ids == getattr(spec, name)].tolist() for ids in (wanted, got)] for name in ("se", "ss")}
                )
    model.train(training)
    return {"pause": pause, "piece": piece, "written": written, "steps": steps, "events": events} | control


def f1(pairs, tolerance=2) -> dict:
    """How the positions given for an event meet those of its targets, over the examples `pairs` (targets, given;
    both rising): a target is met by the first given position at most `tolerance` positions away that met no
    other target. Given positions that follow each other are one event, at the first of them: with the record
    fed, a model that is a frame early gives the event again in the next frame. A late event cannot be given
    (the frame behind the target is forced), so it is a miss here; E3 measures it. `gold`, `given`, `matched`,
    and `f1`, twice the matched over both sums (None without any)."""
    gold = given = matched = 0
    for wanted, got in pairs:
        free = [one for k, one in enumerate(got) if not k or one != got[k - 1] + 1]
        gold, given = gold + len(wanted), given + len(free)
        for target in wanted:
            near = next((one for one in free if abs(one - target) <= tolerance), None)
            if near is not None:
                free.remove(near)
                matched += 1
    return {
        "gold": gold,
        "given": given,
        "matched": matched,
        "f1": 2 * matched / (gold + given) if gold + given else None,
    }


def write(model, prompts, limit, end, pad, read=thinker_loss.inputs) -> list[list[int]]:
    """The ids that `model` writes behind each of `prompts`, examples whose one target is the first id to write:
    the most likely id each time, until `end` or for `limit` ids; a row that has ended is filled with `pad`.

    The ids come from `generate` of the LLM over what the thinker reads, so a control token has the row of the
    LLM's own head: for the stages that write none. Without dropout. `read` gives what the decoder reads of a
    batch of one prompt.
    """
    training = model.training
    model.eval()
    with torch.no_grad():
        rows = [read(model, thinker_data.batch([one], pad))[0] for one in prompts]
    width, kind = max(map(len, rows)), model.pin.device.type
    embeds = torch.stack([torch.cat([row.new_zeros(width - len(row), row.shape[1]), row]) for row in rows])
    filled = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows], device=embeds.device)
    limits = {"max_new_tokens": limit, "do_sample": False, "eos_token_id": end, "pad_token_id": pad}
    with torch.no_grad(), torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
        embeds = embeds.to(model.lm.lm_head.weight.dtype)
        out = model.lm.generate(inputs_embeds=embeds, attention_mask=filled, **limits)
    model.train(training)
    return out.tolist()


def one_stream(numerator=nll):
    """The update of a stage with one stream: `numerator(model, batch)` is the summed loss of a micro-batch, which
    `thinker_loss.window` divides by the targets of the accumulation window."""
    return lambda model, window: thinker_loss.window(window, lambda batch: numerator(model, batch))


def two_channels(state, weights, beta, pad, read, whole=None):
    """The update of a stage with two channels: Eq. 9 (`duplex_loss.window`) with the class weights `weights`, times
    the `scale` of each position (the word-loss weight of a turn, `duplex_data.two_channel`), and `beta` times the
    KL from the reference model, whose trained parts are `state`. An example of the window
    carries what the reference reads of the same dialogue under `reference`; `read` is how the reference reads
    it (`thinker_loss.inputs` for one stream), and `pad` fills these examples up.

    With a list `whole` (the head LoRA) the reference reads the batch itself, and the KL is at the positions `kl`
    of the batch (`duplex_data.calm`), over every id: the control tokens too, so that the mouth takes and leaves
    the floor where the reference does. The list gains the parts of every micro-batch (`duplex_loss.calm_terms`)."""

    def update(model, window):
        device, keep = model.pin.device, duplex_loss.kept(model) if whole is None else slice(None)

        def terms(batch):
            if whole is not None:
                theirs, there = batch, np.argwhere(batch["kl"])
            else:
                theirs = thinker_data.batch(batch["reference"], pad)
                at, there = duplex_data.word_index(batch, theirs)
            wanted = duplex_loss.reference_logp(model, state, theirs, there, read, keep)
            label, cls, scale = (torch.as_tensor(batch[name], device=device) for name in ("targets", "cls", "scale"))
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                states = model(duplex_loss.inputs(model, batch))
                rated = torch.tensor(weights, device=device)
                if whole is not None:
                    calm = torch.as_tensor(batch["kl"], device=device)
                    return duplex_loss.calm_terms(states, label, cls, calm, model.logits, wanted, rated, whole, scale)
                return duplex_loss.loss_terms(states, label, cls, model.logits, wanted, at, rated, keep, scale)

        return duplex_loss.window(window, terms, weights, beta)

    update.parts = whole
    return update


def run(
    out, model, stage, settings, count, example, pad, seed, manifest, deadline, update=None, hook=None, aside=None
) -> int:
    """Train `model` in stage `stage` in the folder `out`, from its checkpoint if it has one, and return the step
    that was reached (`loop.train`).

    `settings` are those of `configs/stages/<stage>.toml`: `steps`, `batch`, `accumulate` (micro-batches of an
    update), `rates` (a learning rate for each group of the stage) and, unless the rate is constant, `warm`;
    and, if set, `every` (steps between two checkpoints, 250 if not), `pools` (see `picks`) and `streams`: every
    second micro-batch of an update is a stream batch, its examples made by `example(index, stream=True)`.
    `example(index)` makes example `index` of `count` (`saplex.train.thinker_data`), and `update(model, window)`
    back-propagates the loss of an accumulation window and returns it, None without a target: `one_stream()`
    unless one is given. `aside(step)` gives the micro-batches of a step that is not of these examples (the
    updates of stage 1b in a later stage, plan v2), None for the others: `update` takes both, and the examples of
    such a step are not read. Before the first step the model is checked to be causal; after every
    backward pass, that nothing frozen has a gradient. The dropout of a step is drawn with the seed and the step,
    as its examples are, so a run that resumes is the run that never stopped.
    """
    named, adam = optimizer(model, stage, settings["rates"])
    update = update or one_stream()

    def batches(step):
        torch.manual_seed(seed * 1_000_003 + step)
        return (aside and aside(step)) or drawn(count, example, settings, seed, pad, step)

    def learn(window):
        value = update(model, window)
        check_frozen(model, adam, stage)
        return value

    check_causal(model, batches(0)[0], seed)
    warm = settings.get("warm")
    return loop.train(
        out,
        named,
        adam,
        settings["steps"],
        batches,
        learn,
        seed,
        manifest,
        deadline,
        every=settings.get("every", loop.EVERY),
        hook=hook,
        warm=warm,
        clip=CLIP,
    )
