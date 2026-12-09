"""The thinker: the frozen LLM with its trained parts, saved in the authors' checkpoint format
(docs/spec/04-thinker-training.md, "Components").

The trained parts are held in float32 whatever the type of the frozen weights: a weight in bf16 does not take a
small update. On a GPU the forward pass runs under autocast.

Needs torch.
"""

import torch
from torch import nn

from saplex.model import ear, lora

CODEBOOKS, CARD, WIDTH = 8, 2049, 4096  # the audio adapter: a table for each codebook of the user's audio, summed
ROWS = 17  # the control tokens, whose input and output rows are trained
GROUPS = {
    "adapter": ("user_codebook_emb.weight", "user_in_proj.weight", "user_in_proj.bias"),
    "proj": ("proj.weight",),
    "rows": ("pin", "pout"),
}
LAYERS = "user_layers."  # before the names of the new layers of the ear (`Thinker.thicken`): the group `layers`
STAGES = {  # what a stage trains (spec 04, "Stages")
    "1a": ("adapter", "lora"),
    "1b": ("adapter", "lora"),
    "2": ("lora", "rows"),
    "3a": ("lora", "rows"),
    "3b": ("lora", "rows", "proj", "adapter"),
    "4a": ("lora", "rows", "proj", "adapter"),
    "4b": ("lora", "rows", "proj", "adapter"),
}
FROZEN_ROWS = {"2": (15, 16)}  # stage 2 trains 15 rows: not those of SS and SE


class Thinker(nn.Module):
    """`lm` with the audio adapter, the fusion `proj`, the rows `pin` and `pout` of the control tokens and LoRA.

    `lm` is the LLM: `lm.model` is its decoder, with `embed_tokens`, with attention projections named as
    `lora.TARGETS` and called with `inputs_embeds`; `lm.lm_head` is its output layer. All of it is frozen.
    `control` is the range of the ids of the 17 control tokens.
    """

    def __init__(self, lm, control):
        super().__init__()
        if len(control) != ROWS:
            raise ValueError(f"{len(control)} control tokens, expected {ROWS}")
        self.lm, self.first = lm.requires_grad_(False), control.start
        lora.inject(lm.model)
        table, head = lm.model.embed_tokens.weight, lm.lm_head.weight
        hidden, device = head.shape[1], head.device
        self.user_codebook_emb = nn.Embedding(CODEBOOKS * CARD, WIDTH, device=device)
        nn.init.normal_(self.user_codebook_emb.weight, std=0.02)
        self.user_in_proj = nn.Linear(WIDTH, hidden, device=device)
        self.user_layers = None
        self.proj = nn.Linear(2 * hidden, hidden, bias=False, device=device)
        eye = torch.eye(hidden, device=device)
        # The mean row of the ordinary tokens for every control token; PAD reads zero.
        rows = torch.stack([table[: self.first].float().mean(0), head[: self.first].float().mean(0)])
        with torch.no_grad():
            self.proj.weight.copy_(torch.cat([eye, eye], dim=1))  # [I, I]: the user's frame plus the token
            self.pin = nn.Parameter(rows[0].repeat(ROWS, 1))
            self.pin[0] = 0
            self.pout = nn.Parameter(rows[1].repeat(ROWS, 1))
        self.register_buffer("offsets", CARD * torch.arange(CODEBOOKS, device=device), persistent=False)
        self.register_buffer("trained_rows", torch.ones(ROWS, 1, device=device), persistent=False)
        for parameter in (self.pin, self.pout):
            parameter.register_hook(lambda grad: grad * self.trained_rows)
        self.train()

    def train(self, mode=True):
        """Training mode for the trained parts alone: the frozen LLM stays in evaluation mode, whatever dropout it
        has; the dropout of LoRA follows `mode`."""
        super().train(mode)
        self.lm.eval()
        for module in self.lm.modules():
            if isinstance(module, lora.LoRALinear):
                module.drop.train(mode)
        return self

    def embed(self, ids):
        """The rows of the tokens `ids` as the thinker reads them: `pin` for a control token."""
        found, own = self.lm.model.embed_tokens(ids), ids - self.first
        is_own = (own >= 0) & (own < ROWS)
        return torch.where(is_own[..., None], self.pin[own.clamp(0, ROWS - 1)].to(found.dtype), found)

    def thicken(self, count):
        """Give the ear `count` new layers between the sum and the projection (`saplex.model.ear`), which change
        nothing until they are trained; with 0, take them away. They train wherever the adapter does."""
        self.user_layers = ear.Layers(count, WIDTH).to(self.pin.device) if count else None

    def hear(self, codes, heard=None):
        """The user's audio of a frame, from its codes [..., 8]: the rows of the eight tables, summed and projected.
        An ear with new layers takes the frames of a sequence, [B, T, 8]: `heard` [B, T] is True where a place is
        a frame, all of them without it."""
        summed = self.user_codebook_emb(codes + self.offsets).sum(-2)
        if self.user_layers is not None:
            summed = summed + self.user_layers(summed, heard)
        return self.user_in_proj(summed)

    def added(self, codes, heard) -> float:
        """How much the new layers of the ear are used: the length of what they add to the summed embeddings over
        the length of these, a mean over the frames of `codes` [B, T, 8], the places where `heard` [B, T] is True."""
        summed = self.user_codebook_emb(codes + self.offsets).sum(-2)
        return (self.user_layers(summed, heard).float().norm(dim=-1) / summed.norm(dim=-1))[heard].mean().item()

    def fuse(self, user, tokens):
        """The input of a frame: `proj` of the user's audio and of the row of the token that was fed before it."""
        return self.proj(torch.cat([user, tokens], dim=-1).float())

    def forward(self, embeds, **settings):
        """The hidden states of the decoder for the inputs `embeds` [B, T, hidden]; `settings` go to the decoder."""
        embeds = embeds.to(self.lm.lm_head.weight.dtype)
        return self.lm.model(inputs_embeds=embeds, **settings).last_hidden_state

    def logits(self, hidden):
        """The logits of the frozen LM head, with `hidden @ pout.T` in the place of the 17 control tokens."""
        base, own = self.lm.lm_head(hidden).float(), hidden.float() @ self.pout.t()
        return torch.cat([base[..., : self.first], own, base[..., self.first + ROWS :]], dim=-1)


def parameter_counts(hidden, layers, attention, key_value) -> dict:
    """How many parameters each trained group has, for a decoder of `layers` layers and width `hidden` whose
    attention projects to `attention` for the queries and to `key_value` for keys and values."""
    return {
        "adapter": CODEBOOKS * CARD * WIDTH + WIDTH * hidden + hidden,
        "proj": 2 * hidden * hidden,
        "rows": 2 * ROWS * hidden,
        "lora": layers * lora.RANK * (2 * (hidden + attention) + 2 * (hidden + key_value)),
    }


def groups(model, stage) -> tuple[str, ...]:
    """The groups that stage `stage` trains in `model`: those of STAGES and, with the adapter, the new layers of
    the ear if the model has them (`layers`)."""
    if stage not in STAGES:
        raise ValueError(f"no stage {stage!r}: expected one of {sorted(STAGES)}")
    thick = model.user_layers is not None and "adapter" in STAGES[stage]
    return STAGES[stage] + ("layers",) * thick


def group(name) -> str:
    """The group of the trained parameter `name` of a thinker."""
    if is_lora(name):
        return "lora"
    return "layers" if name.startswith(LAYERS) else next(g for g, names in GROUPS.items() if name in names)


def trainable_parameters(model, stage) -> list[str]:
    """The names of the parameters of the thinker `model` that stage `stage` changes. The one place that says what
    trains: an optimizer is given these parameters and no other."""
    trained = groups(model, stage)
    dense = {name for names in GROUPS.values() for name in names}
    return [
        name
        for name, _ in model.named_parameters()
        if (name in dense or name.startswith(LAYERS) or is_lora(name)) and group(name) in trained
    ]


def is_lora(name) -> bool:
    return name.startswith("lm.") and name.rsplit(".", 2)[-2] in ("A", "B")


def set_stage(model, stage) -> dict:
    """Make `model` ready for stage `stage` and return its trained parameters by name: only they ask for a
    gradient, and the rows of `pin` and `pout` that the stage does not train get a gradient of zero."""
    names = set(trainable_parameters(model, stage))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
        if name not in names:
            parameter.grad = None  # what an earlier stage left
    model.trained_rows.fill_(1)
    model.trained_rows[list(FROZEN_ROWS.get(stage, ()))] = 0
    return {name: parameter for name, parameter in model.named_parameters() if name in names}


def file_key(name) -> str:
    """The key of the parameter `name` of a thinker in the authors' checkpoint."""
    return "lora." + name[3:] if is_lora(name) else name


def kept(start: dict, named: dict) -> dict:
    """The trained parts after a run that ended before its last step: those of the model it started from, `start`,
    with the parameters `named` of its checkpoint (`saplex.train.loop`). ValueError for a parameter that `start`
    does not hold in that shape, unless it is one of the new layers of the ear, which a run may add."""
    trained = {file_key(name): value for name, value in named.items()}
    wrong = sorted(
        key
        for key, value in trained.items()
        if (key not in start and not key.startswith(LAYERS)) or (key in start and start[key].shape != value.shape)
    )
    if wrong:
        raise ValueError(f"the checkpoint trains what the model it started from does not hold: {wrong[:5]}")
    return start | trained


def trainable_state(model) -> dict:
    """The trained parts of `model` under the key names of the authors' checkpoint: `pin`, `pout`, `proj.weight`,
    `user_codebook_emb.weight`, `user_in_proj.weight`, `user_in_proj.bias` and `lora.<name below the LLM>`; and
    `user_layers.<name>` for the new layers of the ear, if the model has them."""
    dense = [name for names in GROUPS.values() for name in names]
    return {
        file_key(name): parameter
        for name, parameter in model.named_parameters()
        if name in dense or name.startswith(LAYERS) or is_lora(name)
    }


def save_trainable(model, path):
    """Write the trained parts of `model` to `path`, as the authors' engine loads them."""
    torch.save({key: value.detach().cpu() for key, value in trainable_state(model).items()}, path)


def load_trainable(model, path):
    """Read the trained parts of `model` from `path`: the ear gets the new layers that the file holds, none if it
    holds none. ValueError unless the file has exactly the keys and shapes of the trained parts."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.thicken(len({key.split(".")[2] for key in saved if key.startswith(LAYERS + "blocks.")}))
    mine = trainable_state(model)
    wrong = set(saved) ^ set(mine) or {key for key in mine if saved[key].shape != mine[key].shape}
    if wrong:
        raise ValueError(f"{path} does not hold the trained parts of this thinker: {sorted(wrong)[:5]}")
    with torch.no_grad():
        for key, parameter in mine.items():
            parameter.copy_(saved[key])
