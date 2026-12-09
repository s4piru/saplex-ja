"""LoRA on the attention projections of the frozen thinker (docs/spec/04-thinker-training.md, "Components").

The module tree is the authors': a wrapped projection keeps the frozen layer as `base` and adds `A` and `B`, so the
names of the trained weights are the ones their checkpoint has. The streaming ear wraps other layers of the audio
encoder at another rank (`saplex.train.ear_train`).

Needs torch.
"""

import contextlib
import math

from torch import nn

RANK, ALPHA, DROPOUT = 16, 32, 0.05
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """The frozen linear layer `base` plus `ALPHA / RANK * B(A(x))`, with dropout before `A` in training. `B`
    starts at zero, so a new module computes what `base` does. `A` and `B` have `rank` rows and columns; the scale
    stays ALPHA / RANK at any `rank`."""

    def __init__(self, base, rank=RANK):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.B = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(DROPOUT)

    off = False

    def forward(self, x):
        if self.off:
            return self.base(x)
        return self.base(x) + ALPHA / RANK * self.B(self.drop(self.A(x)))


def inject(root, targets=TARGETS, rank=RANK) -> int:
    """Wrap every linear layer below `root` whose name is one of `targets`, and return how many there were."""
    found = [
        (module, name)
        for module in list(root.modules())
        for name, child in module.named_children()
        if name in targets and isinstance(child, nn.Linear)
    ]
    for module, name in found:
        setattr(module, name, LoRALinear(getattr(module, name), rank))
    return len(found)


def merge(root) -> int:
    """Put the frozen layer back in the place of every wrapped one below `root`, with the LoRA in its weights:
    `base` plus `ALPHA / RANK * B A`, summed in float32 and kept in the type of `base`. What `root` computes stays
    the same, but for the rounding of that type and without dropout. Returns how many layers there were."""
    found = [
        (module, name, child)
        for module in list(root.modules())
        for name, child in module.named_children()
        if isinstance(child, LoRALinear)
    ]
    for module, name, child in found:
        weight = child.base.weight
        delta = ALPHA / RANK * child.B.weight.float() @ child.A.weight.float()
        weight.data = (weight.float() + delta).to(weight.dtype)
        setattr(module, name, child.base)
    return len(found)


@contextlib.contextmanager
def without(root):
    """Inside the block every wrapped layer below `root` computes what `base` does: the frozen thinker."""
    layers = [m for m in root.modules() if isinstance(m, LoRALinear)]
    for layer in layers:
        layer.off = True
    try:
        yield
    finally:
        for layer in layers:
            layer.off = False
