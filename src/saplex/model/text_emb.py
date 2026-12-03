"""The talker's text input (docs/spec/05-talker.md, "Text input").

Needs torch (`pip install -e ".[moshi]"`).
"""

import torch
from torch import nn


class TextEmb(nn.Module):
    """The talker's text input: the row of a token in the frozen Qwen table, or the talker's own trained row if the
    token is a control token, through a trained projection. Moshi's id -1 ("no input") gives the zero vector.
    """

    def __init__(self, table, control, dim):
        """`table` is the Qwen embedding table, `control` the range of the control token ids, `dim` the output width."""
        super().__init__()
        self.first = control.start
        self.register_buffer("table", table)  # a buffer and no parameter: no optimizer can hold it
        self.control = nn.Parameter(table[control.start : control.stop].clone())
        self.proj = nn.Linear(table.shape[1], dim, bias=False, device=table.device, dtype=table.dtype)

    def forward(self, ids):
        # No branch on the data: moshi captures this in a CUDA graph.
        own = ids - self.first
        is_own = (own >= 0) & (own < len(self.control))
        rows = torch.where(
            is_own[..., None], self.control[own.clamp(0, len(self.control) - 1)], self.table[ids.clamp(0)]
        )
        return self.proj(rows) * (ids >= 0)[..., None]
