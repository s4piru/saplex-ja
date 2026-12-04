"""The talker's text input and the initial value of its projection (docs/spec/05-talker.md, "Text input").

Needs torch (`pip install -e ".[moshi]"`).
"""

import torch
from torch import nn

MIN_PAIRS = 1000  # with fewer matched tokens the least-squares solution is not used
RIDGE = 1e-3  # the penalty of the least squares, as a share of the mean diagonal entry of x^T x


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


def ridge_init(pairs):
    """The initial weight [out, in] of a projection, in the dtype of `y`, from `pairs = (x, y)`.

    Row i of `x` [n, in] is the row of a token in the Qwen table and row i of `y` [n, out] the row of the same token
    in the embedding of LLM-jp-Moshi-v1 that the projection replaces. From `MIN_PAIRS` pairs on, the weight is the
    ridge least-squares solution: the W with the smallest |x W^T - y|^2 + k |W|^2, where k is `RIDGE` times the mean
    diagonal entry of x^T x. With fewer pairs it is drawn from torch's default normal generator and scaled so that
    the RMS of `x W^T` is the RMS of `y`. Raises ValueError without any pair: there is no RMS to match.
    """
    x, y = (rows.double() for rows in pairs)
    if not len(x):
        raise ValueError("no pair of matched tokens: the projection has nothing to be initialised from")
    if len(x) < MIN_PAIRS:
        weight = torch.randn(y.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
        weight *= y.square().mean().sqrt() / (x @ weight.T).square().mean().sqrt()
    else:
        gram = x.T @ x
        penalty = RIDGE * gram.diagonal().mean() * torch.eye(len(gram), dtype=x.dtype, device=x.device)
        weight = torch.linalg.solve(gram + penalty, x.T @ y).T
    return weight.to(pairs[1].dtype)
