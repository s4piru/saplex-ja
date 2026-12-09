"""The layers of the thicker ear (docs/plans/plan-v2.md, amendment 1; docs/spec/04-thinker-training.md,
"Components"): a small causal Transformer between the summed code embeddings and `user_in_proj`.

Its output is a residual that is added to the summed embeddings, and its last layer starts at zero: an ear with new
layers hears what the ear without them does. A frame attends to itself and to the SPAN - 1 frames before it, with
rotary positions inside that window, so nothing depends on the number of a frame in the stream.

Needs torch.
"""

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

WIDTH, HEADS = 1024, 8
SPAN = 125  # frames that a frame attends over, itself among them: the last 10 s
# What the layers add is counted in this unit: the summed embeddings have an rms of 0.07, and an update of 1e-4 of
# the last layer in one direction moves a sum of 1024 values by 0.08. Without the unit ten updates cost 0.6 of loss.
UNIT = 0.03


def rotated(x, at):
    """`x` [B, heads, T, head] with the rotary position `at` [T] of each of its T places."""
    half = x.shape[-1] // 2
    angle = at[:, None] * 10000 ** (-torch.arange(half, device=x.device) / half)
    first, second = x[..., :half], x[..., half:]
    return torch.cat([first * angle.cos() - second * angle.sin(), first * angle.sin() + second * angle.cos()], dim=-1)


class Block(nn.Module):
    """A layer: attention over the last SPAN frames and a feed-forward part, each behind a norm, each a residual."""

    def __init__(self):
        super().__init__()
        self.before, self.after = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.out = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.wide = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x, heard, past):
        """The layer for the frames `x` [B, T, WIDTH], and the keys and values of the last SPAN - 1 frames for the
        call that follows; `past` are those of the call before, None at the start (`Layers`)."""
        shape = (*x.shape[:2], 3, HEADS, WIDTH // HEADS)
        q, k, v = self.qkv(self.before(x)).view(shape).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        at = torch.arange(k.shape[2], device=x.device)
        behind = at[-x.shape[1] :, None] - at  # [T, keys]: how many frames a key lies behind the frame that asks
        seen = (behind >= 0) & (behind < SPAN)
        if heard is not None:
            seen = seen & (heard[:, None, None, :] | (behind == 0))
        asks, keys = rotated(q, at[-x.shape[1] :]).to(v.dtype), rotated(k, at).to(v.dtype)
        mixed = scaled_dot_product_attention(asks, keys, v, attn_mask=seen)
        x = x + self.out(mixed.transpose(1, 2).reshape(x.shape))
        return x + self.wide(self.after(x)), (k[:, :, 1 - SPAN :], v[:, :, 1 - SPAN :])


class Layers(nn.Module):
    """`count` layers of width WIDTH between two projections from and to `outer`, the width of the summed
    embeddings; the projection back starts at zero."""

    def __init__(self, count, outer):
        super().__init__()
        self.enter, self.blocks = nn.Linear(outer, WIDTH), nn.ModuleList(Block() for _ in range(count))
        self.norm, self.leave = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, outer)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, summed, heard=None, cache=None):
        """What is added to the summed embeddings `summed` [B, T, outer] of frames that follow each other.

        A whole sequence: with `heard` [B, T], only the places that are True are frames, and no frame attends to
        another place (the tokens around the audio of a training example). A stream: `cache` is a list, empty at
        its start, that this call fills for the next one, whose frames follow these; every place is a frame.
        """
        x, past = self.enter(summed), cache or [None] * len(self.blocks)
        for at, block in enumerate(self.blocks):
            x, past[at] = block(x, heard, past[at])
        if cache is not None:
            cache[:] = past
        return UNIT * self.leave(self.norm(x))
