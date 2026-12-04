"""Time the frames of a talker on a GPU and read its memory, alone or next to a stand-in for the thinker
(docs/reports/M0-13-talker-keys.md).

Needs torch and moshi 0.2.13 (`pip install -e ".[moshi]"`).
"""

import time

import torch
from moshi.models import LMGen
from moshi.modules.lora import replace_lora_with_linear

WARMUP = 4  # frames before the clock counts, as in moshi's server; moshi captures its CUDA graphs in the second one

# Tensor shapes of the thinker's text decoder in the checkpoint of Qwen3-Omni-30B-A3B-Instruct: its layers, the hidden
# width, the heads of the queries and of the keys and values with the width of one head, the experts of a layer, how
# many of them one token runs, the width inside an expert, and the rows of the LM head.
THINKER = {
    "layers": 48,
    "width": 2048,
    "heads": 32,
    "kv_heads": 4,
    "head": 128,
    "experts": 128,
    "top": 8,
    "hidden": 768,
    "vocab": 152064,
}


class ThinkerStub:
    """Stands in for the frozen thinker on the talker's GPU: its memory, and the matrix products of one token a frame.

    It holds bf16 zeros in the shapes of the decoder layers (attention projections, router, every expert) and of the
    LM head, a ring of `context` keys and values per layer, and one block that fills it up to `total` bytes. `step`
    takes one vector through every layer: attention over the whole ring, the router, and `top` experts drawn at
    random; then the LM head. It has no norms, no positions and no sampling, and its Python overhead is not the
    thinker's, so its own time says little about the thinker; it is there to occupy the GPU between two talker steps.
    """

    def __init__(self, shape, total, context, device):
        def zeros(*size):
            return torch.zeros(size, dtype=torch.bfloat16, device=device)

        self.shape = shape
        layers, width, kv = shape["layers"], shape["width"], shape["kv_heads"] * shape["head"]
        self.q = zeros(layers, shape["heads"] * shape["head"], width)
        self.kv = zeros(layers, 2 * kv, width)
        self.o = zeros(layers, width, shape["heads"] * shape["head"])
        self.router = zeros(layers, shape["experts"], width)
        self.up = zeros(layers, shape["experts"], 2 * shape["hidden"], width)  # gate and up projection of an expert
        self.down = zeros(layers, shape["experts"], width, shape["hidden"])
        self.head = zeros(shape["vocab"], width)
        self.ring = zeros(layers, context, 2 * kv)
        self.x = zeros(width)
        used = sum(tensor.numel() * tensor.element_size() for tensor in vars(self).values() if torch.is_tensor(tensor))
        self.ballast = torch.empty(total - used, dtype=torch.uint8, device=device)
        self.random = torch.Generator(device).manual_seed(0)  # its own generator: moshi samples from the default one
        self.frame = 0

    @torch.no_grad()
    def step(self):
        shape, x = self.shape, self.x
        slot = self.frame % self.ring.shape[1]
        for layer in range(shape["layers"]):
            self.ring[layer, slot] = self.kv[layer] @ x
            keys, values = self.ring[layer].view(-1, 2, shape["kv_heads"], shape["head"]).unbind(1)
            queries = (self.q[layer] @ x).view(shape["kv_heads"], -1, shape["head"])
            weights = torch.einsum("gqd,tgd->gqt", queries, keys).softmax(-1)
            x = x + self.o[layer] @ torch.einsum("gqt,tgd->gqd", weights, values).flatten()
            self.router[layer] @ x  # computed and not used: with weights of zero every expert scores the same
            chosen = torch.randint(shape["experts"], (shape["top"],), generator=self.random, device=x.device)
            gate, up = (self.up[layer, chosen] @ x).chunk(2, -1)
            x = x + (self.down[layer, chosen] @ (torch.nn.functional.silu(gate) * up)[..., None]).sum(0)[:, 0]
        (self.head @ x).argmax()
        self.frame += 1


def frame_times(lm, frames, token, stub=None):
    """Seconds of each talker step over `frames` frames after the warm-up, and of what came before it in the frame.

    One conversation with a batch of one on the GPU of `lm`, which is in eval mode: the text input is forced to
    `token`, the user codes are 0 and the audio codes are sampled with moshi's defaults (temperature 0.8, top-k 250).
    With `stub`, the stand-in for the thinker takes its step first in every frame. The clock is read after
    `torch.cuda.synchronize()`. Returns two lists: the talker's steps and the stand-in's (near zero without `stub`).
    """
    gen = LMGen(lm, on_text_hook=lambda sampled: sampled.fill_(token))
    user = torch.zeros(1, lm.num_codebooks - lm.dep_q - 1, 1, dtype=torch.long, device=lm.device)
    talker, before = [], []
    with gen.streaming(1):
        for _ in range(WARMUP + frames):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if stub:
                stub.step()
                torch.cuda.synchronize()
            middle = time.perf_counter()
            gen.step(user)
            torch.cuda.synchronize()
            talker.append(time.perf_counter() - middle)
            before.append(middle - start)
    return talker[WARMUP:], before[WARMUP:]


def measure(lm, frames, token, thinker_bytes, save):
    """The rows of the report's table of speed and memory for `lm`: candidate D in eval mode on a GPU, untrained.

    Three rows of `frames` frames each (`frame_times` with `token`): D as it is built, D with its LoRA merged into the
    frozen weights, which this does to `lm`, and the merged D next to a `ThinkerStub` of `thinker_bytes` bytes. A row
    has its `name`, the seconds of the `talker` steps and of the `stub` steps (None without one) and, in bytes, the
    peak `allocated`, the peak `reserved` and what is `used` on the device at its end; a row that ran out of GPU memory
    has its `name` and the `error` text. `save` is called with the rows so far after each row. Returns the rows.
    """
    rows = []

    def row(name, make_stub=None):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            talker, before = frame_times(lm, frames, token, make_stub and make_stub())
        except torch.OutOfMemoryError as error:
            found = {"error": str(error)}
        else:
            free, total = torch.cuda.mem_get_info()
            found = {
                "talker": talker,
                "stub": before if make_stub else None,
                "allocated": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "used": total - free,
            }
        rows.append({"name": name, **found})
        save(rows)

    row("D alone, LoRA not merged")
    with torch.no_grad():
        replace_lora_with_linear(lm.transformer)
    row("D alone, LoRA merged")
    row(
        "D with LoRA merged, next to the stand-in for the thinker",
        lambda: ThinkerStub(THINKER, thinker_bytes, lm.context, lm.device),
    )
    return rows
