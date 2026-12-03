"""Build a talker candidate from LLM-jp-Moshi-v1 and account for every key.

See docs/spec/05-talker.md, "Build and key audit".

Needs torch and moshi 0.2.13 (`pip install -e ".[moshi]"`).
"""

import torch
from moshi.models import loaders
from moshi.models.lm import LMModel
from moshi.modules.lora import LoRALinear, replace_all_linear_with_lora
from safetensors import safe_open
from torch import nn

from saplex.model.talker_keys import LAYERS, LORA_RANK, LORA_SCALING, QWEN_TABLE, classify, shapes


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


def build_talker(candidate, cfg):
    """Talker candidate `candidate` ("A" to "D") holding the weights of LLM-jp-Moshi-v1, and its `KeyReport`.

    `cfg` has the keys
      "moshi": the path of the checkpoint `model.safetensors` of LLM-jp-Moshi-v1;
      "qwen": the path of the safetensors file that holds the Qwen embedding table (shard 1 of Qwen3-Omni);
      "lm": the settings of moshi's `LMModel` that differ from moshi's defaults (none for LLM-jp-Moshi-v1);
      "control": the range of the control token ids;
      "device": where the model goes. On "meta" names and shapes are checked and no weight is kept.

    The model has the dtype of the checkpoint. The user-stream embeddings are zero and frozen, the Qwen table is a
    buffer shared by both text inputs, and for candidate D everything is frozen except the LoRA matrices (B starts at
    zero), the projections and the control rows. Raises KeyError unless the keys that `load_state_dict` reports as
    missing are exactly the new ones and none is unexpected, and ValueError or RuntimeError on a shape mismatch.
    """
    device = cfg["device"]
    with safe_open(cfg["qwen"], framework="pt") as f:
        table = f.get_tensor(QWEN_TABLE)
    report = classify(candidate, shapes(cfg["moshi"]), tuple(table.shape), len(cfg["control"]))
    sources = dict.fromkeys(key.source for key in report if key.kind == "copied")  # a tensor of 8 blocks is read once
    with safe_open(cfg["moshi"], framework="pt") as f:
        read = {source: f.get_tensor(source).to(device) for source in sources}
    dtype = next(iter(read.values())).dtype
    settings = {**loaders._lm_kwargs, **cfg["lm"], "num_layers": len(LAYERS[candidate])}
    lm = LMModel(device="meta", dtype=dtype, **settings)  # no random weights: every tensor is assigned below
    table = table.to(device, dtype)
    lm.text_emb = TextEmb(table, cfg["control"], settings["dim"])
    lm.depformer_text_emb = TextEmb(table, cfg["control"], settings["depformer_dim"])
    if candidate == "D":
        for layer in lm.transformer.layers:
            replace_all_linear_with_lora(layer.self_attn, LORA_RANK, LORA_SCALING, device=device, dtype=dtype)
        for module in lm.modules():
            if isinstance(module, LoRALinear):
                nn.init.zeros_(module.lora_B.weight)  # moshi leaves B random; with zeros the model starts unchanged

    state = {}
    for key in report:
        if key.kind == "copied":
            state[key.name] = read[key.source] if key.rows is None else read[key.source][slice(*key.rows)]
        elif key.kind == "zero":
            state[key.name] = torch.zeros(key.shape, dtype=dtype, device=device)
    missing, unexpected = lm.load_state_dict(state, strict=False, assign=True)  # torch raises on a shape mismatch
    new = {key.name: key.shape for key in report if key.kind == "new"}
    if set(missing) != set(new) or unexpected:
        raise KeyError(
            f"candidate {candidate}: keys of the model that nothing explains {sorted(set(missing) - set(new))}, "
            f"new keys that the model lacks {sorted(set(new) - set(missing))}, unexpected keys {unexpected}"
        )
    built = lm.state_dict()
    if wrong := [name for name, shape in new.items() if tuple(built[name].shape) != shape]:
        raise ValueError(f"candidate {candidate}: new keys with another shape than classified: {wrong}")
    trained = {key.name: key.trained for key in report}
    for name, parameter in lm.named_parameters():
        parameter.requires_grad_(trained[name])
    return lm, report
