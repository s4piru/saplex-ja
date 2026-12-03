"""The talker: a candidate built from LLM-jp-Moshi-v1 that reads the thinker's fed stream (docs/spec/05-talker.md,
"Model").

Needs torch and moshi 0.2.13 (`pip install -e ".[moshi]"`).
"""

import torch
from safetensors import safe_open

from saplex.model.talker_build import build_talker
from saplex.model.talker_keys import trained
from saplex.model.text_emb import ridge_init


def talker(candidate, cfg, pairs):
    """Talker candidate `candidate` ("A" to "D") as `build_talker` builds it from `cfg`, its two projections
    initialised by `ridge_init`.

    `pairs` lists `(Qwen id, LLM-jp-Moshi id)` for every token whose surface form is the same in both tokenizers. A
    projection is fitted to take the Qwen rows of these tokens to their rows in the embedding of the checkpoint that it
    replaces (`text_emb.weight` for the temporal transformer, `depformer_text_emb.weight` for the depth transformer).
    `cfg["device"]` holds values: it is not "meta".
    """
    lm, _ = build_talker(candidate, cfg)
    qwen, moshi = torch.tensor(pairs, dtype=torch.long, device=cfg["device"]).reshape(-1, 2).T
    with safe_open(cfg["moshi"], framework="pt") as f, torch.no_grad():
        for name in ("text_emb", "depformer_text_emb"):
            module = getattr(lm, name)
            replaced = f.get_tensor(f"{name}.weight").to(cfg["device"])
            module.proj.weight.copy_(ridge_init((module.table[qwen], replaced[moshi])))
    return lm


def forward(lm, fed, codes, canon=None):
    """What talker `lm` predicts for every code of the agent's audio under teacher forcing.

    `fed` [B, T] is the thinker's fed stream and `codes` [B, 8, T] are the codes of the agent's audio in the same
    frames (no shift: `fed[t]` pairs with `codes[t]`). `canon` is the hook of the canonicalizer: a tensor of ids with
    one entry for each row of the Qwen table, and the talker reads token `canon[i]` wherever `fed` has token `i`.
    Returns the logits [B, 8, T, card] and a mask [B, 8, T]. The mask is False where there is nothing to predict:
    where a code is -1, and in the last frame of the codebooks that moshi delays by one frame, whose logits are NaN.
    """
    if canon is not None:
        fed = canon[fed]
    # The talker does not hear the user: the embeddings of these streams are zero whatever the codes are.
    user = codes.new_zeros(len(codes), lm.num_audio_codebooks - codes.shape[1], codes.shape[2])
    out = lm(torch.cat([fed[:, None], codes, user], dim=1))
    return out.logits, out.mask


def trainable_parameters(model, phase):
    """The names of the parameters of talker `model` that training phase `phase` ("warmup" or "main") changes.

    The one place that says what trains: an optimizer is given these parameters and no other.
    """
    names = [name for name, _ in model.named_parameters()]
    return trained(names, phase, any(".lora_" in name for name in names))
