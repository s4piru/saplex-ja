"""The talker: a candidate built from LLM-jp-Moshi-v1 that reads the thinker's fed stream (docs/spec/05-talker.md,
"Model").

Needs torch and moshi 0.2.13 (`pip install -e ".[moshi]"`).
"""

import torch
from moshi.models import LMGen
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


@torch.no_grad()
def speak(lm, fed, forced, canon=None, sample=True):
    """What talker `lm` says for the fed stream `fed` [T] when it runs freely, frame by frame as at run time: the
    codes [8, T - 1] of the agent's audio (the later codebooks of the last frame come one step after it).

    Step t forces the text to `fed[t]` and returns frame t - 1. The first frames are not the talker's own: their
    codes are `forced` [8, P], the voice prompt and the silence after it. The rest is sampled as moshi samples
    (temperature 0.8, top-k 250), or the likeliest code is taken with `sample=False`. `canon` as in `forward`.
    """
    if canon is not None:
        fed = canon[fed]
    step, given = 0, forced.shape[1]

    def audio(codes):  # [1, 8] of this step: the first codebook of frame `step`, the others of the frame before
        if step < given:
            codes[:, 0] = forced[0, step]
        if 1 <= step <= given:
            codes[:, 1:] = forced[1:, step - 1]

    hooks = {"on_text_hook": lambda sampled: sampled.fill_(fed[step]), "on_audio_hook": audio}
    gen = LMGen(lm, use_sampling=sample, top_k=min(250, lm.card), **hooks)
    user = torch.zeros(1, lm.num_codebooks - lm.dep_q - 1, 1, dtype=torch.long, device=lm.device)
    said = []
    with gen.streaming(1):
        for step in range(len(fed)):  # noqa: B007 the hooks read it
            frame = gen.step(user)
            if frame is not None:
                said.append(frame[0, 1:, 0])
    return torch.stack(said, dim=1)


def trainable_parameters(model, phase):
    """The names of the parameters of talker `model` that training phase `phase` ("warmup" or "main") changes.

    The one place that says what trains: an optimizer is given these parameters and no other.
    """
    names = [name for name, _ in model.named_parameters()]
    return trained(names, phase, any(".lora_" in name for name in names))
