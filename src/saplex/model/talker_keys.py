"""Which key of the LLM-jp-Moshi-v1 checkpoint becomes which key of a talker candidate, and which keys each phase of
training changes (docs/spec/05-talker.md).

Names and shapes only, in plain Python: nothing here imports torch, so the classification is tested everywhere.
`saplex.model.talker_build` builds the model and checks it against the classification.
"""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from math import prod

# Layers of the checkpoint's temporal transformer that a candidate keeps, in the order they get in the model.
LAYERS = {"A": range(8), "B": range(0, 32, 4), "C": range(16), "D": range(32)}
# Candidate D: LoRA on the attention projections of the temporal transformer. moshi adds scaling * B(A(x)) to the
# frozen layer and does not divide by the rank.
LORA_RANK, LORA_SCALING = 16, 2.0
QWEN_TABLE = "thinker.model.embed_tokens.weight"  # the embedding table in the checkpoint of Qwen3-Omni
PHASES = ("warmup", "main")  # the phases of the talker's training, in their order

_TEXT = (
    "text_emb.weight",
    "depformer_text_emb.weight",
)  # replaced by the Qwen table, the control rows and a projection
_INPUT = re.compile(r"(depformer_)?text_emb\.(control|proj\.weight)")  # what training changes of a text input
_LAYER = re.compile(r"(transformer|depformer)\.layers\.(\d+)\.(.+)")
# The file holds the attention weights of all codebook steps in one tensor; moshi 0.2.13 has one layer per step.
_ATTENTION = {"self_attn.in_proj_weight": "self_attn.in_projs", "self_attn.out_proj.weight": "self_attn.out_projs"}
_SAME = re.compile(  # every other key that keeps its name
    r"transformer\.layers\.\d+\.(gating\.linear_(in|out)\.weight|norm[12]\.alpha)"
    r"|depformer\.layers\.\d+\.(gating\.\d+\.linear_(in|out)\.weight|norm[12]\.alpha)"
    r"|text_linear\.weight|out_norm\.alpha|(emb|depformer_in|depformer_emb|linears)\.\d+\.weight"
)


@dataclass(frozen=True)
class Key:
    """One key of a talker candidate, or one key of the checkpoint that the candidate drops."""

    name: str | None  # in the state dict of the candidate; None for a discarded key of the checkpoint
    kind: str  # "copied", "new", "discarded" or "zero"
    shape: tuple[int, ...]
    source: str | None = None  # the checkpoint key it is read from (copied), stands in for (zero) or is (discarded)
    rows: tuple[int, int] | None = None  # the rows of `source` a copied key takes, if it is one block of that tensor
    trained: bool = False  # whether the main phase of training changes it; everything else is frozen


KeyReport = list[Key]  # every key of the candidate and every key of the checkpoint, each exactly once


def _header(f):
    """The header of the open safetensors file `f`, which is left at the first byte of its tensors."""
    return json.loads(f.read(int.from_bytes(f.read(8), "little")))


def shapes(path):
    """Tensor name -> shape, from the header of the safetensors file at `path`; no tensor is read."""
    with open(path, "rb") as f:
        return {name: tuple(tensor["shape"]) for name, tensor in _header(f).items() if name != "__metadata__"}


def sha256(path, name):
    """Hex SHA-256 of the bytes of the tensor `name` in the safetensors file at `path`: its values in row order."""
    with open(path, "rb") as f:
        begin, end = _header(f)[name]["data_offsets"]
        f.seek(begin, 1)
        return hashlib.sha256(f.read(end - begin)).hexdigest()


def _user(name, steps):
    """Whether `name` is an embedding of the user's audio: an `emb.N` past the `steps` codebooks of the agent."""
    return name.startswith("emb.") and int(name.split(".")[1]) >= steps


def trained(names, phase, lora):
    """The names in the list `names`, the parameters or the keys of a talker candidate, that training phase `phase`
    changes.

    "warmup": the control rows and the projections of the two text inputs. "main": these and, if `lora` says that the
    candidate keeps its layers frozen under LoRA (D), the LoRA matrices; if not (A to C), everything but the Qwen
    table, `text_linear` and the embeddings of the user's audio. Raises ValueError for a phase that is not in `PHASES`.
    """
    if phase not in PHASES:
        raise ValueError(f"{phase}: no phase of the talker's training, which are {PHASES}")
    steps = sum(name.startswith("linears.") for name in names)  # codebooks the depth transformer generates

    def frozen(name):
        """Whether a candidate that is fine-tuned in full leaves `name` as it is."""
        return _user(name, steps) or name == "text_linear.weight" or name.endswith(".table")

    def changed(name):
        return phase == "main" and (".lora_" in name if lora else not frozen(name))

    return [name for name in names if _INPUT.fullmatch(name) or changed(name)]


def classify(candidate, checkpoint, table, control):
    """The `KeyReport` of talker candidate `candidate` ("A" to "D").

    `checkpoint` maps the keys of the LLM-jp-Moshi-v1 file to their shapes, `table` is the shape of the Qwen embedding
    table and `control` the number of control tokens. Raises KeyError for a key of the checkpoint that no rule explains
    and ValueError for an attention tensor that does not split into one block per codebook step.
    """
    kept, lora = LAYERS[candidate], candidate == "D"
    steps = sum(name.startswith("linears.") for name in checkpoint)  # codebooks the depth transformer generates
    keys = []
    for source, shape in checkpoint.items():
        layer = _LAYER.fullmatch(source)
        temporal = bool(layer) and layer[1] == "transformer"
        name = source
        if temporal and int(layer[2]) in kept:
            name = f"transformer.layers.{kept.index(int(layer[2]))}.{layer[3]}"
        if source in _TEXT:
            module = source.removesuffix(".weight")
            keys += [
                Key(None, "discarded", shape, source),
                Key(f"{module}.table", "new", table),
                Key(f"{module}.control", "new", (control, table[1])),
                Key(f"{module}.proj.weight", "new", (shape[1], table[1])),
            ]
        elif not (layer and layer[3] in _ATTENTION or _SAME.fullmatch(source)):
            raise KeyError(f"{source}: no rule explains this key of the checkpoint")
        elif temporal and int(layer[2]) not in kept:
            keys.append(Key(None, "discarded", shape, source))
        elif layer and layer[3] in _ATTENTION:
            blocks = 1 if temporal else steps
            if not blocks or shape[0] % blocks:
                raise ValueError(f"{source}: {shape[0]} rows do not split into {blocks} blocks")
            size = shape[0] // blocks
            for block in range(blocks):
                stem = f"{name.removesuffix(layer[3])}{_ATTENTION[layer[3]]}.{block}"
                rows = None if temporal else (block * size, (block + 1) * size)
                if temporal and lora:
                    keys += [
                        Key(f"{stem}.frozen_W.weight", "copied", shape, source),
                        Key(f"{stem}.lora_A.weight", "new", (LORA_RANK, shape[1])),
                        Key(f"{stem}.lora_B.weight", "new", (shape[0], LORA_RANK)),
                    ]
                else:
                    keys.append(Key(f"{stem}.weight", "copied", (size, *shape[1:]), source, rows))
        elif _user(source, steps):
            keys.append(Key(name, "zero", shape, source))
        else:
            keys.append(Key(name, "copied", shape, source))
    main = set(trained([key.name for key in keys if key.name], "main", lora))  # the one rule of what trains
    return [replace(key, trained=key.name in main) for key in keys]


def _span(values):
    """`3`, `{0..7}` or `{0,4..28}` for the indices `values`; indices that are no such range are listed."""
    found = sorted(set(values))
    if len(found) == 1:
        return str(found[0])
    step = found[1] - found[0]
    if found != list(range(found[0], found[-1] + 1, step)) or (step > 1 and len(found) == 2):
        return "{" + ",".join(map(str, found)) + "}"
    return f"{{{found[0]}..{found[-1]}}}" if step == 1 else f"{{{found[0]},{found[1]}..{found[-1]}}}"


def _pattern(names):
    """One name for `names`, which differ only in their indices: `emb.{0..7}.weight`."""
    parts = [name.split(".") for name in names]
    return ".".join(
        _span(map(int, column)) if column[0].isdigit() else column[0] for column in zip(*parts, strict=True)
    )


def table(report):
    """A `KeyReport` as a Markdown table. Keys that differ only in their indices share a row."""
    groups = {}
    for key in report:
        both = "".join(re.sub(r"(?<=\.)\d+(?=\.)", "0", name or "") for name in (key.name, key.source))
        groups.setdefault((both, key.kind, key.trained, key.shape), []).append(key)
    lines = [
        "| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |",
        "|---|---|---|---|---|---|---|",
    ]
    for (_, kind, trained, shape), keys in groups.items():
        name = f"`{_pattern([key.name for key in keys])}`" if keys[0].name else "-"
        source = f"`{_pattern([key.source for key in keys])}`" if keys[0].source else "-"
        if keys[0].rows:
            source += f", {shape[0]} rows each"
        values = f"{len(keys) * prod(shape):,}"
        lines.append(
            f"| {name} | {len(keys)} | {kind} | {'yes' if trained else 'no'} | {source} | `{list(shape)}` | {values} |"
        )
    return "\n".join(lines) + "\n"
