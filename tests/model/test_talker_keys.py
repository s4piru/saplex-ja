"""Tests of the talker key audit (docs/spec/05-talker.md, "Build and key audit").

The classification is plain Python and runs on the names and shapes of the real checkpoint, which
`scripts/measure_talker.py::keys` read from the model volume into `tests/fixtures/llm_jp_moshi_v1_keys.json`.
The tests marked `moshi` build a tiny random model with torch and moshi (`pip install -e ".[moshi]"`, then
`pytest -m moshi`); they are seeded and use the CPU only.
"""

import dataclasses
import hashlib
import json
import re
from collections import Counter
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest

from saplex.model.talker_keys import QWEN_TABLE, classify, sha256, shapes, table

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "llm_jp_moshi_v1_keys.json").read_text(encoding="utf-8"))
CHECKPOINT = {name: tuple(shape) for name, shape in FIXTURE["checkpoint"].items()}
QWEN = tuple(FIXTURE["table"])
COUNTS = {"A": (285, 6, 8, 146), "B": (285, 6, 8, 146), "C": (333, 6, 8, 98), "D": (429, 134, 8, 2)}
USER = {f"emb.{codebook}.weight" for codebook in range(8, 16)}  # the embeddings of the user's audio stream
TEXT = {f"{module}.{part}" for module in ("text_emb", "depformer_text_emb") for part in ("control", "proj.weight")}
ATTENTION = "depformer.layers.0.self_attn.in_proj_weight"
LORA = {
    f"transformer.layers.{layer}.self_attn.{projection}.0.lora_{matrix}.weight"
    for layer in range(32)
    for projection in ("in_projs", "out_projs")
    for matrix in "AB"
}


def real(candidate):
    """The `KeyReport` of a candidate for the real checkpoint and the 17 control tokens."""
    return classify(candidate, CHECKPOINT, QWEN, 17)


def test_the_fixture_has_the_size_of_the_checkpoint():
    assert len(CHECKPOINT) == 355
    assert sum(map(prod, CHECKPOINT.values())) == 7_687_729_152
    assert QWEN == (152064, 2048)


@pytest.mark.parametrize("candidate", "ABCD")
def test_every_key_is_classified_exactly_once(candidate):
    report = real(candidate)
    kinds = Counter(key.kind for key in report)
    assert tuple(kinds[kind] for kind in ("copied", "new", "zero", "discarded")) == COUNTS[candidate]
    assert sum(COUNTS[candidate]) == len(report)  # there is no fifth class
    names = [key.name for key in report if key.kind != "discarded"]
    assert None not in names and len(set(names)) == len(names)
    assert all((key.name is None) == (key.kind == "discarded") for key in report)
    assert all((key.source is None) == (key.kind == "new") for key in report)
    # Every value of the checkpoint goes to one key: it is copied, replaced by a zero or discarded.
    values = Counter()
    for key in report:
        if key.source:
            values[key.source] += prod(key.shape)
    assert values == {name: prod(shape) for name, shape in CHECKPOINT.items()}


@pytest.mark.parametrize(
    ("candidate", "layers"), [("A", range(8)), ("B", range(0, 32, 4)), ("C", range(16)), ("D", range(32))]
)
def test_the_kept_temporal_layers_keep_their_order(candidate, layers):
    report = real(candidate)
    by_name = {key.name: key for key in report}
    weight = "frozen_W.weight" if candidate == "D" else "weight"
    for position, layer in enumerate(layers):
        gating = by_name[f"transformer.layers.{position}.gating.linear_in.weight"]
        assert gating.source == f"transformer.layers.{layer}.gating.linear_in.weight"
        attention = by_name[f"transformer.layers.{position}.self_attn.in_projs.0.{weight}"]
        assert attention.source == f"transformer.layers.{layer}.self_attn.in_proj_weight"
        assert (attention.kind, attention.rows, attention.shape) == ("copied", None, (12288, 4096))
    assert f"transformer.layers.{len(layers)}.norm1.alpha" not in by_name
    dropped = {name for name in CHECKPOINT if name.startswith("transformer.") and int(name.split(".")[2]) not in layers}
    discarded = {key.source for key in report if key.kind == "discarded"}
    assert discarded == dropped | {"text_emb.weight", "depformer_text_emb.weight"}


def test_the_attention_of_the_depth_transformer_becomes_one_block_per_codebook():
    report = real("A")
    for old, new, rows in (("in_proj_weight", "in_projs", 3072), ("out_proj.weight", "out_projs", 1024)):
        blocks = [key for key in report if key.source == f"depformer.layers.5.self_attn.{old}"]
        assert [key.name for key in blocks] == [f"depformer.layers.5.self_attn.{new}.{i}.weight" for i in range(8)]
        assert [key.rows for key in blocks] == [(rows * i, rows * (i + 1)) for i in range(8)]
        assert {(key.kind, key.shape) for key in blocks} == {("copied", (rows, 1024))}


@pytest.mark.parametrize("candidate", "ABCD")
def test_the_text_inputs_are_the_qwen_table_the_control_rows_and_a_projection(candidate):
    new = {
        key.name: (key.shape, key.trained) for key in real(candidate) if key.kind == "new" and "lora" not in key.name
    }
    assert new == {
        "text_emb.table": ((152064, 2048), False),
        "text_emb.control": ((17, 2048), True),
        "text_emb.proj.weight": ((4096, 2048), True),
        "depformer_text_emb.table": ((152064, 2048), False),
        "depformer_text_emb.control": ((17, 2048), True),
        "depformer_text_emb.proj.weight": ((1024, 2048), True),
    }


@pytest.mark.parametrize("candidate", "ABCD")
def test_the_embeddings_of_the_user_stream_are_zero_and_frozen(candidate):
    zero = [key for key in real(candidate) if key.kind == "zero"]
    assert {key.name for key in zero} == USER
    assert all(key.source == key.name and key.shape == (2049, 4096) and not key.trained for key in zero)


@pytest.mark.parametrize("candidate", "ABC")
def test_a_candidate_with_fewer_layers_trains_all_but_the_table_the_text_head_and_the_user_stream(candidate):
    frozen = {key.name for key in real(candidate) if key.kind != "discarded" and not key.trained}
    assert frozen == USER | {"text_linear.weight", "text_emb.table", "depformer_text_emb.table"}


def test_candidate_d_trains_the_lora_matrices_the_projections_and_the_control_rows_only():
    report = real("D")
    assert {key.name for key in report if key.trained} == LORA | TEXT
    shape = {key.name: key.shape for key in report if key.kind == "new"}
    stem = "transformer.layers.31.self_attn"
    assert shape[f"{stem}.in_projs.0.lora_A.weight"] == shape[f"{stem}.out_projs.0.lora_A.weight"] == (16, 4096)
    assert shape[f"{stem}.in_projs.0.lora_B.weight"] == (12288, 16)
    assert shape[f"{stem}.out_projs.0.lora_B.weight"] == (4096, 16)
    assert sum(prod(shape[name]) for name in LORA) == 12_582_912
    assert not any("lora" in key.name for key in report if key.name and key.name.startswith("depformer"))


@pytest.mark.parametrize("candidate", "ABCD")
@pytest.mark.parametrize("key", ["out_norm.alpha", "transformer.layers.20.norm1.alpha"])  # A and C drop layer 20
def test_a_renamed_key_of_the_checkpoint_raises(candidate, key):
    gamma = key.replace("alpha", "gamma")
    renamed = {gamma if name == key else name: shape for name, shape in CHECKPOINT.items()}
    with pytest.raises(KeyError, match=f"{re.escape(gamma)}: no rule explains"):
        classify(candidate, renamed, QWEN, 17)


@pytest.mark.parametrize(
    ("checkpoint", "blocks"),
    [
        (CHECKPOINT | {ATTENTION: (24577, 1024)}, 8),  # one row more than 8 blocks of 3072
        ({ATTENTION: (24576, 1024)}, 0),  # a file without the output heads that tell the number of codebooks
    ],
)
def test_an_attention_tensor_that_is_not_one_block_per_codebook_raises(checkpoint, blocks):
    rows = checkpoint[ATTENTION][0]
    with pytest.raises(ValueError, match=f"{ATTENTION}: {rows} rows do not split into {blocks} blocks"):
        classify("A", checkpoint, QWEN, 17)


def test_shapes_and_sha256_read_a_safetensors_file_without_a_library(tmp_path):
    header = {
        "__metadata__": {"format": "pt"},
        "a.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
        "b": {"dtype": "F32", "shape": [], "data_offsets": [12, 16]},
        "c": {"dtype": "F32", "shape": [], "data_offsets": [16, 20]},
    }
    text = json.dumps(header).encode()
    path = tmp_path / "model.safetensors"
    path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(12) + b"abcdefgh")
    assert shapes(path) == {"a.weight": (2, 3), "b": (), "c": ()}
    assert sha256(path, "a.weight") == hashlib.sha256(bytes(12)).hexdigest()
    assert sha256(path, "b") == hashlib.sha256(b"abcd").hexdigest()


def test_table_has_one_row_for_the_keys_that_differ_only_in_their_indices():
    report = real("B")
    lines = table(report).splitlines()
    assert lines[:2] == [
        "| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in (
        "| `transformer.layers.{0..7}.norm1.alpha` | 8 | copied | yes | `transformer.layers.{0,4..28}.norm1.alpha` "
        "| `[1, 1, 4096]` | 32,768 |",
        "| `depformer.layers.{0..5}.self_attn.in_projs.{0..7}.weight` | 48 | copied | yes "
        "| `depformer.layers.{0..5}.self_attn.in_proj_weight`, 3072 rows each | `[3072, 1024]` | 150,994,944 |",
        "| `emb.{8..15}.weight` | 8 | zero | no | `emb.{8..15}.weight` | `[2049, 4096]` | 67,141,632 |",
        "| `text_emb.control` | 1 | new | yes | - | `[17, 2048]` | 34,816 |",
        "| `text_linear.weight` | 1 | copied | no | `text_linear.weight` | `[32000, 4096]` | 131,072,000 |",
        "| - | 1 | discarded | no | `text_emb.weight` | `[32001, 4096]` | 131,076,096 |",
        "| - | 24 | discarded | no "
        "| `transformer.layers.{1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31}.norm2.alpha` "
        "| `[1, 1, 4096]` | 98,304 |",
    ):
        assert row in lines
    cells = [line.split(" | ") for line in lines[2:]]
    assert sum(int(row[1]) for row in cells) == len(report)
    values = sum(int(row[6].rstrip(" |").replace(",", "")) for row in cells if row[4] != "-")
    assert values == sum(map(prod, CHECKPOINT.values()))


def test_table_writes_the_indices_of_a_row_as_a_range_only_if_they_are_one():
    layers = {
        "norm1.alpha": ((0, 9), "{0,9}"),
        "norm2.alpha": ((0, 4, 8), "{0,4..8}"),
        "gating.linear_in.weight": ((0, 1, 2), "{0..2}"),
        "gating.linear_out.weight": ((0, 1, 5, 7), "{0,1,5,7}"),
    }
    checkpoint = {
        f"transformer.layers.{layer}.{rest}": (1, 1, 4) for rest, (found, _) in layers.items() for layer in found
    }
    text = table(classify("D", checkpoint, QWEN, 17))
    for rest, (found, span) in layers.items():
        name = f"`transformer.layers.{span}.{rest}`"
        assert f"| {name} | {len(found)} | copied | no | {name} | `[1, 1, 4]` | {4 * len(found)} |\n" in text


# The tests below need torch and moshi.

TINY = {  # an `LMModel` like the real one (32 temporal layers, 8 + 8 codebooks, 6 depth layers of moshi's defaults
    "dim": 16,  # are cut to 2 here), small enough for a CPU
    "num_heads": 2,
    "context": 8,
    "card": 8,
    "text_card": 20,
    "depformer_dim": 8,
    "depformer_num_heads": 2,
    "depformer_num_layers": 2,
    "depformer_dim_feedforward": 33,
}
CONTROL = range(30, 47)  # 17 control tokens in a Qwen table of 64 rows
STUB = {  # a stand-in for a thinker of 3 layers
    "layers": 3,
    "width": 8,
    "heads": 4,
    "kv_heads": 2,
    "head": 2,
    "experts": 5,
    "top": 2,
    "hidden": 3,
    "vocab": 11,
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Random weights in the layout of the LLM-jp-Moshi-v1 file, a random Qwen table, and the `cfg` that names both."""
    import torch
    from moshi.models import loaders
    from moshi.models.lm import LMModel
    from safetensors.torch import save_file

    torch.manual_seed(0)
    state = {}  # the file has one attention tensor for all codebooks, where moshi 0.2.13 has a layer for each
    for name, tensor in LMModel(**{**loaders._lm_kwargs, **TINY}).state_dict().items():
        for new, old in (("in_projs", "in_proj_weight"), ("out_projs", "out_proj.weight")):
            if f".{new}." in name:
                name = f"{name.split(new)[0]}{old}"
        state[name] = torch.cat([state[name], tensor]) if name in state else tensor
    folder = tmp_path_factory.mktemp("tiny")
    save_file(state, folder / "model.safetensors")
    qwen = torch.randn(64, 6)
    save_file({QWEN_TABLE: qwen}, folder / "qwen.safetensors")
    cfg = {"moshi": folder / "model.safetensors", "qwen": folder / "qwen.safetensors", "lm": TINY, "control": CONTROL}
    return {"cfg": cfg | {"device": "cpu"}, "state": state, "qwen": qwen, "folder": folder}


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
def test_a_tiny_model_holds_every_key_of_its_report(tiny, candidate):
    import torch

    from saplex.model.talker_build import build_talker

    lm, report = build_talker(candidate, tiny["cfg"])
    built = lm.state_dict()
    assert set(built) == {key.name for key in report if key.name}
    assert {key.source for key in report if key.source} == set(tiny["state"])
    for key in report:
        if key.kind == "copied":
            source = tiny["state"][key.source]
            assert torch.equal(built[key.name], source if key.rows is None else source[slice(*key.rows)])
        elif key.kind == "zero":
            assert built[key.name].shape == key.shape and not built[key.name].any()
        elif key.kind == "new":
            assert built[key.name].shape == key.shape
    for module in (lm.text_emb, lm.depformer_text_emb):
        assert torch.equal(module.table, tiny["qwen"])
        assert torch.equal(module.control, tiny["qwen"][CONTROL.start : CONTROL.stop])
    assert all(not tensor.any() for name, tensor in built.items() if "lora_B" in name)
    assert candidate != "D" or sum("lora_B" in name for name in built) == 64


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
def test_only_what_the_report_calls_trained_takes_a_gradient(tiny, candidate):
    from saplex.model.talker_build import build_talker

    lm, report = build_talker(candidate, tiny["cfg"])
    parameters = dict(lm.named_parameters())
    assert {name for name, parameter in parameters.items() if parameter.requires_grad} == {
        key.name for key in report if key.trained
    }
    # The Qwen table is a buffer, so no optimizer that is given the parameters can hold it.
    buffers = dict(lm.named_buffers(remove_duplicate=False))  # both text inputs hold the one table
    assert {"text_emb.table", "depformer_text_emb.table"} <= buffers.keys() - parameters.keys()
    assert lm.text_emb.table is lm.depformer_text_emb.table
    assert not any(parameters[name].requires_grad or parameters[name].any() for name in USER)


@pytest.mark.moshi
def test_candidate_d_computes_what_moshis_own_loader_computes_until_it_is_trained(tiny):
    import torch
    from moshi.models import loaders
    from moshi.modules.lora import LoRALinear

    from saplex.model.talker_build import build_talker

    @torch.no_grad()
    def outputs(model, codes):
        """The hidden states of the temporal transformer, the text logits and the logits of the 8 codebooks."""
        hidden, text = model.forward_text(codes)
        return hidden, text, model.forward_depformer_training(codes, hidden)

    reference = loaders.get_moshi_lm(tiny["cfg"]["moshi"], {**loaders._lm_kwargs, **TINY}, dtype=torch.float32)
    lm, _ = build_talker("D", tiny["cfg"])
    assert {module.scaling for module in lm.modules() if isinstance(module, LoRALinear)} == {2.0}  # spec 05
    codes = torch.randint(TINY["card"], (2, 17, 5), generator=torch.Generator().manual_seed(0))
    codes[:, 0] = -1  # no text: the text inputs are the part that was replaced
    codes[:, 9:] = -1  # no user audio: moshi's loader keeps the embeddings that the talker has at zero
    found = outputs(lm, codes)
    for ours, theirs in zip(found, outputs(reference, codes), strict=True):
        torch.testing.assert_close(ours, theirs, rtol=0, atol=1e-5)
    codes[:, 9:] = 1  # the talker does not hear the user
    assert all(torch.equal(ours, same) for ours, same in zip(outputs(lm, codes), found, strict=True))


@pytest.mark.moshi
def test_the_checks_of_the_real_layout_also_run_on_the_device_meta(tiny):
    from saplex.model.talker_build import build_talker

    for candidate in "ABCD":
        lm, report = build_talker(candidate, tiny["cfg"] | {"device": "meta"})
        assert set(lm.state_dict()) == {key.name for key in report if key.name}
        assert all(tensor.is_meta for tensor in lm.state_dict().values())


@pytest.mark.moshi
def test_a_renamed_or_a_lost_key_of_the_file_raises(tiny):
    from safetensors.torch import save_file

    from saplex.model.talker_build import build_talker

    renamed = {"out_norm.gamma" if name == "out_norm.alpha" else name: tensor for name, tensor in tiny["state"].items()}
    save_file(renamed, tiny["folder"] / "renamed.safetensors")
    with pytest.raises(KeyError, match=r"out_norm\.gamma"):
        build_talker("D", tiny["cfg"] | {"moshi": tiny["folder"] / "renamed.safetensors"})
    dropped = "transformer.layers.9.norm1."  # a layer that candidate A does not keep
    renamed = {name.replace(f"{dropped}alpha", f"{dropped}gamma"): tensor for name, tensor in tiny["state"].items()}
    save_file(renamed, tiny["folder"] / "renamed.safetensors")
    with pytest.raises(KeyError, match=r"transformer\.layers\.9\.norm1\.gamma: no rule explains"):
        build_talker("A", tiny["cfg"] | {"moshi": tiny["folder"] / "renamed.safetensors"})
    lost = {name: tensor for name, tensor in tiny["state"].items() if name != "out_norm.alpha"}
    save_file(lost, tiny["folder"] / "lost.safetensors")
    with pytest.raises(KeyError, match=r"keys of the model that nothing explains \['out_norm\.alpha'\]"):
        build_talker("D", tiny["cfg"] | {"moshi": tiny["folder"] / "lost.safetensors"})


@pytest.mark.moshi
@pytest.mark.parametrize(
    ("name", "change", "error", "message"),
    [
        (
            "out_norm.alpha",
            {"name": "out_norm.gamma"},
            KeyError,
            r"nothing explains \['out_norm\.alpha'\].* unexpected keys \['out_norm\.gamma'\]",
        ),
        ("text_emb.control", {"shape": (16, 6)}, ValueError, r"than classified: \['text_emb\.control'\]"),
    ],
)
def test_a_model_that_differs_from_its_classification_raises(tiny, monkeypatch, name, change, error, message):
    from saplex.model import talker_build

    def changed(*arguments):
        return [dataclasses.replace(key, **change) if key.name == name else key for key in classify(*arguments)]

    monkeypatch.setattr(talker_build, "classify", changed)
    with pytest.raises(error, match=message):
        talker_build.build_talker("A", tiny["cfg"])


@pytest.mark.moshi
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_model_of_another_shape_than_the_file_raises(tiny, device):
    from saplex.model.talker_build import build_talker

    cfg = tiny["cfg"] | {"device": device}
    with pytest.raises(RuntimeError, match=r"size mismatch for emb\.0\.weight"):  # one more code in every codebook
        build_talker("A", cfg | {"lm": TINY | {"card": 9}})
    with pytest.raises(KeyError, match=r"nothing explains \['depformer\.layers\.2\."):  # a layer the file lacks
        build_talker("A", cfg | {"lm": TINY | {"depformer_num_layers": 3}})
    with pytest.raises(KeyError, match=r"nothing explains \[\], .* unexpected keys \['depformer\.layers\.1\."):
        build_talker("A", cfg | {"lm": TINY | {"depformer_num_layers": 1}})  # a layer the model lacks


@pytest.mark.moshi
def test_the_text_input_reads_the_table_or_the_control_rows_and_gives_zero_for_no_input(tiny):
    import torch

    from saplex.model.talker_build import build_talker

    lm, _ = build_talker("A", tiny["cfg"])
    module = lm.text_emb
    with torch.no_grad():
        module.control += 1  # training moves the control rows away from the rows of the table
        assert torch.equal(module.table, tiny["qwen"])  # and leaves the table as it was
        found = module(torch.tensor([[-1, 0, 29, 30, 46, 47, 63]]))
        rows = torch.stack([tiny["qwen"][i] for i in (0, 0, 29)] + [module.control[0], module.control[16]])
        expected = module.proj(torch.cat([rows, tiny["qwen"][[47, 63]]]))
    assert found.shape == (1, 7, TINY["dim"])
    assert not found[0, 0].any() and found[0, 1].any()
    assert torch.equal(found[0, 1:], expected[1:])


@pytest.mark.moshi
def test_frame_times_steps_the_talker_with_the_forced_token_after_the_stand_in(tiny, monkeypatch):
    import torch

    from saplex.model import talker_bench
    from saplex.model.talker_build import build_talker

    events, clock = [], [0]  # no GPU and no time here: step n of the stand-in takes 100 n, step n of the talker n

    def read():
        events.append("clock")
        return clock[0]

    def lasting(name, ticks, step):
        def timed(*arguments):
            events.append(name)
            clock[0] += ticks * events.count(name)
            return step(*arguments)

        return timed

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(talker_bench, "time", SimpleNamespace(perf_counter=read))
    monkeypatch.setattr(talker_bench.LMGen, "step", lasting("talker", 1, talker_bench.LMGen.step))
    torch.manual_seed(0)
    lm, _ = build_talker("D", tiny["cfg"])
    lm.eval()
    fed = []
    lm.text_emb.register_forward_hook(lambda module, arguments, output: fed.append(arguments[0].item()))
    stub = talker_bench.ThinkerStub(STUB, 5000, lm.context, "cpu")
    held = sum(tensor.numel() * tensor.element_size() for tensor in vars(stub).values() if torch.is_tensor(tensor))
    assert held == 5000
    stub.step = lasting("stub", 100, stub.step)

    # The 4 warm-up frames are left out, and each clock is read after a synchronize.
    assert talker_bench.frame_times(lm, 6, CONTROL.start, stub) == (
        [5, 6, 7, 8, 9, 10],
        [500, 600, 700, 800, 900, 1000],
    )
    assert events == ["sync", "clock", "stub", "sync", "clock", "talker", "sync", "clock"] * 10
    assert stub.frame == talker_bench.WARMUP + 6
    # The first frame reads moshi's start token, every later one the token that was forced in the frame before.
    assert fed == [TINY["text_card"]] + [CONTROL.start] * (talker_bench.WARMUP + 5)
    assert talker_bench.frame_times(lm, 2, CONTROL.start) == ([15, 16], [0, 0])
    assert events[80:] == ["sync", "clock", "clock", "talker", "sync", "clock"] * 6
    assert stub.frame == talker_bench.WARMUP + 6


@pytest.mark.moshi
def test_measure_keeps_each_of_its_three_rows_and_a_row_without_memory_says_so(tiny, monkeypatch):
    import torch
    from moshi.modules.lora import LoRALinear

    from saplex.model import talker_bench
    from saplex.model.talker_build import build_talker
    from saplex.model.talker_report import speed

    gib = 2**30
    answers = {  # there is no GPU here: 8 GiB of which 2 are free, and peaks of 3 and 4 GiB
        "synchronize": None,
        "empty_cache": None,
        "reset_peak_memory_stats": None,
        "max_memory_allocated": 3 * gib,
        "max_memory_reserved": 4 * gib,
        "mem_get_info": (2 * gib, 8 * gib),
    }
    for name, answer in answers.items():
        monkeypatch.setattr(torch.cuda, name, lambda answer=answer: answer)
    monkeypatch.setattr(talker_bench, "THINKER", STUB)
    names = [
        "D alone, LoRA not merged",
        "D alone, LoRA merged",
        "D with LoRA merged, next to the stand-in for the thinker",
    ]
    head = {"run": "r", "frames": 3, "warmup": 4, "gpu": "none", "torch": "2", "total": 8 * gib}
    head["seconds"] = {"verify": 1, "build": 1, "job": 3}

    def measured():
        """The rows for a new tiny D, and after each row: the names so far and whether the LoRA is still unmerged."""
        torch.manual_seed(0)
        lm, _ = build_talker("D", tiny["cfg"])
        lm.eval()
        saved = []

        def save(rows):
            saved.append(([row["name"] for row in rows], any(isinstance(m, LoRALinear) for m in lm.modules())))

        return talker_bench.measure(lm, 3, CONTROL.start, 5000, save), saved

    rows, saved = measured()
    assert saved == [(names[:1], True), (names[:2], False), (names, False)]
    assert [(len(row["talker"]), row["stub"] and len(row["stub"])) for row in rows] == [(3, None), (3, None), (3, 3)]
    assert all((row["allocated"], row["reserved"], row["used"]) == (3 * gib, 4 * gib, 6 * gib) for row in rows)
    table = speed(head | {"rows": rows}, 8, 64).splitlines()[4:]
    assert [line.split(" | ")[0] for line in table] == [f"| {name}" for name in names]
    assert all(line.endswith(" | 3.00 | 4.00 | 6.00 |") for line in table) and table[1].split(" | ")[2] == "-"

    def full(*arguments):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 112.00 GiB.")

    monkeypatch.setattr(talker_bench, "ThinkerStub", full)
    rows, saved = measured()
    assert [len(kept) for kept, _ in saved] == [1, 2, 3] and "error" not in rows[0] | rows[1]
    assert rows[2] == {"name": names[2], "error": "CUDA out of memory. Tried to allocate 112.00 GiB."}
    assert speed(head | {"rows": rows}, 8, 64).splitlines()[6] == f"| {names[2]} | {rows[2]['error']} | | | | |"
