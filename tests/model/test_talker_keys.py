"""Tests of the talker key audit (docs/spec/05-talker.md, "Build and key audit").

The classification is plain Python and runs on the names and shapes of the real checkpoint, which
`scripts/measure_talker.py::keys` read from the model volume into `tests/fixtures/llm_jp_moshi_v1_keys.json`.
"""

import hashlib
import json
from collections import Counter
from math import prod
from pathlib import Path

import pytest

from saplex.model.talker_keys import classify, sha256, shapes, table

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


def test_a_renamed_key_of_the_checkpoint_raises():
    renamed = {"out_norm.gamma" if name == "out_norm.alpha" else name: shape for name, shape in CHECKPOINT.items()}
    with pytest.raises(KeyError, match=r"out_norm\.gamma: no rule explains"):
        classify("D", renamed, QWEN, 17)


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
    }
    text = json.dumps(header).encode()
    path = tmp_path / "model.safetensors"
    path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(12) + b"abcd")
    assert shapes(path) == {"a.weight": (2, 3), "b": ()}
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
