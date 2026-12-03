"""Tests of the text that `scripts/measure_talker.py` writes into the report of M0-13. Plain Python."""

import json
from pathlib import Path

import pytest

from saplex.model.talker_report import key_tables, section, speed, spend

GIB = 2**30
RESULT = {  # what the measurement job returns: frame times in seconds, memory in bytes
    "run": "20261203T101500Z",
    "frames": 100,
    "warmup": 4,
    "gpu": "NVIDIA H200",
    "torch": "2.8.0+cu128",
    "total": 140 * GIB,
    "seconds": {"verify": 30.4, "build": 61.2, "job": 131.6},
    "rows": [
        {
            "name": "D alone",
            "seconds": 6.0,
            "talker": [frame / 1000 for frame in range(1, 101)],  # 1 ms to 100 ms: 5.05 s
            "stub": None,
            "allocated": 16 * GIB,
            "reserved": 17 * GIB + GIB // 2,
            "used": 18 * GIB,
        },
        {
            "name": "D next to the stand-in",
            "seconds": 20.0,
            "talker": [0.04] * 100,
            "stub": [0.02] * 99 + [0.03],
            "allocated": 128 * GIB,
            "reserved": 129 * GIB,
            "used": 130 * GIB,
        },
        {"name": "D that did not fit", "seconds": 5.0, "error": "CUDA out of memory. Tried to allocate 52 GiB.\nmore"},
    ],
}


def test_section_replaces_what_stands_below_a_heading_up_to_the_next_of_its_level():
    report = "# Report\n\nIntro.\n\n## Key tables\n\nold\n\n### Candidate A\n\nold\n\n## Commands\n\nkept\n"
    assert section(report, "## Key tables", "### Candidate A\n\nnew\n\n") == (
        "# Report\n\nIntro.\n\n## Key tables\n\n### Candidate A\n\nnew\n\n## Commands\n\nkept\n"
    )
    assert section(report, "## Commands", "new") == report.replace("kept", "new")  # the last section
    assert section("## Commands\n", "## Commands", "new\n") == "## Commands\n\nnew\n"  # an empty one
    assert section("## A\n## B\n\ntext\n", "## A", "new") == "## A\n\nnew\n\n## B\n\ntext\n"  # empty, with a next
    once = section(report, "## Key tables", "new")
    assert section(once, "## Key tables", "new") == once


def test_section_takes_the_heading_as_a_whole_line():
    report = "## Method\n\n### Speed and memory\n\nhow\n\n## Speed and memory\n\nold\n"
    assert section(report, "## Speed and memory", "new") == report.replace("old", "new")


def test_section_raises_without_the_heading():
    with pytest.raises(ValueError, match="no heading '## Speed and memory'"):
        section("## Speed\n\ntext\n", "## Speed and memory", "new")


def test_key_tables_has_the_counts_and_the_table_of_every_candidate():
    checkpoint = {
        "out_norm.alpha": (1, 1, 4),
        "text_emb.weight": (21, 4),
        "depformer_text_emb.weight": (21, 2),
        "linears.0.weight": (8, 2),
        "emb.0.weight": (9, 4),
        "emb.1.weight": (9, 4),
        "transformer.layers.0.norm1.alpha": (1, 1, 4),
        "transformer.layers.9.norm1.alpha": (1, 1, 4),
    }
    parts = key_tables(checkpoint, (64, 6), "0f" * 32, 17).split("### Candidate ")
    assert [part[0] for part in parts[1:]] == ["A", "B", "C", "D"]
    assert parts[0] == (
        "The Qwen table `thinker.model.embed_tokens.weight` has the shape `[64, 6]`. The SHA-256 of its bytes in the "
        f"file is\n`{'0f' * 32}`.\n\n"
    )
    assert parts[1].startswith(
        "A\n\nThe model has 11 keys: 4 copied, 6 new, 1 zero. 3 keys of the checkpoint are discarded.\n\n"
        "| Key of the model | Keys | Class | Trained | Key of the checkpoint | Shape | Values |\n"
    )
    assert "| - | 1 | discarded | no | `transformer.layers.9.norm1.alpha` | `[1, 1, 4]` | 4 |\n" in parts[1]
    assert parts[4].startswith(
        "D\n\nThe model has 12 keys: 5 copied, 6 new, 1 zero. 2 keys of the checkpoint are discarded.\n\n"
    )
    layers = "`transformer.layers.{0,9}.norm1.alpha`"
    assert f"| {layers} | 2 | copied | no | {layers} | `[1, 1, 4]` | 8 |\n" in parts[4]
    assert parts[1].endswith("|\n\n") and parts[4].endswith("|\n")  # one empty line between two candidates


def test_speed_gives_the_run_and_one_row_for_each_measurement():
    lines = speed(RESULT, 8, 64).splitlines()
    assert lines[0] == (
        "Run `20261203T101500Z`: 100 frames in each row after 4 warm-up frames, on one NVIDIA H200 with 140.00 GiB, "
        "torch 2.8.0+cu128, 8 cores and 64 GiB of host memory. `verify` took 30 s, building D 61 s and the whole job "
        "132 s."
    )
    assert lines[1] == "" and lines[2].count("|") == lines[3].count("|") == 7
    assert lines[4:] == [
        "| D alone | 50.0 / 90.0 / 99.0 / 100.0 | - | 16.00 | 17.50 | 18.00 |",
        "| D next to the stand-in | 40.0 / 40.0 / 40.0 / 40.0 | 20.0 / 20.0 / 20.0 / 30.0 | 128.00 | 129.00 | 130.00 |",
        "| D that did not fit | CUDA out of memory. Tried to allocate 52 GiB. | | | | |",
    ]
    few = RESULT["rows"][1] | {"talker": [0.03, 0.02, 0.02], "stub": [0.08]}  # nearest-rank: never above the maximum
    assert speed(RESULT | {"rows": [few]}, 8, 64).splitlines()[4].split(" | ")[1:3] == [
        "20.0 / 30.0 / 30.0 / 30.0",
        "80.0 / 80.0 / 80.0 / 80.0",
    ]


def test_spend_gives_the_cost_and_the_time_of_a_longer_run():
    # 5.05 s + 4 s + 2.01 s in the measured frames; the other 120.54 s do not grow with the number of frames
    assert spend(RESULT, 5.88 / 3600) == (
        "132 s in the job, $0.21 at $5.88 an hour: 30 s for verify, 61 s to build D, 11 s in the measured frames. "
        "A run of N frames takes about 121 + 0.111 N seconds in the job."
    )


def test_the_report_holds_the_key_tables_that_the_code_gives_for_the_real_checkpoint():
    root = Path(__file__).parents[2]
    fixture = json.loads((root / "tests" / "fixtures" / "llm_jp_moshi_v1_keys.json").read_text(encoding="utf-8"))
    checkpoint = {name: tuple(shape) for name, shape in fixture["checkpoint"].items()}
    tables = key_tables(checkpoint, tuple(fixture["table"]), fixture["sha256"], 17)
    report = (root / "docs" / "reports" / "M0-13-talker-keys.md").read_text(encoding="utf-8")
    assert section(report, "## Key tables", tables) == report
