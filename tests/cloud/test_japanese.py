"""Tests of the probe of the thinker's Japanese: everything that needs neither the thinker nor a provider.

The steps themselves run with a small random thinker in the entry point `check` of scripts/probe_japanese.py, which
needs the tokenizer of the model volume.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from saplex.cloud import japanese, volume
from saplex.text import charset

ROOT = Path(__file__).resolve().parents[2]
END = japanese.END
TOKENS = {
    0: "はい。".encode(),
    1: b"\xe3\x81",
    2: b"\x82",
    3: b"ok ",
    4: "你好".encode(),
    5: "　".encode(),
    6: "�".encode(),
}


def step(rows, seconds, **more):
    return {"rows": rows, "seconds": seconds, "batch": 32, "peak": 70 * 2**30, "tokens": 40 * rows, "cut": 1} | more


def replies(rows, seconds, written):
    return step(rows, seconds) | japanese.reply_numbers(TOKENS, written)


def result():
    """What `run` returns for a run with 32 clips, 32 messages and 32 questions."""
    asr = {"cer": 0.125, "distance": 50, "reference_chars": 400, "empty": 1, "with_digits": 2}
    asr |= {"audio_seconds": 160.0, "formats": {"32000 Hz, 1 ch": 30, "48000 Hz, 1 ch": 2}}
    asr |= {"references_with_digits": 0, "alone": 8, "same_alone": 7}
    plain = replies(32, 10.0, [[0, END]] * 30 + [[3, END], [0, 4, END]])
    return {
        "run": "20261203T120000Z",
        "gpu": "NVIDIA H200",
        "versions": {"torch": "2.8.0", "CUDA": "12.8"},
        "memory": {"weights": 59 * 2**30, "total": 140 * 2**30, "host": 66 * 2**30},
        "seconds": {"verify": 100.0, "load": 200.0, "job": 400.0},
        "asr": step(32, 20.0, **asr),
        "replies": replies(32, 40.0, [[0, END]] * 32),
        "questions": {"off": plain, "on": replies(32, 30.0, [[0, END]] * 32), "changed": 2},
        "decision": {"replies": 64, "disallowed": 2, "content_mask": "on"},
    }


@pytest.mark.parametrize(
    ("frames", "tokens"), [(1, 1), (50, 7), (100, 13), (248, 32), (249, 33), (299, 39), (300, 39), (3000, 390)]
)
def test_audio_tokens_are_the_vectors_that_the_audio_encoder_gives(frames, tokens):
    # Read from `get_audio_features` of transformers 5.12.1 for clips of these lengths; 3000 frames are 30 s at 13 Hz.
    assert japanese.audio_tokens(frames) == tokens


def test_prompts_are_what_the_chat_template_writes():
    # Compared once with `apply_chat_template` of the pinned tokenizer; the template is not in the repository.
    assert japanese.asr_prompt(2) == (
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_end|>"
        "Transcribe the Japanese audio into text.<|im_end|>\n<|im_start|>assistant\n"
    )
    assert japanese.chat_prompt("あなたは助手です。\n", "こんにちは") == (
        "<|im_start|>system\nあなたは助手です。\n<|im_end|>\n<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n"
    )


def test_spread_takes_rows_at_equal_distances():
    assert japanese.spread(list(range(200)), 32) == list(range(0, 192, 6))
    assert japanese.spread(list(range(50)), 32) == list(range(32))
    assert japanese.spread([1, 2, 3], 32) == [1, 2, 3]


def test_batch_size_follows_from_the_memory_of_the_first_batch():
    gib = 2**30
    assert japanese.batch_size(80 * gib, 4 * gib, 8, 32) == 32  # 128 rows would fit
    assert japanese.batch_size(80 * gib, 40 * gib, 8, 32) == 12  # 8 rows * 80% of 80 GiB / 40 GiB
    assert japanese.batch_size(1 * gib, 40 * gib, 8, 32) == 1
    assert japanese.batch_size(0, 0, 8, 32) == 32  # no GPU: nothing was measured


def test_batched_writes_a_batch_that_the_gpu_does_not_hold_in_halves(monkeypatch):
    class Full(Exception):
        pass

    sizes, emptied = [], []
    cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: emptied.append(sizes[-1]))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, OutOfMemoryError=Full))

    def write(rows):
        sizes.append(len(rows))
        if len(rows) > 10:
            raise Full
        return [[row, END] for row in rows]

    ids, numbers = japanese.batched(list(range(30)), write, time.time() + 60)
    assert [row[0] for row in ids] == list(range(30)) and numbers["batch"] == 8
    assert sizes == [8, 22, 16, 8, 8, 6] and emptied == [22, 16]  # the later batches stay small
    with pytest.raises(Full):  # one row alone does not fit: nothing is left to halve
        japanese.batched(list(range(9)), lambda rows: write(rows * 11), time.time() + 60)


def test_batched_writes_the_first_rows_and_then_whole_batches(monkeypatch):
    # `batched` asks torch for the GPU alone; make setup installs no torch, so a stand-in says there is none.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    sizes = []

    def write(rows):
        sizes.append(len(rows))
        return [[row, END, japanese.PAD] if row % 3 else [row] * 3 for row in rows]

    ids, numbers = japanese.batched(list(range(50)), write, time.time() + 60)
    assert sizes == [8, 32, 10] and [row[0] for row in ids] == list(range(50))
    assert numbers | {"seconds": 0} == {"rows": 50, "seconds": 0, "batch": 32, "peak": 0, "tokens": 117, "cut": 17}
    # The step of a smoke run: no batch of 32 rows is written, so none is reported.
    assert japanese.batched(list(range(32)), write, time.time() + 60)[1]["batch"] == 24 and sizes[3:] == [8, 24]
    assert japanese.batched(list(range(5)), write, time.time() + 60)[1]["batch"] == 5

    # The rows of another model end and are filled with its ids.
    numbers = japanese.batched(list(range(50)), lambda rows: [[7, 106, 0], [7, 7, 7]] * (len(rows) // 2), 2e9, 106, 0)[
        1
    ]
    assert (numbers["tokens"], numbers["cut"]) == (125, 25)
    with pytest.raises(TimeoutError):
        japanese.batched(list(range(50)), write, time.time() - 1)
    assert sizes[6:] == []  # the deadline is read before every batch

    def slow(rows):  # the first batch ends after the deadline
        monkeypatch.setattr(time, "time", lambda: deadline + 1)
        return write(rows)

    deadline = time.time() + 60
    with pytest.raises(TimeoutError):
        japanese.batched(list(range(50)), slow, deadline)
    assert sizes[6:] == [8]


def test_content_mask_bans_what_the_mask_does_not_allow():
    pytest.importorskip("torch")
    banned = japanese.content_mask(TOKENS)
    assert banned([]).shape == (japanese.ROWS,)
    assert [row for row in range(8) if not banned([0])[row]] == [0, 1]  # between two characters
    assert [row for row in range(8) if not banned([0, 1])[row]] == [2]  # inside あ
    assert not banned([0])[END] and banned([0, 1])[END]
    assert banned([0, END, 1])[1].item() is False  # a row that has ended is read up to its end


def test_verify_compares_the_files_of_the_thinker_with_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "MOUNT", str(tmp_path))
    monkeypatch.setattr(volume, "HF_HOME", f"{tmp_path}/huggingface")
    files = {"config.json": b"{}", "model-00001-of-00015.safetensors": b"weights"}
    records = {"huggingface/hub/models--other/snapshots/1/config.json": {"size": 1, "sha256": "00"}}
    japanese.snapshot().mkdir(parents=True)
    for name, data in files.items():
        (japanese.snapshot() / name).write_bytes(data)
        path = str((japanese.snapshot() / name).relative_to(tmp_path))
        records[path] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    lock = tmp_path / "models.json"
    lock.write_text(json.dumps(records), encoding="utf-8")
    japanese.verify(lock, weights=True)  # the record of another repository is not read

    (japanese.snapshot() / "model-00001-of-00015.safetensors").write_bytes(b"other weights")
    japanese.verify(lock, weights=False)
    with pytest.raises(RuntimeError, match=r"model-00001-of-00015\.safetensors: sha256 is"):
        japanese.verify(lock, weights=True)
    (japanese.snapshot() / "config.json").unlink()
    with pytest.raises(RuntimeError, match=r"config\.json: missing"):
        japanese.verify(lock, weights=False)
    # Another repository of the volume is compared in the same way.
    other = volume.snapshot("google/gemma-4-31B-it")
    other.mkdir(parents=True)
    (other / "config.json").write_bytes(b"{}")
    with pytest.raises(RuntimeError, match="has no record below huggingface/hub/models--google--gemma-4-31B-it"):
        japanese.verify(lock, weights=False, repo="google/gemma-4-31B-it")
    records[str((other / "config.json").relative_to(tmp_path))] = {
        "size": 2,
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    lock.write_text(json.dumps(records), encoding="utf-8")
    japanese.verify(lock, weights=False, repo="google/gemma-4-31B-it")
    lock.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="has no record below huggingface/hub/models--Qwen--Qwen3-Omni"):
        japanese.verify(lock, weights=False)


def test_vocabulary_is_read_from_the_snapshot_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "HF_HOME", f"{tmp_path}/huggingface")
    japanese.snapshot().mkdir(parents=True)
    (japanese.snapshot() / "vocab.json").write_text(json.dumps({"ok": 0, "!": 1}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="the vocabulary has"):
        japanese.vocabulary()  # two tokens are not the vocabulary that the mask was worked out on
    monkeypatch.setattr(japanese.mask, "CENSUS", japanese.mask.census({0: b"ok", 1: b"!"}))
    assert japanese.vocabulary() == {0: b"ok", 1: b"!"}


def test_audio_reads_the_longest_clip_first_and_refuses_another_file(tmp_path, monkeypatch):
    monkeypatch.setattr(japanese, "decode", lambda data: (data.decode(), 32000 if data == b"long" else 48000, 1))
    (tmp_path / "clips").mkdir()
    clips = {}
    for name, data, ms in (("a.mp3", b"short", 1500), ("b.mp3", b"long", 9000), ("c.mp3", b"middle", 4000)):
        (tmp_path / "clips" / name).write_bytes(data)
        clips[name] = {"sha256": hashlib.sha256(data).hexdigest(), "duration_ms": ms}
    waves, formats = japanese.audio(tmp_path, clips)
    assert list(waves.items()) == [("b.mp3", "long"), ("c.mp3", "middle"), ("a.mp3", "short")]
    assert formats == {"32000 Hz, 1 ch": 1, "48000 Hz, 1 ch": 2}
    (tmp_path / "clips" / "c.mp3").write_bytes(b"another clip")
    with pytest.raises(RuntimeError, match=r"c\.mp3 is not the clip of the manifest"):
        japanese.audio(tmp_path, clips)


def test_stand_in_clips_are_read_like_the_clips_of_the_data_volume(tmp_path):
    pytest.importorskip("soundfile")
    pytest.importorskip("soxr")
    clips = japanese.stand_in_clips(tmp_path, 3)
    waves, formats = japanese.audio(tmp_path, clips)
    assert formats == {"32000 Hz, 1 ch": 2, "48000 Hz, 1 ch": 1}
    # 16,000 samples a second, whatever the rate of the file; an MP3 file is some frames longer than its samples.
    assert [round(len(waves[name]) / 1600) for name in sorted(clips)] == [15, 22, 29]
    assert set(json.loads((tmp_path / "references.json").read_text(encoding="utf-8"))) == set(clips)


def test_reply_numbers_count_the_replies_of_a_step():
    written = [[0, END], [0, 5, END], [3, 0], [0, 4, END], [0, 1], [END], [0, END, 3, 4], [0, 6, END], [1, 0, 1]]
    assert [japanese.text(TOKENS, ids) for ids in written] == [
        "はい。",
        "はい。　",
        "ok はい。",
        "はい。你好",
        "はい。�",
        "",
        "はい。",
        "はい。�",
        "�はい。�",
    ]
    numbers = japanese.reply_numbers(TOKENS, written)
    # A reply that was cut inside あ is counted without the open character: it has no disallowed one.
    counted = ["はい。", "はい。　", "ok はい。", "はい。你好", "はい。", "", "はい。", "はい。�", "はい。"]
    assert numbers == charset.reply_stats(counted) | {
        "blanks_only": 1,  # the ideographic space
        "invalid": 2,  # the two replies cut inside あ, each once; not the one whose token spells U+FFFD
        "empty": 1,
    }
    assert (numbers["replies"], numbers["disallowed"], numbers["chinese"]) == (9, 4, 1)
    alone = japanese.reply_numbers(TOKENS, [[1]])  # an open character alone is not an empty reply
    assert (alone["disallowed"], alone["invalid"], alone["empty"]) == (0, 1, 0)


def test_decision_counts_the_replies_of_step_2_and_step_3_without_the_mask():
    step2 = {"replies": 200, "disallowed": 3}
    assert japanese.decision(step2, {"replies": 50, "disallowed": 2}) == {
        "replies": 250,
        "disallowed": 5,  # 2.0%
        "content_mask": "off",
    }
    assert japanese.decision(step2, {"replies": 50, "disallowed": 3})["content_mask"] == "on"


def test_price_is_the_sum_over_the_host():
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    assert 3600 * japanese.price(prices, 8, 96, "H200") == pytest.approx(4.99 + 8 * 0.0473 + 96 * 0.008)
    assert 3600 * japanese.price(prices, 4, 8) == pytest.approx(4 * 0.0473 + 8 * 0.008)


def test_estimate_scales_the_steps_and_keeps_the_rest():
    # 400 s, of which the steps took 20 + 40 + 10 + 30 s for 32 rows each.
    assert japanese.estimate(result(), 32, 32, 32) == pytest.approx(400)
    assert japanese.estimate(result(), 200, 200, 50) == pytest.approx(300 + (20 + 40) * 200 / 32 + (10 + 30) * 50 / 32)


def test_render_writes_the_tables_of_the_report():
    section = japanese.render(result(), 6.14 / 3600, (200, 200, 50))
    assert section.startswith("Run `20261203T120000Z` on NVIDIA H200: torch 2.8.0, CUDA 12.8. The job took 400 s, ")
    assert (
        "which is $0.68 at the price of its container. GPU memory: 140.0 GiB, of which the weights hold 59.0 GiB."
        in section
    )
    for line in (
        "| Thinker loaded | 200.0 |  |  |  |  |  |",
        "| Step 1, transcripts | 20.0 | 32 | 32 | 1280 | 1 | 70.0 |",
        "| Sample rate and channels | 32000 Hz, 1 ch: 30, 48000 Hz, 1 ch: 2 |",
        "| Character error rate | 12.50% |",
        "| Clips of the first batch with the same transcript alone | 7 of 8 |",
        "| With a disallowed character | 0 (0.0%) | 2 (6.2%) | 0 (0.0%) |",
        "| With Chinese text | 0 (0.0%) | 1 (3.1%) | 0 (0.0%) |",
        "| Class `latin` | 0 | 1 | 0 |",
        "| Most frequent disallowed characters |  | `o` 1, `k` 1, U+0020 1, `你` 1 |  |",
        "| Questions with another reply when the mask is on | 2 of 32 |",
        "| Of these, with a disallowed character | 2 (3.1%) |",
        "| Default of `content_mask` by the rule of design-plan 4.4 | on |",
    ):
        assert line + "\n" in section
    assert section.endswith("questions) takes about 738 s, which is $1.26.\n")
    assert "full run" not in japanese.render(result(), 6.14 / 3600)
    assert " on a CPU, with stand-ins for the thinker and the clips: " in japanese.render(result() | {"gpu": None}, 0)


def test_shown_names_a_character_that_a_table_cell_cannot_hold():
    assert [japanese.shown(c) for c in "a你 　|`\n"] == [
        "`a`",
        "`你`",
        "U+0020",
        "U+3000",
        "U+007C",
        "U+0060",
        "U+000A",
    ]


def test_fill_replaces_one_section():
    report = "# Report\n\n## Smoke run\n\nNot run yet.\n\n## Results\n\nOld.\n\n### Tables\n\n## Decisions\n\nNone.\n"
    assert japanese.fill(report, "## Results", "New.\n") == (
        "# Report\n\n## Smoke run\n\nNot run yet.\n\n## Results\n\nNew.\n\n## Decisions\n\nNone.\n"
    )
    assert (
        japanese.fill("# Report\n\n## Results\n\nOld.\n", "## Results", "New.\n") == "# Report\n\n## Results\n\nNew.\n"
    )


@pytest.mark.parametrize("heading", ["## Smoke run", "## Results"])
def test_the_report_has_the_tables_that_the_probe_fills(heading):
    def labels(section):
        return re.findall(r"^\| ([^|]*) \|", section, flags=re.M)

    report = (ROOT / "docs" / "reports" / "M0-12-japanese.md").read_text(encoding="utf-8")
    mine = report.partition(heading + "\n")[2].partition("\n## ")[0]
    assert labels(mine) == labels(japanese.render(result(), 0))
    # `fill` keeps the report but for that section.
    filled = japanese.fill(report, heading, "New.\n")
    assert filled.replace(heading + "\n\nNew.\n", heading + "\n" + mine) == report


def test_the_image_of_the_script_installs_the_extra_thinker():
    pins = re.findall(r'"([A-Za-z_]+==[0-9.]+)"', (ROOT / "scripts" / "probe_japanese.py").read_text(encoding="utf-8"))
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pins and pins == re.findall(r'"([^"]+)"', project.partition("thinker = [")[2].partition("]")[0])
