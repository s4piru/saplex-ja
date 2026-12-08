"""Tests of `saplex.cloud.paper` with stand-ins for the child process, the volume and the engine. CPU only."""

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import replay

from saplex.cloud import paper, upstream, volume
from saplex.stream import Spec

SPEC = Spec.from_first_id()


@pytest.fixture
def child(monkeypatch):
    """The authors' Python is not started: `ran` gets the command and the environment, and the child prints "done"."""
    ran = []

    def run(command, env, log, deadline):
        ran.append((list(map(str, command)), env, deadline))
        log.write("done\n")

    monkeypatch.setattr(upstream, "environment", lambda work: {"HF_HUB_OFFLINE": "1"})
    monkeypatch.setattr(upstream, "run", run)
    return ran


def test_call_runs_this_module_in_the_authors_python_with_our_sources(child):
    printed, rows = paper.call("pack", {"folder": "/runs/x"}, 99.0)
    ((command, env, deadline),) = child
    assert command == [str(upstream.BIN / "python"), "-m", "saplex.cloud.paper", "pack", '{"folder": "/runs/x"}']
    assert env == {"HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root"} and deadline == 99.0
    assert (printed, rows) == ("done\n", [])


def test_call_raises_the_end_of_what_a_failed_child_printed(child, monkeypatch):
    def run(command, env, log, deadline):
        log.write("x" * 5000 + "Traceback: no such file\n")
        log.flush()
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(upstream, "run", run)
    with pytest.raises(RuntimeError, match="answer failed:\nx+Traceback: no such file") as error:
        paper.call("answer", {}, 99.0)
    assert len(str(error.value)) < 4100


def test_call_samples_the_device_while_the_child_runs(child, monkeypatch):
    class Sampling:
        def __init__(self, cache):
            assert cache.name == "inductor"

        def __enter__(self):
            return [[0.0, 7], [0.5, 9]]

        def __exit__(self, *error):
            assert len(child) == 1  # the child ran inside the block

    monkeypatch.setattr(upstream, "sampling", Sampling)
    assert paper.call("answer", {}, 99.0, sampled=True)[1] == [[0.0, 7], [0.5, 9]]


def test_pack_models_names_the_files_of_the_runs_and_returns_what_the_child_packed(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "RUNS_MOUNT", str(tmp_path))
    (tmp_path / "M1-14/run/train").mkdir(parents=True)
    (tmp_path / "M1-14/run/result.json").write_text('{"reached": {"warmup": 500, "main": 6000}}', encoding="utf-8")
    (tmp_path / "M1-14/run/train/prefixes.json").write_text('{"a000": {"fed": [1], "codes": [[2]]}}', encoding="utf-8")
    (tmp_path / "persona.txt").write_text("サプです。\n", encoding="utf-8")
    calls = []

    def call(action, args, deadline):
        calls.append((action, args, deadline))
        return f'loading\n{paper.MARK}{{"data/a.npy": "0f"}}\n', []

    monkeypatch.setattr(paper, "call", call)
    out = tmp_path / "M2-07/now"
    asked = (out, "M2-06/run", "M1-14/run", "M1-14/run/train", tmp_path / "persona.txt", "t.yaml", "c.json", 5.0)
    files = paper.pack_models(*asked)
    assert files == {"data/a.npy": "0f"}
    checkpoints = [str(tmp_path / "M1-14/run" / phase / "checkpoint.pt") for phase in ("warmup", "main")]
    wanted = {"folder": str(out), "thinker": str(tmp_path / "M2-06/run/model.pt"), "talker": checkpoints}
    wanted |= {"prefix": {"fed": [1], "codes": [[2]]}, "persona": "サプです。", "config": "t.yaml", "canon": "c.json"}
    assert calls == [("pack", wanted, 5.0)]
    # A run that started from another one has no warm-up, and no checkpoint of it.
    (tmp_path / "M1-14/run/result.json").write_text('{"reached": {"warmup": 0, "main": 900}}', encoding="utf-8")
    paper.pack_models(*asked)
    assert calls[-1][1]["talker"] == checkpoints[1:]


def test_measure_adds_the_largest_sample_of_the_device_to_the_result_of_the_child(tmp_path, monkeypatch):
    out = tmp_path / "M2-07/now"

    def call(action, args, deadline, sampled):
        assert (action, sampled, deadline) == ("answer", True, 5.0)
        assert args == {"folders": ["M1-10/a"], "count": 2, "seconds": 48.0, "out": str(out)}
        (out / "result.json").write_text('{"open_seconds": 200.0, "rows": []}', encoding="utf-8")
        return "", [[0.0, 100_000, 1], [0.5, 120_500, 1], [1.0, 119_000, 1]]

    monkeypatch.setattr(paper, "call", call)
    result = paper.measure(out, ["M1-10/a"], 2, 48.0, 5.0)
    assert result == {"open_seconds": 200.0, "rows": [], "device_mib": 120_500}
    assert json.loads((out / "result.json").read_text(encoding="utf-8")) == result


def test_answer_replays_questions_of_the_dev_split_and_joins_their_numbers(tmp_path, monkeypatch):
    def record(name, split, fed, seconds):
        meta = types.SimpleNamespace(id=name, split=split)
        return {"meta": meta, "fed": np.array(fed), "audio": (name, seconds)}

    turn = [SPEC.ss, SPEC.pad, SPEC.se, SPEC.epad, 5, 6, SPEC.ss]
    records = [record("s-1", "dev", turn, 1.0), record("s-2", "train", turn, 1.0)]
    records += [
        record("s-3", "dev", [SPEC.ss, SPEC.se, 5, SPEC.ss, SPEC.se, 6, SPEC.ss], 1.0),
        record("s-4", "dev", turn, 3.0),
    ]

    def read(file, dtype, always_2d):  # two channels at 24 kHz: the user at 0.25, the agent at 0.5
        name, seconds = file.getvalue()
        return np.tile(np.float32([0.25, 0.5]), (int(24000 * seconds), 1)), 24000

    replayed = []

    def main(arguments):
        replayed.append(arguments)
        numbers = {"open_seconds": 200.0, "conversations": [{"text": "あ", "frames": 25}, {"text": "い", "frames": 25}]}
        Path(arguments[4]).write_text(json.dumps(numbers), encoding="utf-8")

    (tmp_path / "runs/M1-10/a/shards").mkdir(parents=True)
    (tmp_path / "runs/M1-10/a/shards/0.tar").touch()
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(volume, "RUNS_MOUNT", str(tmp_path / "runs"))
    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(read=read))
    monkeypatch.setitem(sys.modules, "saplex.datagen.shards", types.SimpleNamespace(read_shard=lambda shard: records))
    monkeypatch.setattr("saplex.cloud.japanese.vocabulary", lambda: {5: "は".encode(), 6: "い".encode()})
    monkeypatch.setattr("io.BytesIO", lambda data: types.SimpleNamespace(getvalue=lambda: data))
    monkeypatch.setattr(replay, "main", main)
    paper.answer(["M1-10/a"], 2, 2.0, str(tmp_path / "out"))

    files = [str(tmp_path / "out" / name) for name in ("question0.wav", "answer0.wav", "question1.wav", "answer1.wav")]
    assert replayed == [["--engine", "paper_ja", "--pace", "--numbers", str(tmp_path / "out/numbers.json"), *files]]
    first, second = (replay.read_wav(file) for file in files[::2])
    assert first.size == second.size == 48000  # the conversation of 2 s: the user's channel, filled up or cut
    assert set(first[:24000]) == {0.25} and not first[24000:].any() and set(second) == {0.25}
    result = json.loads((tmp_path / "out/result.json").read_text(encoding="utf-8"))
    assert result["open_seconds"] == 200.0
    assert result["rows"] == [
        {"record": "s-1", "se": 2, "wanted": "はい", "text": "あ", "frames": 25},
        {"record": "s-4", "se": 2, "wanted": "はい", "text": "い", "frames": 25},
    ]


def test_compare_counts_the_kana_that_the_recognizer_heard_differently(monkeypatch):
    monkeypatch.setattr(
        "saplex.text.kana.to_kana", lambda text: text.replace("AI", "エーアイ").replace("サブ", "サプ")[:-1]
    )
    rows = [{"record": "s-1", "text": "サプというエーアイです。"}, {"record": "s-2", "text": "二十です。"}]
    result = paper.compare(rows, ["サブというAIです。", "20ですよ。"])
    assert [row["kana"] for row in result["rows"]] == [[0, 11], [1, 4]] and result["kana"] == [1, 15]
    assert result["rows"][1] == {"record": "s-2", "text": "二十です。", "heard": "20ですよ。", "kana": [1, 4]}


def test_the_child_packs_with_the_system_turn_as_the_prompt(monkeypatch, capsys):
    packed = []
    monkeypatch.setattr("saplex.serve.engines.paper_ja.pack", lambda **args: packed.append(args) or {"a": "0f"})
    paper.main("pack", {"folder": "/runs/x", "persona": "サプです。"})
    assert packed == [{"folder": "/runs/x", "prompt": "<|im_start|>system\nサプです。<|im_end|>\n"}]
    assert capsys.readouterr().out == paper.MARK + '{"a": "0f"}\n'


def test_evaluate_runs_the_engine_over_the_items_in_the_child(child, tmp_path, monkeypatch):
    def run(command, env, log, deadline):
        child.append(json.loads(command[-1]))
        (tmp_path / "result.json").write_text('{"E3": {"items": 2}}', encoding="utf-8")

    monkeypatch.setattr(upstream, "run", run)
    assert paper.evaluate(tmp_path, ["M1-10/a"], 2, 1, 99.0) == {"E3": {"items": 2}}
    asked = {"folders": ["M1-10/a"], "count": 2, "paused": 1, "out": str(tmp_path), "barged": 0, "plain": ""}
    asked |= {"backs": 0, "bank": "", "monologues": 0}
    assert child == [asked]
    ran = []
    monkeypatch.setitem(replay.ENGINES, "paper_ja", lambda: "the engine")
    monkeypatch.setattr("saplex.eval.run.main", lambda engine, **args: ran.append((engine, args)))
    paper.main("evaluate", child[0])
    assert ran == [("the engine", child[0])]
