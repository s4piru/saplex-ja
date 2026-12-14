"""Tests of `saplex.cloud.paper` with stand-ins for the child process, the volume and the engine. CPU only."""

import hashlib
import json
import subprocess
import sys
import time
import types
from contextlib import contextmanager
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


def test_record_names_the_folders_of_the_pack_and_the_head_on_the_volume_and_returns_the_sets_noted(monkeypatch):
    calls = []

    def call(action, args, deadline):
        calls.append((action, args, deadline))
        return f'{paper.MARK}["e11-sealed-voices"]\n', []

    monkeypatch.setattr(paper, "call", call)
    assert paper.record([{"set": "e11-sealed-voices"}], 4, "M7-D5/a", "M7-C2/p", "", 5.0) == ["e11-sealed-voices"]
    wanted = {"plan": [{"set": "e11-sealed-voices"}], "gate": 4, "run": "M7-D5/a", "pack": "/runs/M7-C2/p", "head": ""}
    assert calls == [("record", wanted, 5.0)]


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
    prompt = "<|im_start|>system\nサプです。<|im_end|>\n"
    assert packed == [{"folder": "/runs/x", "prompt": prompt, "ear": paper.student}]
    assert capsys.readouterr().out == paper.MARK + '{"a": "0f"}\n'


def test_the_ear_that_a_pack_is_folded_into_is_the_thinkers_encoder_made_the_student_of_the_runs(monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "saplex.cloud.ear", types.SimpleNamespace(tower=lambda: "the encoder"))
    adopt = lambda encoder, file: made.append((encoder, str(file)))  # noqa: E731
    monkeypatch.setitem(
        sys.modules, "saplex.train.ear_train", types.SimpleNamespace(adopt=adopt, BASE="M7-B5/run/a.pt")
    )
    monkeypatch.setattr("saplex.cloud.ear", sys.modules["saplex.cloud.ear"], raising=False)
    monkeypatch.setattr("saplex.train.ear_train", sys.modules["saplex.train.ear_train"], raising=False)
    assert paper.student() == "the encoder" and made == [("the encoder", "/runs/M7-B5/run/a.pt")]


@pytest.mark.upstream  # with the authors' loader of profiles, and yaml
def test_a_measured_pack_is_served_by_the_live_profile_with_its_thinker_and_the_md5_of_its_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "third_party" / "awaken" / "src")
    yaml = pytest.importorskip("yaml")
    from duplexaudio.serving.realtime.profile import load_profile

    file = tmp_path / "pack" / "checkpoints" / "thinker" / "model.pt"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"the thinker of a pack")
    (tmp_path / "run").mkdir()
    found = paper.profile(tmp_path / "pack", tmp_path / "run")
    assert found == tmp_path / "run" / "profile.yaml"
    live, made = (yaml.safe_load(path.read_text(encoding="utf-8")) for path in (replay.LIVE, found))
    assert made["thinker"].pop("ckpt") == str(file) and live["thinker"].pop("ckpt") != str(file)
    assert made["thinker"].pop("ckpt_md5") == hashlib.md5(b"the thinker of a pack").hexdigest()
    del live["thinker"]["ckpt_md5"]
    assert made == live  # the room tone, the talker, the decoding and the cap of the profile that is served
    loaded = load_profile(found)  # the authors' loader takes it: every key, every type
    assert loaded.thinker.ckpt == str(file) and loaded.frontend == load_profile(replay.LIVE).frontend


def test_the_child_profiles_the_step(monkeypatch):
    ran = []
    monkeypatch.setattr("saplex.cloud.profile_step.main", lambda **args: ran.append(args))
    paper.main("profile", {"out": "/runs/M7-A5/x", "variants": [{"name": "theirs"}]})
    assert ran == [{"out": "/runs/M7-A5/x", "variants": [{"name": "theirs"}]}]


def test_the_child_measures_the_head_beside_the_mouth(monkeypatch):
    ran = []
    monkeypatch.setattr("saplex.cloud.colocate.main", lambda **args: ran.append(args))
    paper.main("colocate", {"out": "/runs/M7-A6/x", "folder": "/runs/M6-06/inputs/ojt"})
    assert ran == [{"out": "/runs/M7-A6/x", "folder": "/runs/M6-06/inputs/ojt"}]


def test_evaluate_runs_the_engine_over_the_items_in_the_child(child, tmp_path, monkeypatch):
    def run(command, env, log, deadline):
        child.append(json.loads(command[-1]))
        (tmp_path / "result.json").write_text('{"E3": {"items": 2}}', encoding="utf-8")

    monkeypatch.setattr(upstream, "run", run)
    assert paper.evaluate(tmp_path, ["M1-10/a"], 2, 1, 99.0) == {"E3": {"items": 2}}
    asked = {"folders": ["M1-10/a"], "count": 2, "paused": 1, "out": str(tmp_path), "barged": 0, "plain": ""}
    asked |= {"backs": 0, "bank": "", "monologues": 0, "chains": None}
    assert child == [asked]
    ran = []
    monkeypatch.setitem(replay.ENGINES, "paper_ja", lambda: "the engine")
    monkeypatch.setattr("saplex.eval.run.main", lambda engine, **args: ran.append((engine, args)))
    paper.main("evaluate", child[0])
    assert ran == [("the engine", asked)]  # of the profile of the evaluations
    # The conversations of E11 run on the engine that is served, with its frame log.
    how = [{}, {"gap": 6}, {"floor": False}]
    paper.evaluate(tmp_path, ["M1-10/a"], 0, 0, 99.0, chains=[20, 5, how])
    assert child[1]["chains"] == [20, 5, how]
    monkeypatch.setattr("saplex.serve.engines.paper_ja.served", lambda profile, watch: (profile.name, watch))
    paper.main("evaluate", child[1])
    assert ran[1] == (("profile_ja_live.yaml", True), asked | {"count": 0, "paused": 0, "chains": [20, 5, how]})
    # A plan runs on the engine that is served too; the gate goes with it.
    plan = [{"set": "e11-ojt-m6", "how": {"nudge": 0}}, {"mode": "E3", "count": 5}]
    paper.evaluate(tmp_path, ["M1-10/a"], 0, 0, 99.0, plan=plan, gate=4)
    assert child[2] == asked | {"count": 0, "paused": 0, "plan": plan, "gate": 4}
    paper.main("evaluate", child[2])
    assert ran[2] == (("profile_ja_live.yaml", True), child[2])
    # With the head LoRA of a run: the engine with its head and the head pack of that LoRA, at real-time pace;
    # with a pack, on the profile that is written for its thinker.
    from saplex.eval.headed import Paced

    (tmp_path / "persona.txt").write_text("話し相手です。\n", encoding="utf-8")
    more = {"head": "M7-D3/run", "pack": "M7-C1/run", "persona": str(tmp_path / "persona.txt")}
    paper.evaluate(tmp_path, [], 0, 0, 99.0, plan=plan, **more)
    assert child[3] == asked | {"folders": [], "count": 0, "paused": 0, "plan": plan, "gate": None} | more
    monkeypatch.setattr(paper, "profile", lambda pack, out: f"the profile of {pack} in {out}")
    monkeypatch.setattr("saplex.serve.engines.paper_ja.head_pack", lambda profile, run: f"{run}/pack.pt of {profile}")
    served = lambda profile, watch, head=None: types.SimpleNamespace(profile=profile, watch=watch, head=head)  # noqa: E731
    monkeypatch.setattr("saplex.serve.engines.paper_ja.served", served)
    paper.main("evaluate", dict(child[3]))
    engine, args = ran[3]
    file = f"the profile of /runs/M7-C1/run in {tmp_path}"
    assert isinstance(engine, Paced) and (engine.profile, engine.watch, engine.head) == (file, True, True)
    assert engine.engine.head == "話し相手です。" and engine.head_pack == f"/runs/M7-D3/run/pack.pt of {file}"
    assert args == asked | {"folders": [], "count": 0, "paused": 0, "plan": plan, "gate": None}
    paper.main("evaluate", {key: value for key, value in child[3].items() if key != "head"} | {"head": ""})
    assert ran[4][0].profile == file and ran[4][0].head is None  # another pack alone: no head


def test_fdb_runs_the_served_engine_over_the_items_of_fdb_ja_frame_by_frame_with_the_runs_seed(
    child, tmp_path, monkeypatch
):
    from saplex.eval.fdb import CONFIG, adapters
    from saplex.serve.engines.base import StepOut

    items = [{"id": "smoke-qa-000", "seconds": 0.1}]
    (tmp_path / "items.json").write_text(json.dumps(items), encoding="utf-8")
    adapters.write_wav(tmp_path / "smoke-qa-000.wav", np.zeros(2400))
    paper.fdb(tmp_path / "items.json", tmp_path, tmp_path / "out", 99.0, pack="M7-C2/run", persona="/p.txt")
    asked = json.loads(child[0][0][-1])
    assert child[0][0][-2] == "fdb" and child[0][2] == 99.0
    assert asked == {
        "items": str(tmp_path / "items.json"),
        "folder": str(tmp_path),
        "out": str(tmp_path / "out"),
        "head": "",
        "pack": "M7-C2/run",
        "persona": "/p.txt",
    }
    events = []

    class Engine:
        frame_samples = 1920

        def open(self):
            events.append("open")

        def start(self, seed):
            events.append(("start", seed))

        def step(self, pcm):
            return StepOut(pcm=np.zeros(1920, np.float32), token=None, kind="none")

        def close(self):
            events.append("close")

    monkeypatch.setattr(paper, "profile", lambda pack, out: f"the profile of {pack}")
    monkeypatch.setattr(
        "saplex.serve.engines.paper_ja.served", lambda profile, watch: events.append(profile) or Engine()
    )
    paper.main("fdb", asked)
    assert events == ["the profile of /runs/M7-C2/run", "open", ("start", CONFIG["seeds"]["run"]), "close"]
    output = adapters.load(tmp_path / "out" / "smoke-qa-000.npz")
    assert output["times"] == [0.08, 0.16] and output["fed"] == 0.16  # two frames of 80 ms for 0.1 s of input


def test_cold_starts_the_worker_again_and_again_and_keeps_the_phases_of_every_start_as_it_goes(
    tmp_path, monkeypatch, capsys
):
    events, out = [], tmp_path / "M7-C7" / "run" / "starts.json"

    class Worker:
        def terminate(self):
            events.append("terminate")

        def wait(self):
            events.append("wait")

    def start(log):
        if len(events) == 8:
            log.write("Traceback: the device has no memory left\n")
            log.flush()
            raise RuntimeError("the server ended before it listened")
        log.write("warning of a library\ncold start: the thinker is in host memory at 61.5 s, 0.0 s of it compiling")
        log.write(" and 0.0 s capturing CUDA graphs\ncold start: the engine is open at 150.2 s, 31.0 s of it")
        log.write(" compiling and 4.5 s capturing CUDA graphs\nsteps: 25\n")
        log.flush()
        events.append("start")
        return Worker()

    @contextmanager
    def sampling(cache):
        assert cache.is_dir()
        yield [[0.0, 900, 1.0, 50, 20, 30, 0], [0.5, 96000, 9.0, 40, 30, 10, 0]]

    (tmp_path / "uptime").write_text("12.50 3.00\n")
    monkeypatch.setattr(upstream, "PROC", tmp_path)
    monkeypatch.setattr(upstream, "sampling", sampling)
    monkeypatch.setattr(upstream, "sample", lambda: [0.0, 0, 0, 7 + len(events)])
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    monkeypatch.setenv("MODAL_REGION", "us-east")
    monkeypatch.delenv("MODAL_CLOUD_PROVIDER", raising=False)
    before = time.time()
    with pytest.raises(RuntimeError, match="ended before it listened"):
        paper.cold(start, 3, out, lambda: events.append(json.loads(out.read_text(encoding="utf-8"))))
    found = json.loads(out.read_text(encoding="utf-8"))  # the third start failed: the two before it are kept
    assert events == ["start", "terminate", "wait", events[3], "start", "terminate", "wait", found]
    assert len(events[3]["starts"]) == 1 and events[3]["starts"] == found["starts"][:1]
    assert before <= found["body"] <= time.time() and found["body"] - found["booted"] == pytest.approx(12.5)
    assert found["container"] == {"TASK_ID": "ta-1", "REGION": "us-east", "CLOUD_PROVIDER": None}
    first, second = found["starts"]
    assert first.pop("listening_s") >= 0.0 and second.pop("listening_s") >= 0.0
    phases = [["the thinker is in host memory", 61.5, 0.0, 0.0], ["the engine is open", 150.2, 31.0, 4.5]]
    peak = {"gpu_mib": 96000, "cpu_s": 9.0, "used_kib": 50, "anon_kib": 30}
    assert first == {"phases": phases, "cached_kib": 7, "peak": peak}
    assert second == first | {"cached_kib": 11}
    assert capsys.readouterr().out == "Traceback: the device has no memory left\n\n"


def test_cold_with_the_head_ends_a_start_when_the_worker_says_its_head_is_built(tmp_path, monkeypatch):
    events, logs, out = [], [], tmp_path / "starts.json"
    said = "cold start: the {} at {} s, 1.0 s of it compiling and 0.0 s capturing CUDA graphs\n"

    class Worker:
        def poll(self):
            return None  # it serves on

        def terminate(self):
            events.append("terminate")

        def wait(self):
            pass

    def start(log):
        log.write(said.format("engine is open", 70.0))
        log.flush()
        logs.append(log)
        return Worker()

    def sleep(seconds):
        events.append(seconds)
        if len(events) % 3 == 2:  # the head is built behind the start, as the worker's lifespan builds it
            logs[-1].write(said.format("head is built", 101.0))
            logs[-1].flush()

    @contextmanager
    def sampling(cache):
        yield [[0.0, 900, 1.0, 50, 20, 30, 0]]

    (tmp_path / "uptime").write_text("12.50 3.00\n")
    monkeypatch.setattr(upstream, "PROC", tmp_path)
    monkeypatch.setattr(upstream, "sampling", sampling)
    monkeypatch.setattr(upstream, "sample", lambda: [0.0, 0, 0, 7])
    monkeypatch.setattr("time.sleep", sleep)
    found = paper.cold(start, 2, out, lambda: None, head=True)
    assert events == [0.5, 0.5, "terminate"] * 2  # each start waited for the line, then ended
    assert [start["phases"][-1] for start in found["starts"]] == [["the head is built", 101.0, 1.0, 0.0]] * 2


def test_live_starts_the_worker_visits_it_and_returns_its_lines_and_the_seconds_until_it_listened(monkeypatch):
    events = []

    class Worker:
        def terminate(self):
            events.append("terminate")

        def wait(self):
            events.append("wait")

    def start(log):
        log.write("warning of a library\ncold start: the engine is open at 190.0 s\n")
        log.write("steps: 2200, of 50.0 ms at the median\nconversation: end after 176.0 s\n")
        log.flush()
        return Worker()

    def call(action, args, deadline):
        events.append((action, args, deadline))
        return 'a line\nPACKED {"same": true, "long": {"tokens": 3}}\n', []

    monkeypatch.setattr(paper, "call", call)
    found = paper.live(start, ["M3-03/dev"], 8000, 9.0)
    assert events == [("visit", {"folders": ["M3-03/dev"], "port": 8000}, 9.0), "terminate", "wait"]
    assert found.pop("listening_s") >= 0.0
    assert found == {
        "same": True,
        "long": {"tokens": 3},
        "worker": [
            "cold start: the engine is open at 190.0 s",
            "steps: 2200, of 50.0 ms at the median",
            "conversation: end after 176.0 s",
        ],
    }

    monkeypatch.setattr(paper, "call", lambda *args: (_ for _ in ()).throw(RuntimeError("visit failed")))
    with pytest.raises(RuntimeError, match="visit failed"):
        paper.live(start, ["M3-03/dev"], 8000, 9.0)
    assert events[-2:] == ["terminate", "wait"]  # the worker never outlives the job


def test_visit_holds_a_long_conversation_and_three_short_ones_of_which_two_are_the_same(monkeypatch, capsys):
    import numpy as np

    from saplex.eval import run

    rate, sessions = 24000, []
    # 24 questions of 9 s: the first sample of each is its number, so that a voice says where it was cut from.
    items = [{"pcm": np.full(9 * rate, (number + 1) / 32768, np.float32)} for number in range(24)]

    def session(url, headers, epoch, seconds, voice):
        spoken = voice(0, int(seconds * rate))
        sessions.append((url, headers, epoch, seconds, int(spoken[0]), int(spoken[-1]), spoken.dtype.name))
        said = [(4, 100 + epoch, "は"), (5, 200 + int(spoken[0]), "い")]
        found = {"ready_s": 1.0, "seconds": seconds, "tokens": 2, "reason": "end", "loud": 25}
        return found | {"late_ms": [30.0, 10.0, 20.0, 50.0]}, said

    smoke = type(sys)("smoke_deploy")
    smoke.SAMPLE_RATE, smoke.session = rate, session
    monkeypatch.setitem(sys.modules, "smoke_deploy", smoke)
    monkeypatch.setattr(
        run, "dev_items", lambda folders, count, paused: items[: {("M3-03/dev", 24, 0): 24}[(*folders, count, paused)]]
    )
    paper.visit(["M3-03/dev"], 8000)

    url = "ws://127.0.0.1:8000"
    assert sessions == [
        (url, {}, 1, 176.0, 1, 20, "int16"),  # the long one: from the first question into the twentieth
        (url, {}, 2, 24.0, 3, 6, "int16"),
        (url, {}, 3, 24.0, 1, 3, "int16"),  # another seed and other questions
        (url, {}, 2, 24.0, 3, 6, "int16"),
    ]
    found = json.loads(capsys.readouterr().out.removeprefix("PACKED "))
    row = {"ready_s": 1.0, "tokens": 2, "reason": "end", "loud_s": 2.0, "text": "はい", "late_ms": [30.0, 50.0, 50.0]}
    assert found == {
        "long": row | {"seconds": 176.0},
        "first": row | {"seconds": 24.0},
        "between": row | {"seconds": 24.0},
        "again": row | {"seconds": 24.0},
        "same": True,
    }

    monkeypatch.setattr(run, "dev_items", lambda folders, count, paused: items[:5])
    with pytest.raises(ValueError, match="the questions are 45 s long, and 176 s are needed"):
        paper.visit(["M3-03/dev"], 8000)


def test_the_questions_of_the_live_check_are_written_where_a_python_without_audio_readers_finds_them(
    tmp_path, monkeypatch
):
    from saplex.eval import run

    def chain_items(folders, count, turns):
        assert (folders, count, turns) == (["M1-10/a"], 2, 5)
        return [
            {"ids": [f"d-{k}"], "clips": [np.full(3, k + 1.0, np.float32), np.zeros(2, np.float32)]} for k in (0, 1)
        ]

    def heard_items(folder, count, turns):
        assert (folder, count, turns) == ("/voices/clips", 1, 5)
        return [{"ids": ["c.mp3"], "clips": [np.full(4, 0.5, np.float32)]}]

    monkeypatch.setattr(run, "chain_items", chain_items)
    monkeypatch.setattr(run, "heard_items", heard_items)
    args = {"folders": ["M1-10/a"], "count": 2, "turns": 5, "other": {"cv": ["/voices/clips", 1]}, "out": str(tmp_path)}
    paper.main("questions", args)
    assert json.loads((tmp_path / "index.json").read_text()) == {"dev": [["d-0"], ["d-1"]], "cv": [["c.mp3"]]}
    second = list(np.load(tmp_path / "dev-1.npz").values())
    assert [clip.tolist() for clip in second] == [[2.0, 2.0, 2.0], [0.0, 0.0]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cv-0.npz", "dev-0.npz", "dev-1.npz", "index.json"]
