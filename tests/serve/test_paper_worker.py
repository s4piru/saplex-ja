"""The process that serves the paper engine (`saplex.serve.paper_worker`), with stand-ins for the engine and the
server: neither the authors' environment nor a GPU is here."""

import enum
import logging
import os
import re
import sys
import types
from pathlib import Path

import pytest
import tomllib

from saplex.serve import paper_worker

ROOT = Path(__file__).resolve().parents[2]
OPENED = ("the engine has opened", "the engine is open")


@pytest.fixture
def compiler(monkeypatch):
    """In the place of the callbacks of `torch.compile`, for a test without torch: `compiler(trigger, seconds)` is
    one compilation or one capture of a CUDA graph, of `seconds` on the clock `compiler.clock`."""
    Trigger = enum.Enum("CallbackTrigger", ["DYNAMO", "CUDAGRAPH_RECORDING"])
    starts, ends, now = [], [], [0.0]
    handler = types.SimpleNamespace(
        register_start_callback=starts.append,
        register_end_callback=ends.append,
        remove_start_callback=starts.remove,
        remove_end_callback=ends.remove,
    )
    module = types.SimpleNamespace(CallbackTrigger=Trigger, callback_handler=handler)
    monkeypatch.setitem(sys.modules, "torch._dynamo.callback", module)

    def compiler(trigger, seconds):
        how = types.SimpleNamespace(callback_trigger=Trigger[trigger])
        for call in list(starts):
            call(how)
        now[0] += seconds
        for call in list(ends):
            call(how)

    compiler.clock, compiler.now, compiler.callbacks = (lambda: now[0]), now, (starts, ends)
    return compiler


def test_a_cold_start_says_every_phase_as_it_ends_and_leaves_the_functions_as_they_were(monkeypatch, capsys, compiler):
    class Library:
        @classmethod
        def read(cls, name):
            compiler.now[0] += 60.0
            return cls, name

    class Model(Library):
        def step(self, frame):
            compiler("DYNAMO", 20.0) if frame == 0 else compiler("CUDAGRAPH_RECORDING", 3.0) if frame == 1 else None
            compiler.now[0] += 0.5
            return frame + 1

    def hashed(files):
        compiler.now[0] += 14.0
        return []

    theirs = types.ModuleType("theirs")
    theirs.Model, theirs.hashed = Model, hashed
    monkeypatch.setitem(sys.modules, "theirs", theirs)
    own = dict(vars(Model))
    points = (
        ("theirs", "hashed", ("the files are hashed",)),
        ("theirs", "Model.read", ("the model is in host memory",)),
        ("theirs", "Model.step", (None, "the step is warm")),
    )
    compiler.now[0] = 5.0
    with paper_worker.phases(points, 3.0, compiler.clock) as mark:
        assert theirs.hashed(["a"]) == []
        assert Model.read("weights") == (Model, "weights")  # the class that was asked, not the one that has it
        assert [Model().step(frame) for frame in range(4)] == [1, 2, 3, 4]
        assert theirs.hashed.__name__ == "hashed" and theirs.hashed([]) == []  # a later call ends no phase
        mark("the engine is open")
    assert capsys.readouterr().out.splitlines() == [
        "cold start: the files are hashed at 16.0 s, 0.0 s of it compiling and 0.0 s capturing CUDA graphs",
        "cold start: the model is in host memory at 76.0 s, 0.0 s of it compiling and 0.0 s capturing CUDA graphs",
        "cold start: the step is warm at 100.0 s, 20.0 s of it compiling and 3.0 s capturing CUDA graphs",
        "cold start: the engine is open at 115.0 s, 20.0 s of it compiling and 3.0 s capturing CUDA graphs",
    ]
    assert theirs.hashed is hashed and dict(vars(Model)) == own and "read" not in vars(Model)
    assert compiler.callbacks == ([], [])
    # A point that is not there stops the worker, and what was put in place before it is taken away again.
    with pytest.raises(AttributeError, match="warm"):
        with paper_worker.phases((*points, ("theirs", "Model.warm", ("never",))), 0.0, compiler.clock):
            pass
    assert theirs.hashed is hashed and dict(vars(Model)) == own and compiler.callbacks == ([], [])


@pytest.mark.upstream
def test_every_point_of_a_cold_start_is_in_the_authors_code_the_library_and_ours(monkeypatch, capsys):
    monkeypatch.syspath_prepend(ROOT / "third_party" / "awaken" / "src")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")  # the extra `thinker`
    from torch._dynamo.callback import callback_handler

    from saplex.serve.engines import head

    position, callbacks = head.position, (list(callback_handler.start_callbacks), list(callback_handler.end_callbacks))
    with paper_worker.phases(paper_worker.POINTS, 0.0):
        assert head.position is not position and head.position.__wrapped__ is position
        assert len(callback_handler.start_callbacks) == len(callbacks[0]) + 1
    assert head.position is position
    assert (callback_handler.start_callbacks, callback_handler.end_callbacks) == callbacks
    assert capsys.readouterr().out == ""


def test_the_process_opens_the_engine_of_the_profile_and_then_serves_it_with_the_run_of_the_pack_as_revision(
    tmp_path, monkeypatch, capsys, compiler
):
    events = []

    heads = []  # the head pack of every engine and whether it hashes the files of its profile, when it is opened

    class Engine:
        verify = True

        def open(self, later=False):
            heads.append((self.head_pack, self.verify))
            events.append(("open", later))
            self.left = 2  # the pieces of its head that are left

        def build(self):
            events.append("build")
            self.left -= 1
            return self.left > 0

        def token_text(self, token):
            return f"<{token}>"

    def served(profile, watch, record, head):
        events.append(("engine", profile, watch, record, head))
        return Engine()

    def run(app, **how):
        *app, build = app
        events.append(("serve", tuple(app), how))
        while build and build():  # as the worker's lifespan does, behind its start
            pass

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=run))
    monkeypatch.setattr(paper_worker.paper_ja, "served", served)
    monkeypatch.setattr(paper_worker, "worker_app", lambda engine, revision, text, build: (revision, text(7), build))
    monkeypatch.setitem(sys.modules, "stand_in", types.SimpleNamespace(Engine=Engine))
    monkeypatch.setattr(paper_worker, "POINTS", (("stand_in", "Engine.open", ("the engine has opened",)),))
    cache = iter(
        [(True, "the compiler's cache 0f is loaded")]
        + 4 * [(False, "no compiler's cache 0f: the steps are compiled here")]
    )
    monkeypatch.setattr(paper_worker.compiled, "load", lambda file: {str(profile): next(cache)}[file])
    profile = tmp_path / "serve" / "profile.yaml"  # as in configs/serve, with configs/persona_ja.txt beside
    profile.parent.mkdir()
    profile.write_text("thinker:\n  ckpt: /runs/M4-03/20261208T000000Z/checkpoints/thinker/model.pt\n")
    for name in ("SAPLEX_RECORD", "SAPLEX_OPEN", "SAPLEX_HEAD"):
        monkeypatch.delenv(name, raising=False)
    try:
        paper_worker.main(str(profile), "8000")
        # The owner's sessions in a closed deployment are kept, with the frame log; an open one does not start.
        monkeypatch.setenv("SAPLEX_RECORD", "1")
        paper_worker.main(str(profile), "8000")
        monkeypatch.setenv("SAPLEX_OPEN", "1")
        with pytest.raises(ValueError, match="records nobody"):
            paper_worker.main(str(profile), "8000")
        # With a head pack the engine has its head, with the persona beside the profile, and offers the choice.
        monkeypatch.setenv("SAPLEX_RECORD", "0")
        monkeypatch.setenv("SAPLEX_HEAD", str(tmp_path / "pack.pt"))
        (tmp_path / "persona_ja.txt").write_text("話し相手です。\n", encoding="utf-8")
        # An open deployment does not start with a head LoRA that is provisional, or of a run that does not say.
        for result in (None, '{"provisional": true}', '{"reached": 1000}'):
            if result:
                (tmp_path / "result.json").write_text(result, encoding="utf-8")
            with pytest.raises(ValueError, match="a provisional head LoRA is never served by an open deployment"):
                paper_worker.main(str(profile), "8000")
        (tmp_path / "result.json").write_text('{"provisional": false}', encoding="utf-8")
        paper_worker.main(str(profile), "8000")
        (tmp_path / "result.json").unlink()
        monkeypatch.setenv("SAPLEX_OPEN", "0")  # a closed one serves it: the owner's tests
        paper_worker.main(str(profile), "8000")
        # For the container's memory snapshot (`cloud_app._paper`) the head is built before the server starts: the
        # process says so on the file it was given, and serves once a line comes on its input, after the snapshot.
        ready, said = os.pipe()
        monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(readline=lambda: events.append("go") or "\n"))
        write = os.write  # when the line is written: only once the head is built, for the snapshot to hold it
        monkeypatch.setattr(os, "write", lambda fd, data: (fd == said and events.append("ready")) or write(fd, data))
        paper_worker.main(str(profile), "8000", str(said))
        assert (os.read(ready, 2), os.read(ready, 1)) == (b"\n", b"")  # one line, and the file is closed
        os.close(ready)
    finally:
        logging.getLogger("saplex").handlers.clear()
        for name in ("saplex.serve.gateway", "saplex.serve.relay"):
            logging.getLogger(name).setLevel(logging.NOTSET)

    # The engine is open and served before its head is built: the server builds it behind its start (lifespan).
    how = {"host": "0.0.0.0", "port": 8000, "access_log": False, "log_level": "warning", "lifespan": "on"}
    served = [("open", True), ("serve", ("M4-03/20261208T000000Z", "<7>"), how | {"ws_max_size": 1024})]
    assert events == [
        ("engine", str(profile), False, None, None),
        *served,
        ("engine", str(profile), True, "/recordings", None),
        *served,
        *[("engine", str(profile), False, None, "話し相手です。"), *served, "build", "build"] * 2,
        ("engine", str(profile), False, None, "話し相手です。"),
        *[("open", True), "build", "build", "ready", "go", served[1]],  # nothing left to build behind the server
    ]
    # Only an engine without the compiler's cache of its key hashes the files of its profile (decision 0137).
    pack = str(tmp_path / "pack.pt")
    assert heads == [(None, False), (None, True), (pack, True), (pack, True), (pack, True)]
    said = [line.split(" at ")[0] for line in capsys.readouterr().out.splitlines()]
    assert all(line.startswith("cold start: ") for line in said)
    # The cache of the engine's key first, there or not; then the phases, by a point and by `main`, and with a
    # head the end of its build.
    assert said[:3] == [f"cold start: {phase}" for phase in ("the compiler's cache 0f is loaded", *OPENED)]
    missing = "no compiler's cache 0f: the steps are compiled here"
    assert said[3:6] == [f"cold start: {phase}" for phase in (missing, *OPENED)]
    assert said[6:] == [f"cold start: {phase}" for phase in (missing, *OPENED, "the head is built")] * 3


def test_for_the_snapshot_a_piece_of_the_head_that_fails_is_logged_and_the_engine_is_served_with_the_head_off(
    tmp_path, monkeypatch, capsys, compiler
):
    """As behind the server (`worker_app`; spec 07, "While the head is built"): the process still says that it is
    whole, so that the container takes its snapshot and serves, rather than ending and starting again."""
    events = []

    class Engine:
        def open(self, later=False):
            events.append(("open", later))

        def build(self):
            events.append("build")
            raise RuntimeError("a turn of noise of the head failed")

        def token_text(self, token):
            return f"<{token}>"

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **how: events.append(app)))
    monkeypatch.setattr(paper_worker.paper_ja, "served", lambda profile, watch, record, head: Engine())
    monkeypatch.setattr(paper_worker, "worker_app", lambda engine, revision, text, build: ("serve", build))
    monkeypatch.setattr(paper_worker, "POINTS", ())
    monkeypatch.setattr(paper_worker.compiled, "load", lambda file: (True, "the compiler's cache 0f is loaded"))
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(readline=lambda: events.append("go") or "\n"))
    profile = tmp_path / "serve" / "profile.yaml"
    profile.parent.mkdir()
    profile.write_text("thinker:\n  ckpt: /runs/M4-03/20261208T000000Z/checkpoints/thinker/model.pt\n")
    (tmp_path / "persona_ja.txt").write_text("話し相手です。\n", encoding="utf-8")
    for name in ("SAPLEX_RECORD", "SAPLEX_OPEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SAPLEX_HEAD", str(tmp_path / "pack.pt"))
    ready, said = os.pipe()
    try:
        paper_worker.main(str(profile), "8000", str(said))
    finally:
        logging.getLogger("saplex").handlers.clear()
        for name in ("saplex.serve.gateway", "saplex.serve.relay"):
            logging.getLogger(name).setLevel(logging.NOTSET)
    assert (os.read(ready, 2), os.read(ready, 1)) == (b"\n", b"")
    os.close(ready)
    assert events == [("open", True), "build", "go", ("serve", None)]  # nothing left to build behind the server
    out = capsys.readouterr().out
    assert "the rest of the engine's start failed: it serves without it" in out and "the head is built" not in out
    assert "RuntimeError: a turn of noise of the head failed" in out


@pytest.mark.parametrize("name", ["profile_ja.yaml", "profile_ja_live.yaml"])
def test_the_profiles_of_the_repository_name_a_run_of_the_pack(name):
    text = (ROOT / "configs" / "serve" / name).read_text(encoding="utf-8")
    found = re.search(paper_worker.PACK, text)
    assert re.fullmatch(r"M\d\w*-[A-Z]?\d+/\d{8}T\d{6}Z", found.group(1))  # a task as M4-03 or M7-C2, and its run
    assert text.count(f"/runs/{found.group(1)}/") == text.count("/runs/")  # every file of the profile is of that run


def test_the_served_profile_is_the_c2_pack_at_the_decoding_of_c4():
    text = (ROOT / "configs" / "serve" / "profile_ja_live.yaml").read_text(encoding="utf-8")
    assert re.search(paper_worker.PACK, text).group(1) == "M7-C2/20261214T000634Z"  # decision 0151
    assert "    silence_temperature: 1.0\n" in text and paper_worker.paper_ja.Ear.bias == 0.0  # decision 0160


def test_the_served_profile_is_that_of_the_evaluations_with_the_room_tone_of_stage_4():
    yaml = pytest.importorskip("yaml")
    measured, served = (
        yaml.safe_load((ROOT / "configs" / "serve" / name).read_text(encoding="utf-8"))
        for name in ("profile_ja.yaml", "profile_ja_live.yaml")
    )
    assert measured.pop("description") != served.pop("description")
    assert measured["frontend"].pop("floor_bands") == []  # the records of an evaluation have their own room tone
    timeline = tomllib.loads((ROOT / "configs" / "data" / "timeline.toml").read_text(encoding="utf-8"))
    assert served["frontend"].pop("floor_bands") == [[*timeline["room_tone_dbfs"]["stage4b"], 1.0]]
    assert measured == served
