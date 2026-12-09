"""Tests of the paper engine with stand-ins for the models (docs/spec/07-serving.md, "Engine interface").

Run with `pytest -m upstream`: the state machine of the authors' code is the real one, imported from the submodule
`third_party/awaken` (it needs torch alone). Their engine, their session and the models are stand-ins. CPU only.
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines import paper_ja
from saplex.serve.engines.base import StepOut

pytestmark = pytest.mark.upstream

FRAME = 1920
PAD, EPAD, SS, SE = 20, 21, 35, 36  # the control tokens of the stand-in: PAD, EPAD, pause_0 to pause_12, SS, SE
PAUSE = tuple(range(22, 35))
ROWS = 40  # the rows of the logits
# The ordinary tokens: 痩 is written with two tokens, and the second is a continuation byte alone.
TOKENS = {0: "あ".encode(), 1: "い".encode(), 2: "痩".encode()[:2], 3: "痩".encode()[2:], 4: b"a", 5: "。".encode()}
QUIET, LOUD = np.zeros(FRAME, np.float32), np.full(FRAME, 0.5, np.float32)


@pytest.fixture
def torch(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "third_party" / "awaken" / "src")
    return pytest.importorskip("torch")


def test_the_mask_lets_a_continuation_byte_through_inside_a_character_only(torch):
    mask = paper_ja.Mask(TOKENS, SS, PAUSE, ROWS, "cpu")
    allowed = lambda: [row for row in range(ROWS) if not mask.banned()[row]]  # noqa: E731
    between = [0, 1, 2, 5, *PAUSE, SS]  # not the continuation byte, not the Latin letter, no other control token
    assert allowed() == between
    mask.push(2)
    assert allowed() == [3]  # inside 痩: no other word piece, no pause, no end of the turn
    mask.push(3)
    assert allowed() == between
    mask.push(2)
    mask.reset()
    assert allowed() == between


def test_the_mask_lets_the_turn_end_when_no_token_fits(torch):
    mask = paper_ja.Mask({2: TOKENS[2], 4: b"a"}, SS, PAUSE, ROWS, "cpu")
    mask.push(2)
    assert [row for row in range(ROWS) if not mask.banned()[row]] == [*PAUSE, SS]


def test_the_runner_puts_the_authors_state_machine_under_the_mask(monkeypatch, torch):
    from duplexaudio.inference.thinker import engine
    from duplexaudio.inference.thinker.state_machine import EventFeed, validate_stream

    theirs = engine.apply_state_machine
    monkeypatch.setattr(engine, "apply_state_machine", theirs)  # put back after the test
    ids = engine.ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)

    class Theirs:
        dev, begun = "cpu", []

        def load(self, ckpt):
            return types.SimpleNamespace(spec=ids)

        def begin(self, name, seed):
            self.begun.append((name, seed))
            return seed

    ours = paper_ja.duplex(Theirs, TOKENS)()
    assert ours.load("model.pt").spec is ids and ours.unmasked is theirs and engine.apply_state_machine is not theirs
    assert isinstance(ours.content, paper_ja.Mask) and ours.content.on

    def conversation(wishes):
        """What their engine feeds when the thinker wants `wishes`, each the rows it likes, the best first."""
        feed = EventFeed(PAD, EPAD, {token: steps for steps, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
        feed.silent = True  # the user speaks first
        out, hist, chance = [], [], torch.Generator().manual_seed(0)
        for wish in wishes:
            logits = torch.zeros(1, ROWS)
            for rank, row in enumerate(wish):
                logits[0, row] = 9.0 - rank
            decoding = {"in_user": [False], "temperature": 0.0, "se_bias": [0.0], "ss_bias": None, "rep_control": None}
            fed, kinds, _ = engine.apply_state_machine(
                content_logits=logits, feeds=[feed], hist=[hist], spec=ids, generators=[chance], **decoding
            )
            out.append((fed[0], kinds[0]))
        return out

    ours.begin("name", 0)
    # The thinker listens, takes the floor (the EPAD behind SE is not sampled), then wants: a Latin letter (あ is
    # next), a continuation byte alone (い is next), the first bytes of 痩, the end inside 痩, the end.
    out = conversation([[PAD], [SE], [], [4, 0], [3, 1], [2], [SS, 0], [SS]])
    assert out == [
        (PAD, "pad"),
        (SE, "se"),
        (EPAD, "pend"),
        (0, "content"),
        (1, "content"),
        (2, "content"),
        (3, "content"),
        (SS, "ss"),
    ]
    assert validate_stream([SS, *[fed for fed, _ in out]], ids, require_frame0_ss=True) == []
    conversation([[SE], [], [2]])  # a conversation that ends inside 痩
    ours.begin("name", 1)  # the next one starts between two characters
    assert conversation([[SE], [], [3, 0]])[-1] == (0, "content") and Theirs.begun == [("name", 0), ("name", 1)]
    # With the nudge, a thinker that likes PAD a little better than SE takes the floor where the user has just
    # ended a turn: 6 loud frames, then the eighth quiet one. Without the nudge, or without a turn, it listens on.
    unsure, ear = [PAD, SE], ours.ear
    for bias, spoke, kinds in (
        (1.5, True, ["pad"] * 13 + ["se"]),
        (0.0, True, ["pad"] * 14),
        (1.5, False, ["pad"] * 14),
    ):
        ours.begin("name", 2)
        ear.bias, heard = bias, []
        for frame in range(14):
            ear.loud = spoke and frame < 6
            heard += [kind for _, kind in conversation([unsure])]
        assert heard == kinds, (bias, spoke)


def test_the_served_profile_lays_a_room_tone_of_its_band_under_the_microphone_and_the_other_none(torch):
    pytest.importorskip("yaml")
    from duplexaudio.serving.realtime.frontend import RoomToneFloor, floor_seed
    from duplexaudio.serving.realtime.profile import load_profile

    from saplex.serve.relay import MIC_PEAK

    serve = Path(__file__).parents[2] / "configs" / "serve"
    bands = load_profile(serve / "profile_ja_live.yaml").frontend.floor_bands
    for seed in range(8):  # the seed of a conversation is the epoch of its slot
        floor = RoomToneFloor(bands, floor_seed(paper_ja.NAME, seed))
        tone = floor.take(10 * FRAME)
        assert -78.5 <= floor.level_db <= -62.5 and floor.describe()["band"] == (-78.0, -63.0)
        assert 0 < np.abs(tone).max() < MIC_PEAK  # far below what the relay counts as speech of the user
    off = RoomToneFloor(load_profile(serve / "profile_ja.yaml").frontend.floor_bands, 0)
    assert off.off and not off.take(FRAME).any()


class Session:
    def __init__(self, authors, seed, rec_dir=None):
        self.authors, self.seed, self.frames, self.rec_dir = authors, seed, 0, rec_dir
        self.floor = types.SimpleNamespace(level_db=-70.5)

    def tick(self, pcm):
        self.frames += 1
        kind = "content" if self.frames == 3 else "pad"
        return types.SimpleNamespace(pcm=np.full(FRAME, 16384, np.int16), fed=5, kind=kind, sampled=9)

    def finalize(self, reason):
        self.authors.calls.append(("finalize", self.seed, reason, self.frames))
        if self.rec_dir is not None:  # their session writes its recordings here
            self.rec_dir.mkdir(parents=True)
            (self.rec_dir / "stereo.wav").touch()
        return {"frames": self.frames, "arm": {"prompt_len": 3}, "sid": "left out"}


def authors(monkeypatch, torch):
    """Stand-ins for the modules of the authors' runtime that `open` imports; returns the engine it will build."""
    from duplexaudio.inference.thinker import engine as machine

    made = []

    class Engine:
        def __init__(self, profile, device):
            self.profile, self.device, self.calls = profile, device, []
            self.gpu = types.SimpleNamespace(shutdown=lambda: self.calls.append("shutdown"))
            made.append(self)

        def run(self, call, *args, **more):
            return call(*args, **more)

        def load(self):  # what the authors' engine finds in the place of its loader, its table and its runner
            self.thinker = types.SimpleNamespace(unmasked=machine.apply_state_machine, ear=paper_ja.Ear())
            self.calls.append(("load", load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner.__name__))

        def new_session(self, name, seed, record, rec_dir):
            self.calls.append(("new", name, seed, record))
            return Session(self, seed, rec_dir)

    load = types.ModuleType("load")
    load.load_talker = "their loader"
    engine = types.ModuleType("engine")
    engine.TALKER_TEXT_EMB, engine.RealtimeEngine = "data/thinker_text_emb.pt", Engine
    thinker = types.ModuleType("thinker")
    thinker.ThinkerRunner = type("ThinkerRunner", (), {})
    profile = types.ModuleType("profile")
    profile.load_profile = lambda path: types.SimpleNamespace(path=path, talker=types.SimpleNamespace(ckpt="talker.st"))
    for name, module in {"inference.talker.load": load, "serving.realtime.profile": profile}.items():
        monkeypatch.setitem(sys.modules, f"duplexaudio.{name}", module)
    for name, module in {"engine": engine, "thinker": thinker}.items():
        monkeypatch.setitem(sys.modules, f"duplexaudio.serving.realtime.{name}", module)
    return made, (load, engine, thinker)


def test_open_puts_our_talker_and_runner_in_place_while_the_authors_engine_loads(monkeypatch, torch):
    made, (load, engine, thinker) = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    assert theirs.profile.path == Path("profile_ja.yaml") and theirs.device == "cpu"
    assert theirs.calls[0] == ("load", ours._talker, "talker.st", "Duplex")
    assert (load.load_talker, engine.TALKER_TEXT_EMB) == ("their loader", "data/thinker_text_emb.pt")
    assert thinker.ThinkerRunner.__name__ == "ThinkerRunner"
    # A conversation before the engine is ready, and nothing of it is kept.
    assert theirs.calls[1:] == [("new", "saplex-ja", 0, False), ("finalize", 0, "open", paper_ja.DRY)]


def test_a_conversation_is_reset_by_start(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    del theirs.calls[:]
    ours.start(3)
    first = [ours.step(QUIET), ours.step(LOUD)]
    assert [(out.kind, out.token) for out in first] == [("none", None), ("none", None)]  # the authors' "pad"
    out = ours.step(QUIET)
    assert isinstance(out, StepOut) and (out.kind, out.token) == ("content", 5)
    assert out.pcm.dtype == np.float32 and out.pcm.shape == (FRAME,) and set(out.pcm) == {0.5}
    assert ours.token_text(2) == "" and ours.token_text(3) == "痩"
    ours.token_text(2)
    ours.start(4)  # the open character is forgotten
    assert ours.token_text(0) == "あ" and ours.step(QUIET).kind == "none"
    assert theirs.calls == [("new", "saplex-ja", 3, False), ("finalize", 3, "start", 3), ("new", "saplex-ja", 4, False)]
    with pytest.raises(ValueError, match="1920"):
        ours.step(np.zeros(FRAME + 1, np.float32))


def test_a_watched_engine_keeps_a_row_for_every_frame_of_the_conversation(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu", watch=True)
    ours.open()
    ours.start(3)
    ours.step(QUIET)
    ours._seen[:] = [False, 1.0, 2.0, 3.0, 22, 0.5]  # what `watched` notes when the state machine runs
    ours.step(QUIET)
    # The first frame is the forced SS: the state machine did not run, and the agent is silent before it.
    assert ours.frames == [
        ["pad", 9, True, None, None, None, None, None, 0],
        ["pad", 9, False, 1.0, 2.0, 3.0, 22, 0.5, 0],
    ]
    tick = made[0].thinker.ear, ours._session.tick  # the state machine under `nudged` hears a turn end in the step
    ours._session.tick = lambda pcm: (setattr(tick[0], "due", True), tick[1](pcm))[1]
    ours.step(QUIET)
    ours._session.tick = tick[1]
    ours.step(QUIET)
    assert [row[-1] for row in ours.frames] == [0, 0, 1, 0]  # the mark of a frame is not the one of the last
    assert all(len(row) == len(paper_ja.FRAME) for row in ours.frames)
    ours.start(4)
    assert ours.frames == [] and ours._seen == []
    plain = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    plain.open()
    plain.start(5)
    plain.step(QUIET)
    assert plain.frames == []


def test_the_state_machine_is_watched_before_the_mask_and_runs_alone_without_it(monkeypatch, torch):
    from duplexaudio.inference.thinker import engine
    from duplexaudio.inference.thinker.state_machine import EventFeed

    theirs = engine.apply_state_machine
    monkeypatch.setattr(engine, "apply_state_machine", theirs)  # put back after the test
    ids = engine.ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)
    base = type("Theirs", (), {"dev": "cpu", "load": lambda self, ckpt: types.SimpleNamespace(spec=ids)})
    base.begin = lambda self, name, seed: seed

    def step(feed, **logits):
        row = torch.zeros(1, ROWS)
        for token, value in logits.items():
            row[0, int(token[1:])] = value
        decoding = {"in_user": [False], "temperature": 0.0, "se_bias": [0.0], "ss_bias": None, "rep_control": None}
        fed, kinds, _ = engine.apply_state_machine(
            content_logits=row, feeds=[feed], hist=[[]], spec=ids, generators=None, **decoding
        )
        return fed[0], kinds[0]

    def feed(silent):
        made = EventFeed(PAD, EPAD, {token: steps for steps, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
        made.silent = silent
        return made

    seen = []
    watched = paper_ja.duplex(base, TOKENS, seen=seen)()
    watched.load("model.pt")
    watched.begin("name", 0)
    listening = feed(True)
    assert step(listening, **{f"t{SE}": 2.0, f"t{PAD}": 3.0, f"t{SS}": 1.0, "t25": 0.5}) == (PAD, "pad")
    assert seen == [True, 1.0, 2.0, 3.0, 25, 0.5]  # silent before the frame; SS, SE, PAD; the best pause token
    assert step(listening, **{f"t{SE}": 4.0}) == (SE, "se") and seen[:3] == [True, 0.0, 4.0]
    # In speech the mask bans the Latin letter, and the note has the logits as the thinker gave them.
    assert step(feed(False), t4=9.0, t0=5.0) == (0, "content") and seen == [False, 0.0, 0.0, 0.0, 22, 0.0]
    watched.content.on = False  # as `tune` leaves it for a comparison: their state machine decides alone
    assert step(feed(False), t4=9.0, t0=5.0) == (4, "content")


def test_an_engine_with_a_folder_keeps_every_conversation_behind_open_with_its_frame_log(tmp_path, monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    monkeypatch.setattr("time.time", lambda: 1796760000.0)  # 2026-12-08 20:00:00 UTC
    ours = paper_ja.PaperJaEngine("profile_ja_live.yaml", {}, TOKENS, "cpu", watch=True, record=tmp_path)
    ours.open()
    assert made[0].calls[1] == ("new", "saplex-ja", 0, False) and list(tmp_path.iterdir()) == []  # not the dry one
    ours.start(7)
    ours.step(QUIET)
    ours.step(LOUD)
    assert list(tmp_path.iterdir()) == []  # written when the conversation is over
    assert ours.end() == {"floor": -70.5}
    kept = tmp_path / "20261208T200000Z-7"
    assert sorted(path.name for path in kept.iterdir()) == ["frames.json", "stereo.wav"]
    log = json.loads((kept / "frames.json").read_text(encoding="utf-8"))
    assert log["columns"] == list(paper_ja.FRAME) and [row[:2] for row in log["frames"]] == [["pad", 9], ["pad", 9]]
    assert made[0].calls[-2:] == [("new", "saplex-ja", 7, True), ("finalize", 7, "end", 2)]
    assert ours.end() == {"floor": None}  # no conversation is open: nothing is written twice
    plain = paper_ja.PaperJaEngine("profile_ja_live.yaml", {}, TOKENS, "cpu")
    plain.open()
    plain.start(7)
    assert plain.end() == {"floor": -70.5} and made[1].calls[-2] == ("new", "saplex-ja", 7, False)
    assert [path.name for path in tmp_path.iterdir()] == [kept.name]


def test_the_ear_hears_a_turn_of_the_user_end_only_while_the_agent_is_silent():
    ear = paper_ja.Ear()
    ear.reset()

    def frames(levels, silent=True):
        out = []
        for loud in levels:
            ear.loud = bool(loud)
            out.append(ear.ended(silent))
        return out

    # Six loud frames are a turn; it has just ended from the 8th to the 25th quiet frame behind it.
    assert frames([1] * 6 + [0] * 27) == [False] * 13 + [True] * 18 + [False] * 2
    assert frames([1] * 5 + [0] * 27) == [False] * 32  # a cough is no turn
    assert frames([1] * 6 + [0] * 5 + [1] + [0] * 8) == [False] * 19 + [True]  # a pause: the quiet counts again
    # What the microphone hears while the agent speaks, its own voice perhaps, is no turn; nor is what came before.
    assert frames([1] * 20, silent=False) + frames([0] * 27) == [False] * 47
    assert frames([1] * 6 + [0] * 7) + frames([0], silent=False) + frames([0] * 20) == [False] * 34


def test_the_nudge_adds_its_bias_to_the_one_of_the_profile_where_a_turn_has_ended():
    seen, ear = [], paper_ja.Ear()
    ear.reset()
    apply = paper_ja.nudged(lambda **given: seen.append(given["se_bias"]), ear)
    feed = types.SimpleNamespace(silent=True)
    for bias in (0.0, 4.0):
        ear.reset()
        ear.bias = bias
        for frame in range(15):
            ear.loud = frame < 6
            apply(feeds=[feed], se_bias=[0.5] if frame % 2 else None, content_logits="logits")
        assert ear.due  # a turn has ended, whatever the bias: the mark of the frame log
    assert seen[:15] == [None, [0.5]] * 7 + [None]  # off: what the profile says
    assert seen[15:28] == [None, [0.5]] * 6 + [None] and seen[28:] == [[4.5], [4.0]]


def test_tune_changes_the_floor_the_mask_and_the_decoding_of_the_loaded_profile(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    profile = sys.modules["duplexaudio.serving.realtime.profile"]
    loaded = types.SimpleNamespace(talker=types.SimpleNamespace(ckpt="talker.st"))
    loaded.thinker = types.SimpleNamespace(decode={"se_bias": 0.0, "speech_temperature": 0.2})
    profile.load_profile = lambda path: loaded
    profile.with_overrides = lambda prof, **dotted: types.SimpleNamespace(thinker=dotted, was=prof)
    ours = paper_ja.PaperJaEngine("profile_ja_live.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    theirs.thinker.content = types.SimpleNamespace(on=True)
    ours.tune(floor=False, mask=False, se_bias=2.0, nudge=0.0, after=6)
    assert (theirs.thinker.ear.bias, theirs.thinker.ear.AFTER) == (0.0, 6)
    wanted = {"thinker.decode": {"se_bias": 2.0, "speech_temperature": 0.2}, "frontend.floor_bands": []}
    assert theirs.prof.was is loaded and theirs.prof.thinker == wanted and theirs.thinker.p == wanted
    assert theirs.thinker.content.on is False
    ours.tune()  # what was loaded
    assert (theirs.thinker.ear.bias, theirs.thinker.ear.AFTER) == (4.0, 8)  # the nudge that is served
    assert theirs.prof.thinker == {"thinker.decode": loaded.thinker.decode} and theirs.thinker.content.on is True
    assert loaded.thinker.decode == {"se_bias": 0.0, "speech_temperature": 0.2}


def test_report_and_close_end_the_conversation_and_put_the_state_machine_back(monkeypatch, torch):
    from duplexaudio.inference.thinker import engine as machine

    made, _ = authors(monkeypatch, torch)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 5)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 7)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    ours.start(1)
    ours.step(QUIET)
    assert ours.report() == {"frames": 1, "arm": {"prompt_len": 3}, "allocated": 5, "reserved": 7}
    ours.start(2)
    wanted = theirs.thinker.unmasked
    monkeypatch.setattr(machine, "apply_state_machine", "ours")  # as the runner leaves it
    ours.close()
    assert theirs.calls[-2:] == [("finalize", 2, "close", 0), "shutdown"] and machine.apply_state_machine is wanted


def test_pack_writes_the_files_that_a_profile_names(tmp_path, torch):
    safetensors = pytest.importorskip("safetensors.torch")
    torch.save({"pin": torch.ones(2)}, tmp_path / "thinker.pt")
    torch.save({"named": {"a": torch.zeros(2), "b": torch.zeros(1)}, "step": 500}, tmp_path / "warmup.pt")
    torch.save({"named": {"b": torch.ones(1)}, "step": 6000}, tmp_path / "main.pt")
    (tmp_path / "talker.yaml").write_text("candidate: D\n", encoding="utf-8")
    prefix = {"fed": [7, 8, 9], "codes": [[1] * 8, [2] * 8, [3] * 8]}
    phases = [tmp_path / "warmup.pt", tmp_path / "main.pt"]
    out = tmp_path / "out"
    prompt = "<|im_start|>system\nサプです。<|im_end|>\n"
    table = {"c1": {"7": ["curly", 8]}, "space": {}, "punct": []}
    (tmp_path / "canon.json").write_text(json.dumps(table), encoding="utf-8")
    config = tmp_path / "talker.yaml"
    files = paper_ja.pack(out, tmp_path / "thinker.pt", phases, prefix, prompt, config, tmp_path / "canon.json")

    names = [
        "checkpoints/talker/model.safetensors",
        "checkpoints/thinker/model.pt",
        "checkpoints/thinker/persona_ja.txt",
    ]
    names += ["data/talker_canon_ja.json", "data/talker_ja.yaml", "data/vp_codes_ja.npy", "data/vp_text_ja.npy"]
    assert list(files) == names
    assert all(hashlib.md5((out / name).read_bytes()).hexdigest() == md5 for name, md5 in files.items())
    named = safetensors.load_file(out / names[0])  # a later phase replaces what an earlier one trained
    assert named["a"].tolist() == [0, 0] and named["b"].tolist() == [1]
    persona = (out / names[2]).read_text(encoding="utf-8")
    assert persona == "<|im_start|>system\nサプです。<|im_end|>\n"
    assert np.load(out / names[5]).shape == (3, 8) and np.load(out / names[6]).tolist() == [7, 8, 9]
    assert json.loads((out / names[3]).read_text()) == table
