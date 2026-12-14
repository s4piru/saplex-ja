"""Tests of the paper engine with stand-ins for the models (docs/spec/07-serving.md, "Engine interface").

Run with `pytest -m upstream`: the state machine of the authors' code is the real one, imported from the submodule
`third_party/awaken` (it needs torch alone). Their engine, their session and the models are stand-ins. CPU only.
"""

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines import paper_ja, script
from saplex.serve.engines.base import StepOut

pytestmark = pytest.mark.upstream
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]  # `test_ear`: the tiny audio encoder, for the ear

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


@pytest.fixture(autouse=True)
def read(monkeypatch):
    """The devices that a thinker was read to (`weights.straight`): the thinkers of these tests are not that of
    Qwen3-Omni, which `tests/serve/test_weights.py` reads."""
    devices = []

    @contextlib.contextmanager
    def straight(device):
        devices.append(device)
        yield

    monkeypatch.setattr(paper_ja.weights, "straight", straight)
    return devices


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


def test_the_mask_lets_a_mouth_delegate_between_two_characters_in_a_conversation_that_asks_alone(torch):
    plain, mask = paper_ja.Mask(TOKENS, SS, PAUSE, ROWS, "cpu"), paper_ja.Mask(TOKENS, SS, PAUSE, ROWS, "cpu")
    assert all(torch.equal(row, plain._rows[tail]) for tail, row in mask._rows.items())
    mask.delegate(39)
    assert all(torch.equal(row, plain._rows[tail]) for tail, row in mask._rows.items())  # what it was, as it was
    allowed = lambda: [row for row in range(ROWS) if not mask.banned()[row]]  # noqa: E731
    between = [0, 1, 2, 5, *PAUSE, SS]
    for tail in (None, 2):  # between two characters, and inside 痩: a conversation without a head bans what it did
        assert torch.equal(mask.banned(), plain.banned())
        mask.asks = True
        assert allowed() == ([3] if tail else [*between, 39])
        mask.push(39)  # a token without bytes: the open character stays open
        assert allowed() == ([3] if tail else [*between, 39])
        mask.asks = False
        mask.push(2), plain.push(2)


def test_the_mask_leans_on_the_delegate_token_where_the_mouth_may_delegate_and_the_net_leaves_it_alone(torch):
    mask = paper_ja.Mask(TOKENS, SS, PAUSE, ROWS, "cpu")
    allowed = lambda: [row for row in range(ROWS) if not mask.banned()[row]]  # noqa: E731
    between = [0, 1, 2, 5, *PAUSE, SS]
    mask.asks = mask.must = True
    assert allowed() == between and mask.row is None  # an engine without a head: nothing is different
    mask.delegate(39)
    assert mask.row == 39 and not mask.leans() and allowed() == [39]  # the net: nothing but the delegate token
    mask.lean, mask.must = 2.5, False
    assert mask.leans() and allowed() == [*between, 39]
    mask.push(2)  # inside 痩 the mouth cannot delegate: no lean, and the net bans nothing more
    mask.must = True
    assert not mask.leans() and allowed() == [3]
    mask.push(3)
    mask.asks = False  # the mouth has delegated in this turn, or the head is off
    assert not mask.leans() and allowed() == between


@pytest.mark.parametrize("ours", [paper_ja.PARTS, ()])  # our state machine, and the authors' under our wrappers
def test_a_mouth_that_asks_feeds_itself_the_delegate_token_and_one_that_does_not_cannot_sample_it(
    monkeypatch, torch, ours
):
    from duplexaudio.inference.thinker import engine
    from duplexaudio.inference.thinker.state_machine import EventFeed

    monkeypatch.setattr(engine, "apply_state_machine", engine.apply_state_machine)  # put back after the test
    ids = engine.ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)
    base = type("Theirs", (), {"dev": "cpu", "load": lambda self, ckpt: types.SimpleNamespace(spec=ids)})
    base.begin = lambda self, name, seed: seed
    runner = paper_ja.duplex(base, TOKENS)()
    runner.load("model.pt")
    runner.content.delegate(39)
    runner.ours = ours

    def conversation(asks):
        """What is fed when the thinker takes the floor and then wants to delegate, and あ behind that."""
        runner.begin("name", 0)
        runner.content.asks = asks
        feed = EventFeed(PAD, EPAD, {token: steps for steps, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
        feed.silent, out, hist = True, [], []
        for wish in ([SE], [], [39, 0], [39, 0]):
            logits = torch.zeros(1, ROWS)
            for rank, row in enumerate(wish):
                logits[0, row] = 9.0 - rank
            decoding = {"in_user": [False], "temperature": 0.0, "se_bias": [0.0], "ss_bias": None, "rep_control": None}
            fed, kinds, _ = engine.apply_state_machine(
                content_logits=logits, feeds=[feed], hist=[hist], spec=ids, generators=None, **decoding
            )
            out.append((fed[0], kinds[0]))
        return out[2:]

    assert conversation(True) == [(39, "content"), (39, "content")]
    assert conversation(False) == [(0, "content"), (0, "content")]

    def leaning(lean, must, rules):
        """What is fed when the thinker likes あ a little more than to delegate, and what the repetition rules
        remember of it."""
        runner.begin("name", 0)
        runner.content.asks, runner.content.lean, runner.content.must = True, lean, must
        feed = EventFeed(PAD, EPAD, {token: steps for steps, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
        feed.silent, out, hist = True, [], []
        decoding = {"in_user": [False], "temperature": 0.0, "se_bias": [0.0], "ss_bias": None, "rep_control": rules}
        for wish in ([SE], [], [0, 39], [0, 39], [0, 39], [0, 39]):
            logits = torch.zeros(1, ROWS)
            for rank, row in enumerate(wish):
                logits[0, row] = 9.0 - rank
            fed, _, _ = engine.apply_state_machine(
                content_logits=logits, feeds=[feed], hist=[hist], spec=ids, generators=None, **decoding
            )
            out.append(fed[0])
            assert logits[0, 39] in (0.0, 8.0)  # the logits are the caller's
        return out[2:], hist

    assert leaning(0.5, False, None) == ([0, 0, 0, 0], [0, 0, 0, 0])  # a lean below what あ is ahead by
    assert leaning(1.5, False, None) == ([39, 39, 39, 39], [])  # the delegate token is no word piece of the reply
    assert leaning(0.0, True, None) == ([39, 39, 39, 39], [])  # the net: whatever the thinker likes
    # The penalty on a repetition takes あ, which was said, below the delegate token, and never that token itself:
    # if it were remembered, あ would come back every other frame.
    rules = {"no_repeat_ngram": 0, "rep_penalty": 1.5, "rep_window": 8}
    assert leaning(0.0, False, rules) == ([0, 39, 39, 39], [0])
    assert leaning(1.5, False, rules) == ([39, 39, 39, 39], []) and leaning(0.0, True, rules)[1] == []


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


def test_our_state_machine_says_what_it_read_when_no_row_can_be_sampled(torch):
    from duplexaudio.inference.thinker import engine
    from duplexaudio.inference.thinker.state_machine import EventFeed

    from saplex.serve.engines import paper_step

    ids = engine.ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)
    content, ear = paper_ja.Mask(TOKENS, SS, PAUSE, ROWS, "cpu"), paper_ja.Ear()
    ear.reset()
    apply = paper_step.machine(content, ear, ids, "cpu")
    feed = EventFeed(PAD, EPAD, {token: n for n, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
    feed.silent = False
    content.push(2)  # inside 痩 its second token alone fits, and the rule of repetition bans it behind the first
    rules = {"no_repeat_ngram": 2, "rep_penalty": 1.0, "rep_window": 8}
    given = {"content_logits": torch.zeros(1, ROWS), "feeds": [feed], "hist": [[2, 3, 2]], "spec": ids}
    given |= {"in_user": [False], "speech_temperature": 0.2, "rep_control": rules}
    with pytest.raises(paper_step.Stuck) as stuck:
        apply(**given, generators=[torch.Generator().manual_seed(0)])
    assert str(stuck.value) == (
        "0 rows left to sample: the open character b'\\xe7\\x97', the mask on, the last word pieces [2, 3, 2], "
        "the rule {'no_repeat_ngram': 2, 'rep_penalty': 1.0, 'rep_window': 8}"
    )
    assert apply(**given | {"rep_control": None}, generators=[torch.Generator().manual_seed(0)])[0] == [3]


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
    cap_frames = 2250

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


def place(monkeypatch, **modules):
    """Put `modules` in the place of those of the authors' package `duplexaudio.serving.realtime`, for a test."""
    import duplexaudio.serving.realtime as package

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"{package.__name__}.{name}", module)
        monkeypatch.setattr(package, name, module, raising=False)  # where a module that was imported before is found


def authors(monkeypatch, torch):
    """Stand-ins for the modules of the authors' runtime that `open` imports; returns the engine it will build."""
    from duplexaudio.inference.thinker import engine as machine

    made = []

    class Engine:
        def __init__(self, profile, device, verify_md5):
            self.profile, self.device, self.calls, self.verify_md5 = profile, device, [], verify_md5
            self.gpu = types.SimpleNamespace(shutdown=lambda: self.calls.append("shutdown"))
            self.canon_table, self.spec = {"c1": {0: ("TWIN", 1)}}, types.SimpleNamespace(pad_id=PAD)
            made.append(self)

        def run(self, call, *args, **more):
            return call(*args, **more)

        def load(self):  # what the authors' engine finds in the place of its loader, its table and its runner
            self.thinker = types.SimpleNamespace(unmasked=machine.apply_state_machine, ear=paper_ja.Ear(), ours=())
            self.thinker.content = types.SimpleNamespace(delegate=lambda row: self.calls.append(("delegate", row)))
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
    place(monkeypatch, engine=engine, thinker=thinker)
    return made, (load, engine, thinker)


def test_open_puts_our_talker_and_runner_in_place_while_the_authors_engine_loads(monkeypatch, torch):
    made, (load, engine, thinker) = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    assert theirs.profile.path == Path("profile_ja.yaml") and (theirs.device, theirs.verify_md5) == ("cpu", True)
    assert theirs.calls[0] == ("load", ours._talker, "talker.st", "Duplex")
    assert (load.load_talker, engine.TALKER_TEXT_EMB) == ("their loader", "data/thinker_text_emb.pt")
    assert thinker.ThinkerRunner.__name__ == "ThinkerRunner"
    # A conversation before the engine is ready, and nothing of it is kept.
    assert theirs.calls[1:] == [("new", "saplex-ja", 0, False), ("finalize", 0, "open", paper_ja.DRY)]


def test_an_engine_that_does_not_verify_leaves_their_md5_pass_out(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.verify = False  # as the worker sets it when the compiler's cache of its key is loaded
    ours.open()
    assert [theirs.verify_md5 for theirs in made] == [False]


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


def test_an_engine_with_a_head_lets_it_hear_every_frame_and_work_between_two_steps(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    gpu = []  # the calls that run on the thread of the GPU now

    class Beside:
        jobs, asked, dead, turn = [], False, False, script.Turn()
        head, fed = types.SimpleNamespace(written=[0, 6]), [(4, script.SCRIPT), (5, 0)]

        def __init__(self):
            self.did = []

        def start(self, room):
            assert gpu  # on the thread of the GPU: the head zeroes its cache there
            self.did.append(("start", room))

        def hear(self, pcm, loud):
            self.did.append(("hear", float(pcm[0]), loud))

        def work(self, due):
            self.did.append("work")

    def build(engine, persona):
        one = Beside()
        yield lambda: one.did.append("merge")
        return one

    monkeypatch.setattr(paper_ja.heads, "beside", build)
    plain = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    plain.open()
    assert plain.beside is None and plain.rest(0.02) is None  # an engine without a head: nothing is different
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu", head="話し相手です。")
    ours.open()
    beside, thinker, run = ours.beside, made[1].thinker, made[1].run

    def on_gpu(call, *args, **more):
        gpu.append(call)
        try:
            return run(call, *args, **more)
        finally:
            gpu.pop()

    made[1].run = on_gpu
    assert beside.did == []  # the conversation of `open` is held before the head is built
    assert made[1].calls[-1] == ("delegate", script.DELEGATE) and ("delegate", script.DELEGATE) not in made[0].calls
    # The talker reads PAD for the token that delegates, in a table that was written before the token too.
    assert made[1].canon_table["c1"] == {0: ("TWIN", 1), script.DELEGATE: ("PAD", PAD)}
    assert made[0].canon_table["c1"] == {0: ("TWIN", 1)}
    thinker.content, thinker.prompt_len = types.SimpleNamespace(asks=False), 302
    thinker.p = types.SimpleNamespace(max_cache_len=4096)
    ours.start(3)
    assert thinker.content.asks and beside.did == [("start", 4096 - 302 - 2 - 2250)]
    ours.step(LOUD)
    ours.rest(0.02)  # nothing waits for the head: the thread of the GPU is not asked
    assert beside.did[1:] == [("hear", 0.5, True)] and not beside.asked
    tick = ours._session.tick
    ours._session.tick = lambda pcm: types.SimpleNamespace(
        **vars(tick(pcm)) | {"fed": script.DELEGATE, "kind": "content"}
    )
    out = ours.step(QUIET)
    assert (out.kind, out.token) == ("content", None) and beside.asked  # the mouth delegates: no token for the page
    assert not thinker.content.asks and ours.fed == beside.fed  # once in a turn of the mouth
    beside.jobs = ["a job"]
    ours.rest(0.02)
    assert beside.did[2:] == [("hear", 0.0, False), "work"]
    ours._session.tick = lambda pcm: types.SimpleNamespace(**vars(tick(pcm)) | {"kind": "se"})
    ours.step(QUIET)
    assert thinker.content.asks  # the mouth takes the floor again: it may delegate again
    # The safety net: while the head's script of the whole turn has a number, the mouth may only delegate.
    ours.tokens = TOKENS | {6: "３時".encode()}
    wrote = script.Turn(frames=9, quiet=4, script=True)
    for net, turn, written in (
        (False, wrote, [0, 6]),  # the net is off
        (True, wrote, [0, 1]),  # no number, no time, no name
        (True, wrote._replace(script=False), [0, 6]),  # the script is of a part of the turn, or of the turn before
        (True, wrote._replace(asked=True), [0, 6]),  # the turn is delegated
        (True, wrote._replace(sent=3), [0, 6]),  # its script is being read, or was
        (True, wrote, [0, 6]),
    ):
        ours.net, beside.turn, beside.head.written = net, turn, written
        ours.step(QUIET)
        assert thinker.content.must == (net and turn == wrote and written == [0, 6])
    assert thinker.content.must
    # A turn of the user is delegated once: the mouth that takes the floor again in one that is delegated, whose
    # script is read or was, or was given up, may not delegate again (no script would come).
    for turn in (wrote._replace(asked=True), wrote._replace(sent=3), wrote._replace(waited=script.LATE + 1), wrote):
        beside.turn = turn
        ours.step(QUIET)
        assert thinker.content.asks == (turn == wrote)
    # A head that failed writes no script: the net does not act and the mouth cannot delegate.
    beside.dead = True
    ours.step(QUIET)
    assert not thinker.content.must and not thinker.content.asks
    beside.dead = False
    ours.step(QUIET)
    assert thinker.content.must and thinker.content.asks
    # The mouth delegates with the first word piece of its turn or not in that turn.
    ours._session.tick = lambda pcm: types.SimpleNamespace(**vars(tick(pcm)) | {"fed": 5, "kind": "content"})
    assert ours.step(QUIET).token == 5 and not thinker.content.asks
    noted = ours.end()  # for the log: one delegation, a script fed and none confirmed (`beside.fed`)
    assert {key: noted[key] for key in ("delegated", "scripts", "confirmed")} == {
        "delegated": 1,
        "scripts": 1,
        "confirmed": 0,
    }
    assert beside.did[-1] == ("start", 0)  # no frame of the user waits behind the conversation
    del beside.did[:]
    ours.start(4, head=False)  # the head is off: the mouth cannot delegate and the head hears nothing
    ours.step(LOUD)
    ours.rest(0.02)
    assert not thinker.content.asks and beside.did == [("start", 1542)]
    assert not thinker.content.must and ours.fed == []  # the net needs the head: it is off with it
    ours._session.tick = lambda pcm: types.SimpleNamespace(**vars(tick(pcm)) | {"kind": "se"})
    ours.step(QUIET)
    assert not thinker.content.asks  # and no turn of the mouth lets it delegate
    ours._session.tick = lambda pcm: types.SimpleNamespace(**vars(tick(pcm)) | {"fed": 5, "kind": "content"})
    assert ours.step(QUIET).token == 5
    assert ours.end().keys() == {"floor"}  # without the head the log has nothing of it
    del beside.did[:]
    ours._sets |= {None: {}, "other": {"lora.x": 1}}
    thinker.eng = types.SimpleNamespace(swap_deltas=lambda parts: beside.did.append(("swap", parts)))
    ours.start(5, "other")  # other trained parts: the positions of text are made again behind the swap
    assert beside.did == [("swap", {"lora.x": 1}), "merge", ("start", 1542)]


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
    ours.tune(floor=False, mask=False, se_bias=2.0, nudge=4.0, after=6)
    assert (theirs.thinker.ear.bias, theirs.thinker.ear.AFTER) == (4.0, 6)
    wanted = {"thinker.decode": {"se_bias": 2.0, "speech_temperature": 0.2}, "frontend.floor_bands": []}
    assert theirs.prof.was is loaded and theirs.prof.thinker == wanted and theirs.thinker.p == wanted
    assert theirs.thinker.content.on is False
    ours.tune()  # what was loaded
    assert (theirs.thinker.ear.bias, theirs.thinker.ear.AFTER) == (0.0, 8)  # served without the nudge (decision 0160)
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
    assert ours.report() == {"frames": 1, "arm": {"prompt_len": 3}, "allocated": 5, "reserved": 7, "ear": "mimi"}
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


def tower(torch, seed=0):
    """The thinker's audio encoder, small and random, with vectors as wide as the rows of the tiny thinker."""
    from test_ear import WIDTH, Encoder

    torch.manual_seed(seed)
    encoder = Encoder()
    encoder.proj2 = torch.nn.Linear(WIDTH, HIDDEN)
    return encoder.eval().requires_grad_(False)


def heard_by(torch, seed):
    """The ear of a thinker as its trainer has it, with what the stages train of it drawn with `seed`, and the
    trained parts of that thinker as its trainer saves them."""
    from saplex.train import ear_train

    encoder = tower(torch)
    ear_train.adopt(encoder)
    named = dict(encoder.named_parameters())
    chance = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in ear_train.trained(encoder):
            named[name] += 0.05 * torch.randn(named[name].shape, generator=chance)
    parts = {key: part for key, part in trained(torch, seed).items() if not key.startswith("user_")}
    return encoder.eval(), parts | {f"ear.{name}": named[name].detach().clone() for name in ear_train.trained(encoder)}


def started(torch):
    from saplex.train import ear_train

    encoder = tower(torch)
    ear_train.adopt(encoder)
    return encoder


def test_pack_writes_the_whole_ear_of_a_thinker_with_the_streaming_ear_with_its_lora_folded(
    tmp_path, torch, monkeypatch
):
    pytest.importorskip("safetensors.torch")
    from duplexaudio.models.thinker import frontend
    from test_ear import mel_frames

    from saplex.model import ear

    monkeypatch.setattr(frontend, "TBL_DIM", 4)
    moved, parts = heard_by(torch, 1)
    torch.save(parts, tmp_path / "thinker.pt")
    torch.save({"named": {"a": torch.zeros(2)}, "step": 500}, tmp_path / "main.pt")
    for name in ("talker.yaml", "canon.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    given = (tmp_path / "thinker.pt", [tmp_path / "main.pt"], {"fed": [7], "codes": [[1] * 8]}, "サプです。")
    given += (tmp_path / "talker.yaml", tmp_path / "canon.json")
    files = paper_ja.pack(tmp_path / "out", *given, ear=lambda: started(torch))
    file = tmp_path / "out" / "checkpoints/thinker/model.pt"
    assert files["checkpoints/thinker/model.pt"] == hashlib.md5(file.read_bytes()).hexdigest()
    served = torch.load(file, weights_only=True)
    ears = {key[4:]: part for key, part in served.items() if key.startswith("ear.")}
    assert set(ears) == set(tower(torch).state_dict()) and {part.dtype for part in ears.values()} == {torch.bfloat16}
    kept = {key for key in parts if not key.startswith("ear.")}
    adapter = {
        "user_codebook_emb.weight": (frontend.N_CB * frontend.CARD, 4),
        "user_in_proj.weight": (HIDDEN, 4),
        "user_in_proj.bias": (HIDDEN,),
    }
    assert set(served) == kept | {f"ear.{key}" for key in ears} | set(adapter)
    assert all(torch.equal(served[key], parts[key]) for key in kept)
    assert all(served[key].shape == shape and served[key].dtype == torch.uint8 for key, shape in adapter.items())
    assert not any(served[key].any() for key in adapter)
    # What it hears is what the trainer's ear hears, but for the rounding of bf16; the ear it started from hears else.
    plain, mel = tower(torch, 5), mel_frames(12)
    plain.load_state_dict(ears)
    wanted = ear.hear(moved, mel)
    assert (
        (ear.hear(plain, mel) - wanted).abs().max() < 0.02 < 0.2 < (ear.hear(started(torch), mel) - wanted).abs().max()
    )
    for wrong in ({"ear.conv_out.weight": torch.zeros(3, 3)}, {"ear.other": torch.zeros(1)}):
        with pytest.raises(ValueError, match="not the trained parts of this ear"):
            paper_ja.folded(parts | wrong, started(torch))
    with pytest.raises(ValueError, match="not the trained parts of this ear"):
        paper_ja.folded({key: part for key, part in parts.items() if key != "ear.conv2d1.bias"}, started(torch))


# The authors' own runner, thinker engine, checkpoint loader, session and state machine around a thinker of two
# layers, for our step and for the swap of the trained parts. The trained rows are the last of its table, as theirs.
HIDDEN, CODES = 8, 2048
DECODING = {"temperature": 0.0, "silence_temperature": 0.0, "speech_temperature": 0.2, "ss_bias": 0.0, "se_bias": 0.0}
DECODING |= {"rep_control": {"no_repeat_ngram": 3, "rep_penalty": 1.2, "rep_window": 24}}  # of the served profile
WARM = {"temperature": 0.0, "silence_temperature": 0.6, "speech_temperature": 0.9, "ss_bias": 0.5, "se_bias": 0.3}
WARM |= {"rep_control": {"no_repeat_ngram": 2, "rep_penalty": 1.5, "rep_window": 4}}


def trained(torch, seed, rank=2):
    """The trained parts of a thinker as its trainer saves them, drawn with `seed`."""
    from duplexaudio.inference.thinker.trainer_line_loader import NROWS
    from duplexaudio.models.thinker import frontend

    chance = torch.Generator().manual_seed(seed)
    shapes = {"pin": (NROWS, HIDDEN), "pout": (NROWS, HIDDEN), "proj.weight": (HIDDEN, 2 * HIDDEN)}
    shapes |= {"user_codebook_emb.weight": (frontend.N_CB * frontend.CARD, frontend.TBL_DIM)}
    shapes |= {"user_in_proj.weight": (HIDDEN, frontend.TBL_DIM), "user_in_proj.bias": (HIDDEN,)}
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        shapes |= {
            f"lora.model.layer.{name}.A.weight": (rank, HIDDEN),
            f"lora.model.layer.{name}.B.weight": (HIDDEN, rank),
        }
    parts = {key: torch.randn(shape, generator=chance) for key, shape in shapes.items()}
    parts["pout"][2:-2] *= 0.4  # the pauses: rarer than a word piece
    parts["pout"][-2] *= 1.8  # SS: the agent ends its turns
    return parts


@pytest.fixture
def tiny(monkeypatch, tmp_path, torch):
    """`make(watch, decoding)` gives an open `PaperJaEngine` whose authors' engine is a small one: their runner,
    thinker engine, loader, session and feeder as they are, a thinker of one layer in the place of Qwen3-Omni
    and its compiled cache, and stand-ins for the codec and the talker. `files` are two checkpoints for it;
    `make.students` are two of a thinker with the streaming ear, as `pack` writes them, for `make(ckpt=...)`."""
    from duplexaudio.inference.thinker import engine as machine
    from duplexaudio.inference.thinker import trainer_line_loader as loader
    from duplexaudio.models.thinker import frontend
    from duplexaudio.models.thinker.lora import inject_lora
    from duplexaudio.serving.realtime import canon, codec, session, thinker
    from duplexaudio.serving.realtime.frontend import RoomToneFloor

    nn = torch.nn
    monkeypatch.setattr(machine, "apply_state_machine", machine.apply_state_machine)  # put back after the test
    monkeypatch.setattr(frontend, "TBL_DIM", 4)
    rows = loader.ROW0 + loader.NROWS
    pad, epad, *pauses, ss, se = range(loader.ROW0, rows)
    ids = types.SimpleNamespace(pad_id=pad, epad_id=epad, pause_ids=pauses, sil_start_id=ss, sil_end_id=se)
    files, students = [tmp_path / "model.pt", tmp_path / "other.pt"], [tmp_path / "student.pt", tmp_path / "taught.pt"]
    for seed, file in enumerate(files):
        torch.save(trained(torch, seed), file)
    for seed, file in enumerate(students):
        torch.save(paper_ja.folded(heard_by(torch, seed)[1], started(torch)), file)

    class Cache:  # in the place of the compiled backbone with its cache: a state that every frame moves
        def __init__(self, layer):
            self.layer, self.state = layer, torch.zeros(1, HIDDEN)

        def step(self, read):
            read, layer = read[:, 0] + self.state, self.layer
            self.state = torch.tanh(layer.o_proj(layer.v_proj(read)) + layer.q_proj(read) * layer.k_proj(read))
            return self.state

    class Runner(thinker.ThinkerRunner):
        def load(self, ckpt):
            offline = tower(torch, 9)  # the encoder of the thinker itself: other weights than any ear's
            torch.manual_seed(0)
            lm = nn.Module()
            lm.model, lm.lm_head = nn.Module(), nn.Linear(HIDDEN, rows, bias=False)
            lm.model.embed_tokens, lm.model.layer = nn.Embedding(rows, HIDDEN), nn.Module()
            lm.lm_head.weight.data[: len(TOKENS)] = 2 * torch.randn(len(TOKENS), HIDDEN)  # likelier than a pause
            lm.model.config = types.SimpleNamespace(hidden_size=HIDDEN)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(lm.model.layer, name, nn.Linear(HIDDEN, HIDDEN))
            inject_lora(lm.model, {"q_proj", "k_proj", "v_proj", "o_proj"}, 2, 4, 0.05, torch.float32, "cpu")
            parts = (torch.zeros(loader.NROWS, HIDDEN), torch.zeros(loader.NROWS, HIDDEN))
            parts += (nn.Linear(2 * HIDDEN, HIDDEN, bias=False), torch.float32)
            model = loader._TrainerLineModel(lm, frontend.FrontEnd(HIDDEN), *parts, lora_rank=2)
            loader.load_trainer_line_into(model, str(ckpt))
            if Path(ckpt) in students:
                lm.audio_tower = offline
            tok = types.SimpleNamespace(decode=lambda tokens: "?")
            self.eng = machine.OmniThinkerEngine(model, tok, ids, device="cpu")
            return self.eng

        def arm(self, persona):  # their `prime` without a prompt: a new cache, a new state machine
            self.eng._ct, self.eng.compiled, self.eng.B = Cache(self.eng.model.backbone.layer), True, 1
            self.eng._init_state_machine(**thinker.PRIME_KW)
            self.prompt_len = 0

    class Codec:  # the encoder, the talker and the decoder: codes of the level, of the token and chance, a sound
        forced_ch0, mimi, encoded = (), "their Mimi", 0

        def encode(self, heard):
            Codec.encoded += 1
            return (torch.arange(8) * 37 + int(1000 * float(np.abs(heard).max()))) % CODES

        def reset(self):
            pass

        def start(self, seed):
            self.chance, self.steps = torch.Generator().manual_seed(seed), 0

        def step(self, ch0):
            self.steps += 1
            return self.steps - 2, (torch.randint(0, CODES, (8,), generator=self.chance) + ch0) % CODES

        def decode(self, codes):
            return np.full(FRAME, int(codes.sum()) % 30000, np.int16)

        def end(self):
            pass

    class Core:  # in the place of their `RealtimeEngine`
        def __init__(self, profile, device, verify_md5):
            self.prof, self.device, self._active = profile, torch.device(device), None
            self.gpu, self.silence_codes = types.SimpleNamespace(shutdown=lambda: None), [0] * 8
            self.canon_table = {"c1": {}}

        spec = property(lambda self: self.thinker.spec)

        def run(self, call, *args, **more):
            return call(*args, **more)

        def load(self):
            self.thinker = thinker.ThinkerRunner(self.prof.thinker, device=self.device)  # ours, while `open` loads
            self.thinker.load(self.prof.thinker.ckpt)
            self.talker = self.decoder = Codec()
            self.encoder = codec.StreamingEncoder(self.device, ring_capacity=250, graphed=True)  # ours, as theirs
            self.feeder = canon.Ch0Feeder(self.spec)

        def new_session(self, name, seed, record, rec_dir):
            self.thinker.arm(None)
            self.thinker.begin(name, seed)
            self.encoder.reset()
            self.talker.start(seed)
            floor = RoomToneFloor([[-78.0, -63.0, 1.0]], seed=seed)
            self._active = session.DuplexSession(self, name=name, seeds={}, floor=floor, rec_dir=None, cap_frames=900)
            return self._active

    def make(watch=False, decoding=DECODING, head=None, ckpt=files[0], later=False):
        loaded = types.SimpleNamespace(talker=types.SimpleNamespace(ckpt="talker.st"))
        loaded.thinker = types.SimpleNamespace(ckpt=str(ckpt), decode=decoding)
        profile = types.SimpleNamespace(load_profile=lambda path: loaded, with_overrides=lambda prof, **dotted: prof)
        engine = types.SimpleNamespace(RealtimeEngine=Core, TALKER_TEXT_EMB="")
        monkeypatch.setitem(sys.modules, "duplexaudio.inference.talker.load", types.SimpleNamespace(load_talker=None))
        monkeypatch.setattr(thinker, "ThinkerRunner", Runner)
        monkeypatch.setattr(codec, "StreamingEncoder", lambda device, **settings: Codec())
        place(monkeypatch, engine=engine, thinker=thinker, profile=profile)
        ours = paper_ja.PaperJaEngine("profile_ja_live.yaml", {}, TOKENS, "cpu", watch=watch, head=head)
        ours.open(later=later)
        return ours

    make.students = students
    return make, files


@pytest.mark.parametrize("decoding", [DECODING, WARM])
@pytest.mark.parametrize("mask", [True, False])
def test_our_state_machine_samples_what_the_authors_does_under_the_mask_and_the_nudge(torch, decoding, mask):
    from duplexaudio.inference.thinker import engine
    from duplexaudio.inference.thinker.state_machine import EventFeed

    from saplex.serve.engines import paper_step

    ids = engine.ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)
    given = {key: [value] if key.endswith("bias") else value for key, value in decoding.items()} | {"in_user": [False]}
    whole = {0: "あ".encode(), 1: "い".encode(), 5: "。".encode(), 6: "う".encode()}  # no character of two tokens
    runs = []
    for ours in (False, True):
        content, ear = paper_ja.Mask(whole, SS, PAUSE, ROWS, "cpu"), paper_ja.Ear()
        content.on, ear.bias = mask, 4.0  # the nudge on: it is off as served (decision 0160)
        ear.reset()
        theirs = paper_ja.nudged(paper_ja.masked(engine.apply_state_machine, content), ear)
        apply = paper_step.machine(content, ear, ids, "cpu") if ours else theirs
        for _ in range(2):  # a second conversation starts with no history
            feed = EventFeed(PAD, EPAD, {token: n for n, token in enumerate(PAUSE)}, SS, SE, events_in_input=True)
            feed.silent, hist = True, [[]]
            wishes, chance = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
            for frame in range(600):
                ear.loud = frame % 50 < 8
                logits = 3 * torch.randn(1, ROWS, generator=wishes)
                logits[0, [SS, *PAUSE]] -= 3.0  # long turns: the n-grams of four word pieces come again
                before = logits.clone()
                given |= {"content_logits": logits, "feeds": [feed], "hist": hist, "generators": [chance]}
                runs.append(apply(spec=ids, **given))
                assert torch.equal(logits, before)  # the logits are the caller's
            runs.append(hist)
    assert runs[: len(runs) // 2] == runs[len(runs) // 2 :]
    kinds = [one[1][0] for one in runs[:1201] if len(one) == 3]
    assert kinds.count("content") > 20 and {"ss", "se", "pend", "pause", "pad"} <= set(kinds), set(kinds)


def built(heard, did=None, turns=3):
    """In the place of `head.beside`: the head `heard`, built in a first piece and `turns` turns of noise. `did`
    gets each piece, and ("merge", the trained parts in place) for every renewal of the positions of text."""
    did = [] if did is None else did

    def beside(engine, persona):
        did.append("head")
        yield lambda: did.append(("merge", engine._deltas))
        for turn in range(turns):
            did.append(turn)
            yield
        return heard

    return beside


def held(ours, frames=260, seed=3, deltas=None, **start):
    """A conversation of the engine `ours` with a user who speaks for 10 frames in every 40; returns what its steps
    gave and what the authors' session recorded of it."""
    ours.start(seed, deltas, **start)
    record = ours._session.rec
    outs = [ours.step(LOUD if frame % 40 < 10 else QUIET) for frame in range(frames)]
    given = [(out.kind, out.token, out.pcm.tobytes()) for out in outs]
    kept = [record.fed, record.kinds, record.sampled, record.ch0, record.user_codes, record.agent_codes, ours.frames]
    return given, kept + [{frame: pcm.tolist() for frame, pcm in record.agent_pcm.items()}, len(record.tick_ms)]


@pytest.mark.parametrize("decoding", [DECODING, WARM])
def test_our_step_feeds_samples_and_sounds_what_the_authors_step_does(tiny, torch, read, decoding):
    make, _ = tiny
    ours = make(watch=True, decoding=decoding)
    assert read == [torch.device("cpu")]  # their runner loads the thinker within `weights.straight`
    for mask in (True, False):
        ours.tune(mask=mask, ours=())
        theirs = held(ours)
        kinds = {"ss", "se", "pend", "content", "pause", "pad"} if mask else {"ss", "se", "pend", "content"}
        assert kinds <= set(theirs[1][1])  # the agent takes the floor, speaks, pauses and listens again
        for parts in (("machine",), ("step",), ("tick",), ("tick", "step"), paper_ja.PARTS):
            ours.tune(mask=mask, ours=parts)
            assert held(ours) == theirs, (mask, parts)
    assert held(ours, seed=4) != theirs  # another seed is another conversation


def test_the_tiny_engine_says_the_same_with_and_without_the_compilers_cache(tiny, torch, monkeypatch, tmp_path):
    """The tiny engine compiles nothing itself: a small step beside it is what the cache holds."""
    from torch._dynamo.utils import counters
    from torch.compiler._cache import CacheArtifactManager

    from saplex.serve.engines import compiled

    make, _ = tiny
    monkeypatch.setattr(compiled, "key", lambda profile: "tiny")
    layer = torch.nn.Linear(4, 4)
    said = []
    for process, loaded in (
        ("first", "no compiler's cache tiny: the steps"),
        ("second", "the compiler's cache tiny is"),
    ):
        torch._dynamo.reset()  # as a new process: nothing compiled, an empty folder of the compiler
        counters.clear()
        CacheArtifactManager.clear()
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / process))
        assert compiled.load("profile_ja_live.yaml", tmp_path)[1].startswith(loaded)
        ours = make(watch=True)
        step = torch.compile(lambda vector: torch.tanh(layer(vector)))(torch.ones(1, 4))  # noqa: B023
        said.append((held(ours), step.tolist(), counters["inductor"]["fxgraph_cache_hit"]))
        if process == "first":
            compiled.save("profile_ja_live.yaml", tmp_path)
    torch._dynamo.reset()
    assert said[0][:2] == said[1][:2] and (said[0][2], said[1][2]) == (0, 1)


def test_the_collector_rests_during_a_conversation(tiny):
    import gc

    make, _ = tiny
    ours = make()
    assert gc.isenabled()  # behind the dry conversation of `open`
    ours.start(1)
    ours.step(QUIET)
    assert not gc.isenabled()
    ours.end()
    assert gc.isenabled()


def test_a_swap_of_the_trained_parts_and_a_swap_back_reproduce_the_tokens(tiny, torch):
    make, (_, other) = tiny
    ours = make()
    model = ours._engine.thinker.eng.model
    was = {name: part.clone() for name, part in model._lm.named_parameters()}
    lora = [name for name in was if ".A." in name or ".B." in name]
    assert len(lora) == 8 and len(was) == 18  # two factors for each of q, k, v and o; the base of the model
    first = held(ours)
    bare = held(ours, deltas=paper_ja.BARE)
    now = dict(model._lm.named_parameters())
    assert all(not now[name].any() for name in lora)  # no LoRA is left
    assert all(torch.equal(now[name], part) for name, part in was.items() if name not in lora)  # the base is
    another = held(ours, deltas=str(other))
    assert first != bare and first != another and bare != another
    assert held(ours) == first and held(ours, deltas=paper_ja.BARE) == bare and held(ours, deltas=str(other)) == another
    assert held(ours, deltas=None) == first
    assert all(torch.equal(now[name], part) for name, part in was.items())  # the LoRA is back, the base never moved
    wide = other.with_name("wide.pt")
    torch.save(trained(torch, 5, rank=3), wide)
    with pytest.raises(ValueError, match="rank 3 > allocated rank 2"):
        ours.start(3, str(wide))
    assert str(wide) not in ours._sets and str(other) in ours._sets  # a refused set does not stay on the device
    assert held(ours) == first  # a refused set changes nothing


def test_both_served_profiles_run_mimi_under_cuda_graphs(torch):
    pytest.importorskip("yaml")
    from duplexaudio.serving.realtime.profile import load_profile

    serve = Path(__file__).parents[2] / "configs" / "serve"
    for name in ("profile_ja_live.yaml", "profile_ja.yaml"):
        assert load_profile(serve / name).frontend.mimi_cuda_graph


def test_a_conversation_without_the_head_leaves_what_an_engine_without_one_leaves(tiny, monkeypatch):
    make, _ = tiny
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], turn=types.SimpleNamespace(asked=False))
    monkeypatch.setattr(paper_ja.heads, "beside", built(heard))
    plain = held(make(watch=True))
    ours = make(watch=True, head="話し相手です。")
    ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
    assert held(ours, head=False) == plain
    assert held(ours, deltas=paper_ja.BARE, head=False) != plain and held(ours, head=False) == plain  # behind a swap


def test_with_a_head_pack_the_head_off_is_the_start_pack_alone_and_on_the_head_lora_with_the_head(tiny, monkeypatch):
    make, (start, pack) = tiny
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], turn=script.Turn(), dead=False)
    heard.hear = lambda pcm, loud: None
    monkeypatch.setattr(paper_ja.heads, "beside", built(heard))

    def headed(ckpt):
        ours = make(watch=True, head="話し相手です。", ckpt=ckpt)
        ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
        return ours

    # An engine that is opened puts its state machine in place for all: the one under test is opened last.
    lora = held(headed(pack), head=True)  # the head LoRA as the profile's thinker, with the head
    mouth = held(make(watch=True))  # the start pack alone, in an engine without a head
    ours = headed(start)
    ours.head_pack = str(pack)
    assert held(ours, head=False) == mouth and not ours._engine.thinker.content.asks  # the delegate is banned
    on = held(ours, head=True)
    assert on == lora and on != mouth
    ours.start(3)
    assert ours._engine.thinker.content.asks  # with the head the mouth may delegate
    assert held(ours, head=False) == mouth  # behind the head LoRA: the start pack is back


def test_the_mouth_is_ready_before_its_head_and_a_conversation_meanwhile_runs_with_the_head_off(
    tiny, torch, monkeypatch
):
    """`open(later=True)`, as the worker opens: the head and the check of its pack come before the engine is ready,
    its turns of noise behind (`build`), and the engine ends as `open` leaves it."""
    make, (start, other) = tiny
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], turn=script.Turn(), dead=False)
    heard.hear = lambda pcm, loud: None
    pack = start.with_name("pack.pt")  # a head pack: the start pack with another LoRA
    torch.save(torch.load(start) | {key: part for key, part in torch.load(other).items() if "lora." in key}, pack)
    monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(pack))  # as the worker sets it: before `open`

    def headed(later, did):
        monkeypatch.setattr(paper_ja.heads, "beside", built(heard, did))
        ours = make(watch=True, head="話し相手です。", later=later)
        ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
        return ours

    def weights(ours):  # what a swap copies in place: the LoRA of the backbone, its two tables and its projection
        model = ours._engine.thinker.eng.model
        found = {"pin": model._pin, "pout": model.agent_head.pout, "proj": model._proj.weight}
        return {key: part.clone() for key, part in (found | dict(model._lm.state_dict())).items()}

    # An engine that is opened puts its state machine in place for all: the one under test is opened last.
    mouth, whole = held(make(watch=True)), []  # the start pack alone, in an engine without a head
    today = headed(False, whole)
    opened, was = list(whole), weights(today)
    assert opened == ["head", ("merge", str(pack)), ("merge", None), 0, 1, 2] and today.beside is heard
    on, off = held(today, seed=4, head=True), held(today, head=False)  # with seed 3 the tiny mouth is stuck
    assert on != off
    # A pack that the head may not run on is refused before the engine is ready, as in `open` of today.
    changed = torch.load(pack)
    changed["proj.weight"] = changed["proj.weight"] + 1e-3
    torch.save(changed, pack.with_name("other.pt"))
    with monkeypatch.context() as patch:
        patch.setattr(paper_ja.PaperJaEngine, "head_pack", str(pack.with_name("other.pt")))
        with pytest.raises(ValueError, match="other.pt: not a head LoRA of the profile's thinker"):
            headed(True, [])
    did = []
    ours = headed(True, did)
    # Ready: the head is open and its pack checked; its turns of noise are left, and the mouth cannot delegate.
    assert did == opened[:3] and ours.beside is None and ours._deltas is None
    assert held(ours, head=True) == off == mouth and not ours._engine.thinker.content.asks  # the head off
    assert did == opened[:3]  # nothing of the head ran in that conversation
    pieces = 0
    while ours.build():
        pieces += 1
    assert (pieces, did, ours.beside) == (3, opened, heard) and not ours.build()  # a piece a turn, then the end
    final = weights(ours)
    assert final.keys() == was.keys() and all(torch.equal(part, was[key]) for key, part in final.items())
    assert set(ours._sets) == set(today._sets) == {None, str(pack)}
    assert held(ours, seed=4, head=True) == on and held(ours, head=False) == off  # today's conversations
    assert did == whole


def test_the_head_pack_of_a_head_lora_is_the_pack_it_started_from_with_its_lora_for_either_ear(
    tiny, torch, monkeypatch, tmp_path
):
    from duplexaudio.serving.realtime import profile

    make, (start, _) = tiny
    for name, served, parts in (("mimi", start, trained(torch, 0)), ("ear", make.students[0], heard_by(torch, 0)[1])):
        monkeypatch.setattr(
            profile,
            "load_profile",
            lambda path, file=served: types.SimpleNamespace(thinker=types.SimpleNamespace(ckpt=str(file))),
        )
        run = tmp_path / name
        run.mkdir()
        lora = {key: part for key, part in trained(torch, 7).items() if key.startswith("lora.")}
        torch.save(parts | lora, run / "model.pt")  # the trainer's file of the run: the pack's parts, another LoRA

        def cut(parts, file):
            Path(file).write_bytes(b"a part")
            raise OSError("the container is gone")

        with monkeypatch.context() as patch:  # a write that ends midway leaves no pack: the next call writes it
            patch.setattr(torch, "save", cut)
            with pytest.raises(OSError, match="is gone"):
                paper_ja.head_pack("profile.yaml", run)
        assert not (run / "pack.pt").exists()
        pack = paper_ja.head_pack("profile.yaml", run)
        assert pack == run / "pack.pt" and sorted(file.name for file in run.iterdir()) == ["model.pt", "pack.pt"]
        found, was = torch.load(pack), torch.load(served)
        assert set(found) == set(was) and len(lora) == 8  # the file of a thinker as it is served, the ear folded
        assert all(torch.equal(found[key], lora[key] if key in lora else was[key]) for key in found)
        torch.save(parts, run / "model.pt")
        assert paper_ja.head_pack("profile.yaml", run) == pack and torch.equal(
            torch.load(pack)["lora.model.layer.q_proj.A.weight"], lora["lora.model.layer.q_proj.A.weight"]
        )  # written once
        other = tmp_path / f"other-{name}"
        other.mkdir()
        torch.save(parts | lora | {"pout": parts["pout"] + 1e-3}, other / "model.pt")
        with pytest.raises(ValueError, match=f"other-{name}: not a head LoRA of the thinker of profile.yaml"):
            paper_ja.head_pack("profile.yaml", other)
        assert not (other / "pack.pt").exists()
        # A pack that was written is checked too: for a profile of another pack it is refused, not handed back.
        moved = tmp_path / f"moved-{name}.pt"
        torch.save(was | {"pout": was["pout"] + 1e-3}, moved)
        monkeypatch.setattr(
            profile,
            "load_profile",
            lambda path, file=moved: types.SimpleNamespace(thinker=types.SimpleNamespace(ckpt=str(file))),
        )
        with pytest.raises(ValueError, match=f"{name}: not a head LoRA of the thinker of profile.yaml"):
            paper_ja.head_pack("profile.yaml", run)
    # The engine takes it as its head pack: with the head it runs on that LoRA, without on the start pack.
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], turn=script.Turn(), hear=lambda pcm, loud: None)
    heard.dead = False
    monkeypatch.setattr(paper_ja.heads, "beside", built(heard))
    mouth = held(make(watch=True))
    monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(tmp_path / "mimi" / "pack.pt"))
    ours = make(watch=True, head="話し相手です。")
    ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
    assert held(ours, head=False) == mouth and held(ours, head=True) != mouth and held(ours, head=False) == mouth


def test_the_bias_and_the_net_make_the_mouth_delegate_first_and_once_in_a_turn(tiny, monkeypatch):
    make, _ = tiny
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], hear=lambda pcm, loud: None, fed=[], dead=False)
    heard.turn, heard.head = script.Turn(frames=9, quiet=4, script=True), types.SimpleNamespace(written=[0, 6])
    monkeypatch.setattr(paper_ja.heads, "beside", built(heard))
    ours = make(watch=True, head="話し相手です。")
    ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
    ours.tokens = TOKENS | {6: "３時".encode()}

    def turns(how, **start):
        """The word pieces that the mouth samples in each of its turns, in a conversation tuned with `how`."""
        ours.tune(**how)
        ours._engine.thinker.p.max_cache_len = 4096
        given, kept = held(ours, **start)
        assert all(token != script.DELEGATE for _, token, _ in given)  # no token for the page
        found = []
        for kind, token in zip(kept[1], kept[2], strict=True):
            if kind == "se":
                found.append([])
            elif kind == "content":
                found[-1].append(token)
        return [turn for turn in found if turn]

    plain = turns({})
    assert len(plain) > 2 and not any(turn[0] == script.DELEGATE for turn in plain)  # by itself it hardly asks
    for how in ({"delegate": 60.0}, {"net": True}):
        heard.asked = False
        found = turns(how)
        assert len(found) > 2 and heard.asked
        assert all(turn[0] == script.DELEGATE and script.DELEGATE not in turn[1:] for turn in found)
        assert turns(how, head=False) == turns({}, head=False)  # neither acts without the head
    # With the first word piece of its turn or not in that turn: a moderate bias does not act behind it.
    found = turns({"delegate": 3.0})
    assert {turn[0] == script.DELEGATE for turn in found} == {True, False}  # some turns delegate, not all
    assert not any(script.DELEGATE in turn[1:] for turn in found)
    heard.head.written = [0, 1]  # a script without a number, a time or a name: the net leaves the mouth alone
    assert turns({"net": True}) == plain and turns({}) == plain  # and a tune without them is what it was

    def late(pcm, loud):  # the script has its fact only once the mouth has begun its turn
        kinds = [frame[0] for frame in ours.frames]
        spoken = "content" in kinds[len(kinds) - kinds[::-1].index("se") :] if "se" in kinds else False
        heard.head.written = [0, 6] if spoken else [0, 1]

    heard.hear = late
    assert turns({"net": True}) == plain  # the net forces no delegation in the middle of a sentence


def test_open_reads_the_head_pack_and_stops_for_one_that_is_missing_or_of_another_ear_or_pack(tiny, torch, monkeypatch):
    make, (start, other) = tiny
    heard = types.SimpleNamespace(start=lambda room: None, jobs=[], turn=types.SimpleNamespace(asked=False))
    monkeypatch.setattr(paper_ja.heads, "beside", built(heard))
    mouth = held(make(watch=True))  # the start pack alone, in an engine without a head
    pack = start.with_name("pack.pt")  # a head pack: the start pack with another LoRA
    lora = {key: part for key, part in torch.load(other).items() if key.startswith("lora.")}
    torch.save(torch.load(start) | lora, pack)
    monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(pack))  # as the worker sets it: before `open`
    ours = make(watch=True, head="話し相手です。")
    ours._engine.thinker.p.max_cache_len = 4096  # the tiny thinker has no compiled cache
    assert set(ours._sets) == {None, str(pack)} and ours._deltas is None  # both are read, the start pack is in place
    assert held(ours, head=False) == mouth
    monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(make.students[0]))
    with pytest.raises(ValueError, match="student.pt: not the trained parts of a thinker with this ear"):
        make(head="話し相手です。")
    monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(pack.with_name("missing.pt")))
    with pytest.raises(FileNotFoundError):
        make(head="話し相手です。")
    # A pack of the same shapes that is not the start pack with another LoRA: the two arms would be two mouths.
    for name, changed in (("other.pt", torch.load(other)), ("proj.pt", torch.load(pack))):
        changed["proj.weight"] = changed["proj.weight"] + 1e-3
        torch.save(changed, pack.with_name(name))
        monkeypatch.setattr(paper_ja.PaperJaEngine, "head_pack", str(pack.with_name(name)))
        with pytest.raises(ValueError, match=f"{name}: not a head LoRA of the profile's thinker"):
            make(head="話し相手です。")


def test_a_swap_that_fails_midway_is_followed_by_a_whole_copy_of_the_next_set(tiny, monkeypatch):
    from duplexaudio.inference.thinker import trainer_line_loader as loader

    make, (_, other) = tiny
    ours = make(watch=True)
    first, copy, copies = held(ours), loader._copy_lora_padded, []

    def failing(*factors):
        copies.append(factors)
        if len(copies) == 4:
            raise RuntimeError("out of memory")
        copy(*factors)

    monkeypatch.setattr(loader, "_copy_lora_padded", failing)
    with pytest.raises(RuntimeError, match="out of memory"):
        ours.start(3, str(other))  # the other set is in place in part
    monkeypatch.setattr(loader, "_copy_lora_padded", copy)
    assert held(ours) == first  # the set of the profile is copied whole, though it was the one in place before


def test_a_thinker_with_the_audio_adapter_hears_through_the_authors_encoder_as_before(tiny, torch):
    from duplexaudio.serving.realtime import codec

    make, _ = tiny
    ours = make()
    theirs = type(ours._engine.encoder)
    assert ours.hearing is None and theirs.mimi == "their Mimi" and type(codec.StreamingEncoder("cpu")) is theirs
    encoded = theirs.encoded
    first = held(ours)
    assert theirs.encoded == encoded + 260 and any(first[1][4][5])  # Mimi's codes, every frame
    with pytest.raises(ValueError, match="student.pt: not the trained parts of a thinker with this ear"):
        ours.start(3, str(make.students[0]))
    assert list(ours._sets) == [None]  # a refused set does not stay on the device
    assert held(ours) == first  # and changes nothing


def test_a_thinker_with_the_streaming_ear_reads_at_every_step_what_training_hears(tiny, torch, monkeypatch):
    transformers = pytest.importorskip("transformers")
    from test_ear import extractor

    from saplex.model import ear
    from saplex.serve.engines import paper_step
    from saplex.train import duplex_data, thinker_loss

    make, _ = tiny
    stub = types.SimpleNamespace(from_pretrained=lambda repo, revision: extractor())
    monkeypatch.setattr(transformers, "WhisperFeatureExtractor", stub)
    ours = make(ckpt=make.students[0])
    heard, model = ours.hearing, ours._engine.thinker.eng.model
    assert isinstance(heard, paper_step.Hearing) and ours._engine.encoder is heard and heard.mimi == "their Mimi"
    assert not heard.kept["seen"].any() and heard.kept["peak"].tolist() == [-torch.inf]  # behind the dry conversation
    folded = {key[4:]: part.float() for key, part in torch.load(make.students[0]).items() if key.startswith("ear.")}
    assert all(torch.equal(part, folded[key]) for key, part in heard.encoder.state_dict().items())
    offline = model._lm.audio_tower.state_dict()  # the encoder of the thinker itself is as it was
    assert all(torch.equal(part, tower(torch, 9).state_dict()[key]) for key, part in offline.items())
    monkeypatch.setattr(model, "codes_to_uemb", None)  # never asked
    given, encode = [], heard.encode
    heard.encode = lambda frame: given.append(encode(frame).clone()) or given[-1]
    filters = torch.from_numpy(extractor().mel_filters)
    reader = types.SimpleNamespace(pin=filters, ear=heard.encoder, filters=filters)
    reader.hear = lambda mel: ear.hear(heard.encoder, mel)
    found = []
    for _ in range(2):  # the second conversation hears nothing of the first
        del given[:]
        found.append(held(ours))
        record = ours._session.rec
        assert record.user_codes == [[0] * 8] * 260 and type(ours._engine.talker).encoded == 0
        both = np.stack((np.concatenate(record.user), np.zeros(260 * FRAME, np.float32)), 1)  # the room tone too
        read = lambda blob, dtype, always_2d, both=both: (both, 24000)  # noqa: E731
        info = lambda blob, both=both: types.SimpleNamespace(samplerate=24000, frames=len(both))  # noqa: E731
        monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(read=read, info=info))
        one = {"audio": b"flac", "user_codes": record.user_codes, "meta": types.SimpleNamespace(id="one")}
        wave = duplex_data.user_wave(one)
        wanted = thinker_loss.user(reader, {"audio": np.ones((1, 260), bool), "wave": [wave]})[0]
        assert torch.allclose(torch.cat(given, 1)[0], wanted, atol=1e-6) and wanted.abs().mean() > 0.05
        assert heard.kept["seen"].all() and heard.kept["cache"].any()
        ours.end()  # nothing of the user's audio is left behind the conversation
        assert heard.kept["peak"].tolist() == [-torch.inf]
        assert not any(part.any() for name, part in heard.kept.items() if name != "peak")
    assert found[0] == found[1] and {"content", "ss", "se"} <= set(found[0][1][1])
    ours.start(5)
    assert ours.report()["ear"] == "student"


def test_the_streaming_ear_runs_on_our_step_alone_and_swaps_with_the_trained_parts(tiny, torch, monkeypatch):
    transformers = pytest.importorskip("transformers")
    from test_ear import extractor

    make, files = tiny
    stub = types.SimpleNamespace(from_pretrained=lambda repo, revision: extractor())
    monkeypatch.setattr(transformers, "WhisperFeatureExtractor", stub)
    ours, other = make(ckpt=make.students[0]), str(make.students[1])
    ours.tune(nudge=4.0)  # with the nudge the tiny thinker takes the floor: each set of parts says something of its own
    first = held(ours)
    for parts in ((), ("machine",), ("tick", "machine"), ("step", "machine")):
        with pytest.raises(ValueError, match="the streaming ear needs our tick and our step"):
            ours.tune(ours=parts)
    ours.tune(ours=("tick", "step"), nudge=4.0)  # the authors' state machine under our step
    assert held(ours) == first
    ours.tune(nudge=4.0)
    weights = ours.hearing.encoder.state_dict()
    was, at = (
        {key: part.clone() for key, part in weights.items()},
        {key: part.data_ptr() for key, part in weights.items()},
    )
    another, bare = held(ours, deltas=other), held(ours, deltas=paper_ja.BARE)
    assert first != another and first != bare and another != bare
    assert all(torch.equal(part, was[key]) for key, part in weights.items())  # without the LoRA of the thinker alone
    held(ours, deltas=other)
    taught = {key[4:]: part.float() for key, part in torch.load(other).items() if key.startswith("ear.")}
    assert all(torch.equal(part, taught[key]) and part.data_ptr() == at[key] for key, part in weights.items())
    assert not all(torch.equal(part, was[key]) for key, part in weights.items())
    for adapter in files:  # of a thinker with the audio adapter
        with pytest.raises(ValueError, match="not the trained parts of a thinker with this ear"):
            ours.start(3, str(adapter))
        assert str(adapter) not in ours._sets
    assert held(ours, deltas=other) == another and held(ours) == first
    assert all(torch.equal(part, was[key]) for key, part in weights.items())
