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
from saplex.train.thinker_data import TAIL

pytestmark = pytest.mark.upstream

FRAME = 1920
PAD, EPAD, SS, SE = 20, 21, 35, 36  # the control tokens of the stand-in: PAD, EPAD, pause_0 to pause_12, SS, SE
PAUSE = tuple(range(22, 35))
ROWS, END, ASKS = 40, 9, [7, 8]  # the rows of the logits, the token that ends a turn, the tokens of TAIL
# The ordinary tokens: 痩 is written with two tokens, and the second is a continuation byte alone.
TOKENS = {0: "あ".encode(), 1: "い".encode(), 2: "痩".encode()[:2], 3: "痩".encode()[2:], 4: b"a", 5: "。".encode()}
QUIET, LOUD = np.zeros(FRAME, np.float32), np.full(FRAME, 0.5, np.float32)


@pytest.fixture
def torch(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "third_party" / "awaken" / "src")
    return pytest.importorskip("torch")


class Model:
    """A thinker that notes what it reads and wants to write `wishes`, one for every token it reads after the
    question. A wish is the rows it likes, the best first."""

    def __init__(self, torch, wishes):
        self.torch, self.read, self.wishes = torch, [], list(wishes)
        self._pin, self._dt = torch.arange(PAD, PAD + 17, dtype=torch.float32)[:, None].repeat(1, 4), torch.float32

    def embed_tokens(self, ids):
        return ids[..., None].float().repeat(1, 1, 4)

    def codes_to_uemb(self, frame):
        return -frame.sum(-1, keepdim=True).float().repeat(1, 4)  # a frame is read as minus the sum of its codes

    def step(self, read):  # the compiled thinker: what is read comes back as the hidden state
        self.read.append(int(read.flatten()[0]))
        return read[:, 0]

    def agent_head(self, hidden):
        logits = self.torch.zeros(1, ROWS)
        for rank, row in enumerate(self.wishes.pop(0) if self.wishes else []):
            logits[0, row] = 9.0 - rank
        return logits


def runner(torch, wishes):
    """A runner of `half_duplex` on a stand-in for the authors' runner, loaded, and its model."""
    from duplexaudio.inference.thinker.engine import ThinkerSpec

    model = Model(torch, wishes)
    ids = ThinkerSpec(PAD, EPAD, SS, SE, PAUSE, hidden=4, vocab=ROWS)
    words = types.SimpleNamespace(encode=lambda text, add_special_tokens: ASKS if text == TAIL else [END])

    class Theirs:
        dev, spec, tok = "cpu", ids, words

        def load(self, ckpt):
            self.eng = types.SimpleNamespace(spec=ids, tok=words, model=model, _ct=model)
            return self.eng

        def begin(self, name, seed):
            self._g, self.frames = torch.Generator().manual_seed(seed), 0
            return seed

        def step_kwargs(self, prev_silent):
            return {"in_user": [False], "temperature": 0.0, "se_bias": [0.0], "ss_bias": None, "rep_control": None}

    ours = paper_ja.half_duplex(Theirs, TOKENS)()
    ours.load("model.pt")
    return ours, model


def codes(torch, value):
    return torch.full((8,), value)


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


def test_the_runner_reads_the_question_then_the_tail_then_its_own_answer(torch):
    from duplexaudio.inference.thinker.state_machine import validate_stream

    # After the tail the stream has EPAD, which is not sampled. Then the thinker wants: a Latin letter (あ is next),
    # a continuation byte alone (い is next), pause_2, the first bytes of 痩, the end inside 痩, the end.
    wishes = [[], [], [4, 0], [3, 1], [PAUSE[2]], [], [], [2], [END, 0], [END]]
    ours, model = runner(torch, wishes)
    ours.begin("name", 0)
    out = [ours.step(codes(torch, k)) for k in (1, 2, 3)]
    assert out == [(SS, "ss", SS), (PAD, "pad", PAD), (PAD, "pad", PAD)] and model.read == [-8, -16, -24]
    ours.answer()
    out += [ours.step(codes(torch, 9)) for _ in range(12)]
    fed, kinds, sampled = zip(*out[3:], strict=True)
    assert fed == (SE, EPAD, 0, 1, PAD, PAD, EPAD, 2, 3, SS, PAD, PAD)
    assert kinds == (
        "se",
        "pend",
        "content",
        "content",
        "pause",
        "pend",
        "pend",
        "content",
        "content",
        "ss",
        *["pad"] * 2,
    )
    assert sampled[4] == PAUSE[2]
    # The frame at SE and the frames of the answer are not read, and the SS that ends the answer is not read.
    # After it the frames are read again: each of them costs a step of the thinker, as in the full-duplex engine.
    assert model.read[3:] == [*ASKS, EPAD, 0, 1, PAD, PAD, EPAD, 2, 3, -72, -72]
    assert validate_stream(list(zip(*out, strict=True))[0], ours.spec, require_frame0_ss=True) == []


def test_a_new_conversation_of_the_runner_starts_from_nothing(torch):
    ours, model = runner(torch, [[], [], [2], [], [], [], [0], [END]])
    ours.begin("name", 0)
    ours.step(codes(torch, 1))
    ours.answer()
    assert [ours.step(codes(torch, 1))[1] for _ in range(3)] == ["se", "pend", "content"]  # inside 痩
    ours.begin("name", 1)
    assert ours.step(codes(torch, 1)) == (SS, "ss", SS) and ours.step(codes(torch, 1)) == (PAD, "pad", PAD)
    ours.answer()
    out = [ours.step(codes(torch, 1)) for _ in range(4)]
    assert [one[:2] for one in out] == [(SE, "se"), (EPAD, "pend"), (0, "content"), (SS, "ss")]


class Session:
    def __init__(self, authors, seed):
        self.authors, self.seed, self.frames = authors, seed, 0

    def tick(self, pcm):
        self.frames += 1
        kind = "content" if self.authors.thinker.asked else "pad"
        return types.SimpleNamespace(pcm=np.full(FRAME, 16384, np.int16), fed=5, kind=kind)

    def finalize(self, reason):
        self.authors.calls.append(("finalize", self.seed, reason, self.frames))
        return {"frames": self.frames, "arm": {"prompt_len": 3}, "sid": "left out"}


def authors(monkeypatch, torch):
    """Stand-ins for the modules of the authors' runtime that `open` imports; returns the engine it will build."""
    made = []

    class Engine:
        def __init__(self, profile, device):
            self.profile, self.device, self.calls = profile, device, []
            self.gpu = types.SimpleNamespace(shutdown=lambda: self.calls.append("shutdown"))
            made.append(self)

        def run(self, call, *args, **more):
            return call(*args, **more)

        def load(self):  # what the authors' engine finds in the place of its loader, its table and its runner
            self.thinker = types.SimpleNamespace(asked=False)
            self.thinker.answer = lambda: setattr(self.thinker, "asked", True)
            self.calls.append(("load", load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner.__name__))

        def new_session(self, name, seed, record):
            self.thinker.asked = False
            self.calls.append(("new", name, seed, record))
            return Session(self, seed)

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
    assert theirs.calls[0] == ("load", ours._talker, "talker.st", "HalfDuplex")
    assert (load.load_talker, engine.TALKER_TEXT_EMB) == ("their loader", "data/thinker_text_emb.pt")
    assert thinker.ThinkerRunner.__name__ == "ThinkerRunner"
    # A whole conversation before the engine is ready, and nothing of it is kept.
    frames = sum(paper_ja.DRY)
    assert theirs.calls[1:] == [("new", "saplex-ja", 0, False), ("finalize", 0, "open", frames)]


def test_a_conversation_is_reset_by_start_and_the_question_ends_after_the_quiet_frames(monkeypatch, torch):
    made, _ = authors(monkeypatch, torch)
    ours = paper_ja.PaperJaEngine("profile_ja.yaml", {}, TOKENS, "cpu")
    ours.open()
    (theirs,) = made
    del theirs.calls[:]
    ours.start(3)
    quiet = [ours.step(QUIET) for _ in range(paper_ja.GAP + 2)]  # no speech yet: no question has ended
    heard = [ours.step(frame) for frame in [LOUD, QUIET, LOUD, *[QUIET] * (paper_ja.GAP - 1)]]
    assert {out.kind for out in quiet + heard} == {"none"} and heard[0].token is None
    out = ours.step(QUIET)
    assert isinstance(out, StepOut) and (out.kind, out.token) == ("content", 5)
    assert out.pcm.dtype == np.float32 and out.pcm.shape == (FRAME,) and set(out.pcm) == {0.5}
    assert ours.token_text(2) == "" and ours.token_text(3) == "痩"
    ours.token_text(2)
    ours.start(4)  # the open character, the speech that was heard and the quiet frames are forgotten
    assert ours.token_text(0) == "あ"
    assert [ours.step(QUIET).kind for _ in range(paper_ja.GAP + 2)] == ["none"] * (paper_ja.GAP + 2)
    news = [
        ("new", "saplex-ja", 3, False),
        ("finalize", 3, "start", 2 * paper_ja.GAP + 5),
        ("new", "saplex-ja", 4, False),
    ]
    assert theirs.calls == news
    with pytest.raises(ValueError, match="1920"):
        ours.step(np.zeros(FRAME + 1, np.float32))


def test_report_and_close_end_the_conversation(monkeypatch, torch):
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
    ours.close()
    assert theirs.calls[-2:] == [("finalize", 2, "close", 0), "shutdown"]


def test_pack_writes_the_files_that_a_profile_names(tmp_path, torch):
    safetensors = pytest.importorskip("safetensors.torch")
    torch.save({"pin": torch.ones(2)}, tmp_path / "thinker.pt")
    torch.save({"named": {"a": torch.zeros(2), "b": torch.zeros(1)}, "step": 500}, tmp_path / "warmup.pt")
    torch.save({"named": {"b": torch.ones(1)}, "step": 6000}, tmp_path / "main.pt")
    (tmp_path / "talker.yaml").write_text("candidate: D\n", encoding="utf-8")
    prefix = {"fed": [7, 8, 9], "codes": [[1] * 8, [2] * 8, [3] * 8]}
    phases = [tmp_path / "warmup.pt", tmp_path / "main.pt"]
    out = tmp_path / "out"
    files = paper_ja.pack(out, tmp_path / "thinker.pt", phases, prefix, "サプです。", tmp_path / "talker.yaml")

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
    assert persona == "<|im_start|>system\nサプです。<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    assert np.load(out / names[5]).shape == (3, 8) and np.load(out / names[6]).tolist() == [7, 8, 9]
    assert json.loads((out / names[3]).read_text()) == {"c1": {}, "space": {}, "punct": []}
