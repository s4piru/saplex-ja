"""The rows of `saplex.cloud.profile_step` that hold the engine's streaming ear against training (`equal`, `long`),
on a tiny thinker, on the CPU: the reference is the trainer's ear from its files, through the trainer's own loss."""

import copy
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
from test_ear import extractor  # noqa: E402
from test_thinker import CONTROL, LM  # noqa: E402
from test_thinker_ear import encoder  # noqa: E402

from saplex.cloud import profile_step  # noqa: E402
from saplex.model import lora, thinker  # noqa: E402
from saplex.serve.engines import paper_step  # noqa: E402
from saplex.train import duplex_data, ear_train, thinker_loss  # noqa: E402

pytestmark = pytest.mark.torch
FRAME = profile_step.FRAME


@pytest.fixture
def files(tmp_path, monkeypatch):
    """soundfile, which keeps the 16 bits of FLAC, and the extractor of the model volume, as stand-ins."""

    def write(blob, both, rate, format, subtype):
        assert (rate, format, subtype) == (24000, "FLAC", "PCM_16")
        np.save(blob, np.round(both * 32767).astype(np.int16))

    read = lambda blob, dtype, always_2d: (np.load(blob).astype(dtype) / 32767, 24000)  # noqa: E731
    info = lambda blob: SimpleNamespace(samplerate=24000, frames=len(np.load(blob)))  # noqa: E731
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(write=write, read=read, info=info))
    whisper = SimpleNamespace(from_pretrained=lambda repo, revision: extractor())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(WhisperFeatureExtractor=whisper))
    monkeypatch.setattr(profile_step.volume, "RUNS_MOUNT", str(tmp_path))
    return tmp_path


def moved(named, seed):
    chance = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in named:
            parameter += 0.05 * torch.randn(parameter.shape, generator=chance)


def trained(folder):
    """A thinker with the streaming ear as the trainer loads it, and what the engine has of it: the thinker's own
    audio encoder, the student that every ear starts from as a file, the trainer's checkpoint."""
    torch.manual_seed(0)
    tower = encoder().eval().requires_grad_(False)
    first = copy.deepcopy(tower)
    moved(ear_train.student(first).values(), 1)
    Path(folder, ear_train.BASE).parent.mkdir(parents=True)
    ear_train.save(first, Path(folder, ear_train.BASE))
    heard = copy.deepcopy(tower)
    ear_train.adopt(heard, Path(folder, ear_train.BASE))
    model = thinker.Thinker(LM(), CONTROL, heard, torch.from_numpy(extractor().mel_filters)).eval()
    moved([parameter for name, parameter in model.named_parameters() if name in model.heard], 2)
    thinker.save_trainable(model, folder / "model.pt")
    lm = SimpleNamespace(audio_tower=tower)
    core = SimpleNamespace(device="cpu", run=lambda call: call())
    core.thinker = SimpleNamespace(eng=SimpleNamespace(model=SimpleNamespace(_lm=lm)))
    return model, core, folder / "model.pt"


def channel(frames, seed=3):
    level = np.repeat(np.geomspace(1e-3, 0.3, 6), -(-FRAME * frames // 6))[: FRAME * frames]
    return (level * np.random.default_rng(seed).standard_normal(FRAME * frames)).astype(np.float32)


class Engine:
    """In the place of the paper engine: the ear of `model`, as the engine serves it."""

    def __init__(self, model, core):
        folded = copy.deepcopy(model.ear)
        lora.merge(folded)
        self.hearing, self._engine, self.calls = paper_step.Hearing(folded, model.filters, None), core, []

    def tune(self, **how):
        self.calls.append(("tune", how))


def converse(engine, pcm, seed, variant):
    engine.calls.append(("converse", pcm.size // FRAME, seed))
    for frame in pcm.reshape(-1, FRAME):
        engine.hearing.encode(frame)


def test_a_measured_record_has_the_user_on_channel_0_and_gives_the_engine_what_its_flac_holds(files):
    pcm = channel(3)
    one, read = profile_step.record(np.concatenate((pcm, pcm[:100])))  # whole frames alone
    stored = np.load(io.BytesIO(one["audio"]))
    assert stored.shape == (3 * FRAME, 2) and stored.dtype == np.int16 and not stored[:, 1].any()
    assert len(one["user_codes"]) == 3 and one["meta"].id == "measured"
    assert read.dtype == np.float32 and np.array_equal(read, stored[:, 0].astype(np.float32) / 32767)
    assert np.abs(read - pcm).max() < 1 / 32767 and not np.array_equal(read, pcm)  # in 16 bits, as a build stores it


def test_the_reference_is_the_ear_of_the_trainers_checkpoint_through_the_trainers_loss(files):
    model, core, file = trained(files)
    one, _ = profile_step.record(channel(12))
    wanted = thinker_loss.user(model, {"audio": np.ones((1, 12), bool), "wave": [duplex_data.user_wave(one)]})[0]
    tower = core.thinker.eng.model._lm.audio_tower
    own = copy.deepcopy(tower.state_dict())
    reader = profile_step.trainer(core, file)
    found = profile_step.taught(reader, one)
    assert torch.equal(found, wanted) and not found.requires_grad
    assert not any(module.drop.training for module in reader.ear.modules() if isinstance(module, lora.LoRALinear))
    assert sum(isinstance(module, lora.LoRALinear) for module in reader.ear.modules()) == 14  # nothing is folded
    assert all(torch.equal(part, own[key]) for key, part in tower.state_dict().items())  # the engine's is as it was
    # In float32 whatever the type of the thinker's encoder: what bf16 rounds.
    tower.to(torch.bfloat16)
    exact = profile_step.trainer(core, file, exact=True)
    assert {parameter.dtype for parameter in exact.ear.parameters()} == {torch.float32}
    assert (profile_step.taught(exact, one) - wanted).abs().max() < 0.02  # the frozen layers were rounded to bf16


def test_apart_is_the_difference_of_a_frame_as_a_share_of_the_mean_value_and_the_least_cosine():
    wanted = torch.tensor([[3.0, -4.0], [0.0, 1.0]])
    none = {"mean": 0, "worst": 0, "at": 0, "cosine": 1}
    assert profile_step.apart(wanted.to(torch.bfloat16), wanted) == pytest.approx(none)
    found = profile_step.apart(torch.tensor([[3.0, -2.0], [1.0, 0.0]]), wanted)
    assert found == pytest.approx({"mean": 1 / 2, "worst": 1 / 2, "at": 0, "cosine": 0}, abs=1e-6)
    assert profile_step.apart(1.5 * wanted, wanted)["mean"] == pytest.approx(0.5)
    late = profile_step.apart(torch.tensor([[3.0, -4.0], [0.0, 3.0]]), wanted)  # the worst frame is named
    assert (late["worst"], late["at"]) == (pytest.approx(1 / 2), 1)


def test_the_engines_ear_is_held_against_training_over_a_conversation_without_room_tone(files, monkeypatch):
    model, core, file = trained(files)
    engine = Engine(model, core)
    monkeypatch.setattr(profile_step, "converse", converse)
    encode = engine.hearing.encode
    found = profile_step.equal(engine, channel(110), file)
    assert engine.calls == [("tune", {"floor": False}), ("converse", 110, profile_step.SEED), ("tune", {})]
    assert engine.hearing.encode == encode and "encode" not in vars(engine.hearing)
    assert found["frames"] == 110 and found["served"]["mean"] < 1e-5 and found["served"]["cosine"] > 0.99999
    assert found["rounding"]["worst"] == 0.0 and found["passes"] is False  # on a CPU training is in float32 too
    # An ear that hears another stream is far from it: one frame late.
    late = Engine(model, core)
    late.hearing.encode(np.zeros(FRAME, np.float32))
    assert profile_step.equal(late, channel(110), file)["served"]["mean"] > 100 * found["served"]["mean"]


def given(monkeypatch, served, rounded, exact):
    """An engine whose ear gives the vectors `served` a step, where training gives `rounded` and, in float32,
    `exact`."""
    frames = iter(served)
    hearing = SimpleNamespace(encode=lambda frame: next(frames)[None, None], reset=lambda: None)
    core = SimpleNamespace(run=lambda call: call())
    monkeypatch.setattr(profile_step, "record", lambda pcm: ("the record", pcm))
    monkeypatch.setattr(profile_step, "converse", converse)
    monkeypatch.setattr(profile_step, "trainer", lambda core, file, exact=False: "float32" if exact else "bf16")
    monkeypatch.setattr(profile_step, "taught", lambda model, one: exact if model == "float32" else rounded)
    return SimpleNamespace(hearing=hearing, tune=lambda **how: None, _engine=core, calls=[])


@pytest.mark.parametrize(("noise", "passes"), [(1.0, True), (3.0, False)])
def test_the_ear_passes_within_two_roundings_of_training(monkeypatch, noise, passes):
    chance = torch.Generator().manual_seed(0)
    exact = torch.randn(40, 16, generator=chance)
    rounded = exact + 0.01 * torch.randn(40, 16, generator=chance)
    served = exact + 0.01 * noise * torch.randn(40, 16, generator=chance)
    engine = given(monkeypatch, served, rounded, exact)
    found = profile_step.equal(engine, np.zeros(40 * FRAME, np.float32), "model.pt")
    assert found["passes"] is passes and found["rounding"]["mean"] == pytest.approx(0.01, rel=0.1)
    assert found["served"]["mean"] == pytest.approx(0.01 * (1 + noise**2) ** 0.5, rel=0.1)


def wrong(frames, at):
    """Vectors of training in float32 and in bf16, and those of an ear that is closer than the rounding at every
    frame but `at`, where it gives the vector of the frame before."""
    chance = torch.Generator().manual_seed(0)
    exact = torch.randn(frames, 64, generator=chance)
    rounded = exact + 0.01 * torch.randn(frames, 64, generator=chance)
    served = rounded + 0.002 * torch.randn(frames, 64, generator=chance)
    served[at] = served[at - 1]
    return served, rounded, exact


def test_one_wrong_vector_in_a_hundred_fails_the_ear_though_the_mean_is_within_the_rounding(monkeypatch):
    (served, rounded, exact), pcm = wrong(100, 61), np.zeros(100 * FRAME, np.float32)
    found = profile_step.equal(given(monkeypatch, served, rounded, exact), pcm, "model.pt")
    assert found["served"]["mean"] < profile_step.ROUNDINGS * found["rounding"]["mean"]  # the mean does not see it
    assert found["served"]["at"] == 61 and found["served"]["worst"] > 50 * found["rounding"]["worst"]
    assert found["passes"] is False
    served[61] = rounded[61]
    assert profile_step.equal(given(monkeypatch, served, rounded, exact), pcm, "model.pt")["passes"] is True


def test_the_long_row_holds_each_minute_against_trainings_own_rounding_there(monkeypatch):
    (served, rounded, exact), pcm = wrong(300, 261), np.zeros(300 * FRAME, np.float32)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(profile_step, "MINUTE", 100)
    found = profile_step.long(given(monkeypatch, served, rounded, exact), pcm, "model.pt")
    first, last = found["first"], found["last"]
    assert first["rounding"] == pytest.approx(profile_step.apart(rounded[:100], exact[:100]))
    assert last["rounding"] == pytest.approx(profile_step.apart(rounded[-100:], exact[-100:]))
    assert first["passes"] is True and first["worst"] < first["rounding"]["worst"]
    assert last["mean"] < profile_step.ROUNDINGS * last["rounding"]["mean"]
    assert last["passes"] is False and last["at"] == 61  # the frame, counted in its minute


def test_the_long_row_steps_the_ear_alone_and_compares_its_first_and_last_minute(files, monkeypatch):
    model, core, file = trained(files)
    engine = Engine(model, core)
    waits = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: waits.append(1))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 7 + len(waits))
    monkeypatch.setattr(profile_step, "MINUTE", 30)
    engine.hearing.encode(np.ones(FRAME, np.float32))  # of a conversation before: the row starts from nothing
    found = profile_step.long(engine, channel(140), file)
    assert found["frames"] == 140 and found["allocated"] == [8, 148] and len(waits) == 141
    for part in ("first", "last"):
        assert found[part]["mean"] < 1e-5 and found[part]["cosine"] > 0.99999 and found[part]["step"]["p99"] > 0
        assert found[part]["rounding"]["worst"] == 0.0 and found[part]["passes"] is False  # float32 on a CPU
    assert not engine.hearing.kept["seen"].any() and not engine.hearing.kept["cache"].any()  # and leaves nothing
