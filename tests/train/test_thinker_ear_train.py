"""Stages 1a and 1b of a thinker with the streaming ear, on a tiny model (docs/spec/04-thinker-training.md,
"Layouts of one stream" and "Checks built into the trainer"): what the ear gives for a wave, the causality check
on the samples, a run of 1a."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
from test_ear import extractor  # noqa: E402
from test_thinker_ear import student  # noqa: E402

from saplex.model import ear, thinker  # noqa: E402
from saplex.stream import IGNORE  # noqa: E402
from saplex.train import thinker_data, thinker_loss, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
HEAD, TAIL, END, PAD = [1, 2, 3], [4, 5], 9, 0


def wave(samples, seed):
    return (0.1 * np.random.default_rng(seed).standard_normal(samples)).astype(np.float32)


def example(index):
    written = np.random.default_rng(index).integers(10, 30, size=3 + index % 3).tolist()
    return thinker_data.heard(HEAD, wave(ear.STEP * (6 + 3 * (index % 4)), index), TAIL, [*written, END])


def test_an_example_of_the_streaming_ear_is_the_wave_in_whole_frames_never_cut():
    assert thinker_data.STEP == ear.STEP
    heard = wave(3 * ear.STEP + 1, 0)  # one sample more than three frames: four frames
    one = thinker_data.heard(HEAD, heard, TAIL, [7, END])
    assert one["ids"].tolist() == [*HEAD, 0, 0, 0, 0, *TAIL, 7] and int(one["audio"].sum()) == 4
    assert one["targets"].tolist() == [IGNORE] * 8 + [7, END] and not one["codes"].any()
    assert one["wave"].dtype == np.float32 and len(one["wave"]) == 4 * ear.STEP
    assert np.array_equal(one["wave"][: len(heard)], heard) and not one["wave"][len(heard) :].any()
    model = student().eval()
    found = thinker_loss.user(model, thinker_data.batch([one], PAD))
    assert found.shape == (1, 10, 16) and found[0, 3:7].abs().sum(-1).all() and not found[0, 7:].any()
    whole = thinker_data.heard(HEAD, heard[:-1], TAIL, [END])  # whole frames stay as they are
    assert int(whole["audio"].sum()) == 3 and np.array_equal(whole["wave"], heard[:-1])


def test_the_users_vectors_are_those_of_the_path_that_measured_the_ear():
    model = student().eval()
    with torch.no_grad():
        for name, parameter in model.ear.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.02)  # a trained ear
    waves = [wave(ear.STEP * 5, 1), wave(ear.STEP * 9, 2)]  # two lengths in one batch
    batch = thinker_data.batch([thinker_data.heard(HEAD, one, TAIL, [END]) for one in waves], PAD)
    found = thinker_loss.user(model, batch)
    for row, one in enumerate(waves):
        # M7-B5 heard a clip as `ear.stream` gives it, through the mel of `ear.causal`: one frame more, of silence.
        mel = ear.causal(extractor())([ear.stream(one)])["input_features"]
        theirs = ear.hear(model.ear, mel)[0]
        frames = len(one) // ear.STEP
        assert theirs.shape[0] == frames + 1
        assert torch.allclose(found[row, 3 : 3 + frames], theirs[:frames], atol=1e-5)
    with torch.autocast("cpu", torch.bfloat16):  # as the loss calls it: the mel stays in float32
        assert torch.equal(thinker_loss.user(model, batch), found)
    read = thinker_loss.inputs(model, batch)
    assert torch.equal(read[0, 3:8], found[0, 3:8]) and torch.equal(read[0, :3], model.embed(torch.tensor(HEAD)))
    assert torch.equal(read[0, 8:10], model.embed(torch.tensor(TAIL)))  # the tail of the shorter row
    with pytest.raises(ValueError, match="frames of audio"):
        thinker_loss.user(model, batch | {"wave": [waves[0][:-1], waves[1]]})


def cuts(batch, count):
    """The first `count` seeds whose cut lies in the audio of every row of `batch`, each with its cut."""
    inside = [(seed, int(np.random.default_rng(seed).integers(1, batch["ids"].shape[1]))) for seed in range(100)]
    return [(seed, cut) for seed, cut in inside if batch["audio"][:, cut - 1 : cut + 1].all()][:count]


def test_the_causality_check_draws_the_samples_behind_the_cut_anew_and_finds_a_centred_mel(monkeypatch):
    model = student()
    model.ear.positional_embedding.positional_embedding.zero_()  # the vectors of the tiny ear are of its audio alone
    batch = thinker_data.batch([example(index) for index in (1, 2)], PAD)
    seen, real = [], thinker_train.hidden
    monkeypatch.setattr(thinker_train, "hidden", lambda tiny, one: (seen.append(one), real(tiny, one))[1])
    for seed in range(5):
        thinker_train.check_causal(model, batch, seed)
    assert model.training
    (seed, cut), *_ = found = cuts(batch, 3)
    assert len(found) == 3 and cut > len(HEAD)
    seen.clear()
    thinker_train.check_causal(model, batch, seed)
    first, other = seen[:2]
    assert first is batch and np.array_equal(other["audio"], batch["audio"])  # a frame stays a frame
    assert np.array_equal(other["ids"][:, :cut], batch["ids"][:, :cut])
    kept = ear.STEP * (cut - len(HEAD))  # the samples of the frames before the cut
    for old, new in zip(batch["wave"], other["wave"], strict=True):
        assert len(new) == len(old) and new.dtype == np.float32 and np.array_equal(new[:kept], old[:kept])
        assert not np.isclose(new[kept:], old[kept:]).any()
    # A mel frame around its centre, as the offline extractor has it, reads 40 samples of the next frame.
    mel = ear.mel
    monkeypatch.setattr(ear, "mel", lambda filters, samples, peak: mel(filters, samples.roll(-ear.LEAD, -1), peak))
    for seed, _ in found:
        with pytest.raises(RuntimeError, match="not causal"):
            thinker_train.check_causal(model, batch, seed)


def test_stage_1a_trains_the_ear_alone_and_writes_without_its_dropout(tmp_path):
    model = student()
    start = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    named, adam = thinker_train.optimizer(model, "1a", {"adapter": 1e-3})
    assert set(named) == set(model.heard) and [len(group["params"]) for group in adam.param_groups] == [len(named)]
    with pytest.raises(ValueError, match="the rates are for"):
        thinker_train.optimizer(model, "1a", {"adapter": 1e-3, "lora": 1e-3})  # the rates of the audio adapter
    assert [
        len(g["params"]) for g in thinker_train.optimizer(model, "1b", {"adapter": 1e-3, "lora": 1e-3})[1].param_groups
    ] == [
        len(named),
        16,
    ]
    settings = {"steps": 3, "batch": 2, "accumulate": 2, "rates": {"adapter": 1e-3}}
    reached = thinker_train.run(tmp_path, model, "1a", settings, 8, example, PAD, 0, "m", time.time() + 600)
    assert reached == 3
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, start[name]) != (name in model.heard), name
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert set(saved["named"]) == set(model.heard)
    # What the model writes is read in evaluation mode: the dropout of the ear's LoRA is off, the mode comes back.
    asked = []
    model.lm.generate = lambda **given: (asked.append(given), torch.tensor([[7, END], [8, END]]))[1]
    prompts = [thinker_data.heard(HEAD, wave(ear.STEP * frames, frames), TAIL, [END]) for frames in (2, 4)]
    first = thinker_train.write(model, prompts, 5, END, PAD)
    assert first == thinker_train.write(model, prompts, 5, END, PAD) == [[7, END], [8, END]] and model.training
    assert torch.equal(asked[0]["inputs_embeds"], asked[1]["inputs_embeds"])
    assert asked[0]["attention_mask"].tolist() == [[0, 0, 1, 1, 1, 1, 1, 1, 1], [1] * 9]
    short = thinker_train.write(
        model, prompts, 5, END, PAD, lambda tiny, batch: thinker_loss.inputs(tiny, batch)[:, 1:]
    )
    assert short == first and asked[2]["inputs_embeds"].shape[1] == 8  # what the decoder reads is the reader's


def test_the_settings_of_the_streaming_ear_are_those_of_the_plan():
    import tomllib

    stages = Path(__file__).parents[2] / "configs" / "stages"
    read = {
        name: tomllib.loads((stages / f"{name}.toml").read_text(encoding="utf-8"))["student"] for name in ("1a", "1b")
    }
    # 1a with stream batches of at most 60 s: a stream row of step 0 was worse (docs/reports/M7-B11-1a-student.md).
    assert read["1a"] == {"steps": 1000, "every": 250, "streams": 60, "rates": {"adapter": 5e-5}}
    # 1b on the fresh questions: a pack every 250 of 2,000, the streams of 1a in its read-out, the details 2.5 times.
    assert read["1b"] == {
        "steps": 2000,
        "every": 250,
        "streams": 60,
        "details": 2.5,
        "rates": {"adapter": 2e-5, "lora": 1e-4},
    }
    for stage, settings in read.items():
        assert set(settings["rates"]) == set(thinker.STUDENT[stage])
    assert thinker.STUDENT["2"] == thinker.STAGES["2"] and "adapter" not in thinker.STUDENT["4b"]
    for stage in ("3b", "4a", "4b"):  # the rates of the Mimi ear but the ear's, which is frozen from stage 2 on
        whole = tomllib.loads((stages / f"{stage}.toml").read_text(encoding="utf-8"))
        assert whole["student"] == {"rates": {k: v for k, v in whole["rates"].items() if k != "adapter"}}
        assert set(whole["student"]["rates"]) == set(thinker.STUDENT[stage])
