"""The thinker with the streaming ear on a tiny random backbone and encoder (docs/spec/04-thinker-training.md,
"Components" and "Stages"), on the CPU."""

import pytest

torch = pytest.importorskip("torch")
from test_ear import WIDTH, Encoder, extractor, mel_frames  # noqa: E402
from test_thinker import CONTROL, HIDDEN, LAYERS, LM, VOCAB  # noqa: E402
from torch import nn  # noqa: E402

from saplex.model import ear, lora, thinker  # noqa: E402
from saplex.model.thinker import Thinker  # noqa: E402
from saplex.train import ear_train  # noqa: E402

pytestmark = pytest.mark.torch


def encoder():
    """A copy of the audio encoder whose vectors are as wide as the rows of the tiny LLM."""
    made = Encoder()
    made.proj2 = nn.Linear(WIDTH, HIDDEN)
    return made


def student(seed=0):
    torch.manual_seed(seed)
    heard = encoder()
    ear_train.adopt(heard)
    return Thinker(LM(), CONTROL, heard, torch.from_numpy(extractor().mel_filters))


def drops(model):
    return [module.drop.training for module in model.ear.modules() if isinstance(module, lora.LoRALinear)]


def test_the_ear_of_a_thinker_is_the_student_with_lora_on_its_attention_and_trains_table_7():
    torch.manual_seed(0)
    heard = encoder()
    before = ear.hear(heard, mel_frames(6)).detach()
    ear_train.adopt(heard)
    named = set(ear_train.trained(heard))
    assert isinstance(heard.layers[0].self_attn.q_proj, lora.LoRALinear) and heard.layers[1].fc1.A.weight.shape[0] == 32
    assert heard.layers[0].self_attn.out_proj.B.weight.shape == (WIDTH, ear_train.RANK)
    assert {"conv2d1.weight", "conv2d3.bias", "conv_out.weight", "proj1.A.weight", "layers.0.fc2.B.weight"} <= named
    assert {f"layers.1.self_attn.{name}.{part}.weight" for name in ear_train.ATTENTION for part in "AB"} <= named
    # What the student trained whole is the frozen base now, and nothing else of the encoder trains.
    assert not any(".base." in name or "norm" in name or name.startswith("ln_post") for name in named)
    assert len(named) == 7 + 2 * (6 * LAYERS + 2)  # the convolutions; A and B of six layers a block, of two at the end
    assert torch.allclose(ear.hear(heard.eval(), mel_frames(6)), before, atol=1e-6)  # a new ear is the student


def test_a_pack_of_the_streaming_ear_has_the_ears_trained_set_and_comes_back(tmp_path):
    model = student()
    state = thinker.trainable_state(model)
    ears = {key for key in state if key.startswith("ear.")}
    assert ears == {f"ear.{name}" for name in ear_train.trained(model.ear)} == set(model.heard)
    low = {
        f"lora.model.layers.{k}.self_attn.{name}.{part}.weight"
        for k in range(LAYERS)
        for name in lora.TARGETS
        for part in "AB"
    }
    assert set(state) - ears == {"pin", "pout", "proj.weight"} | low  # no key of the audio adapter
    assert not hasattr(model, "user_in_proj") and not hasattr(model, "user_codebook_emb")
    with torch.no_grad():
        for parameter in state.values():
            parameter.normal_()
    thinker.save_trainable(model, tmp_path / "model.pt")
    assert set(torch.load(tmp_path / "model.pt", weights_only=True)) == set(state)
    other = student(seed=1)
    other.lm.load_state_dict(model.lm.state_dict())  # the frozen weights come from elsewhere,
    frozen = {name: value for name, value in model.ear.state_dict().items() if f"ear.{name}" not in ears}
    other.ear.load_state_dict(frozen, strict=False)  # the base student's too
    mel = mel_frames(5)
    assert not torch.allclose(model.eval().hear(mel), other.eval().hear(mel), atol=1e-4)
    thinker.load_trainable(other, tmp_path / "model.pt")
    assert torch.equal(model.hear(mel), other.hear(mel)) and model.hear(mel).shape == (1, 5, HIDDEN)
    assert torch.equal(model.hear(mel), ear.hear(model.ear, mel))
    fed = torch.randint(VOCAB, (1, 5))
    assert torch.equal(
        model.logits(model(model.fuse(model.hear(mel), model.embed(fed)))),
        other.logits(other(other.fuse(other.hear(mel), other.embed(fed)))),
    )


def test_the_keys_of_a_pack_do_not_depend_on_the_stage_and_a_pack_of_stage_2_loads_into_stage_1b(tmp_path):
    model = student()
    before = list(thinker.trainable_state(model))
    for stage in thinker.STAGES:
        thinker.set_stage(model, stage)
        assert list(thinker.trainable_state(model)) == before, stage
    thinker.set_stage(model, "2")  # the ear is frozen, and still in the pack
    thinker.save_trainable(model, tmp_path / "model.pt")
    other = student(seed=1)
    thinker.set_stage(other, "1b")
    thinker.load_trainable(other, tmp_path / "model.pt")
    for key, value in thinker.trainable_state(other).items():
        assert torch.equal(value, thinker.trainable_state(model)[key]), key


def test_a_pack_of_the_other_ear_is_refused(tmp_path):
    torch.manual_seed(0)
    mimi, heard = Thinker(LM(), CONTROL), student()
    thinker.save_trainable(mimi, tmp_path / "mimi.pt")
    thinker.save_trainable(heard, tmp_path / "student.pt")
    with pytest.raises(ValueError, match="does not hold the trained parts"):
        thinker.load_trainable(heard, tmp_path / "mimi.pt")
    with pytest.raises(ValueError, match="does not hold the trained parts"):
        thinker.load_trainable(mimi, tmp_path / "student.pt")
    thinker.load_trainable(mimi, tmp_path / "mimi.pt")  # its own still loads
    assert mimi.ear is None and thinker.stages(mimi) is thinker.STAGES and thinker.groups(mimi) is thinker.GROUPS


def test_no_parameter_of_the_ear_is_a_lora_of_the_thinker():
    model = student()
    names = [name for name, _ in model.named_parameters() if name.startswith("ear.")]
    assert any(name.endswith(".A.weight") for name in names) and not any(thinker.is_lora(name) for name in names)
    assert all(thinker.file_key(name) == name for name in names)
    own = [module for module in model.ear.modules() if isinstance(module, lora.LoRALinear)]
    with lora.without(model.lm):  # the frozen thinker still hears through the whole ear
        assert len(own) == 6 * LAYERS + 2 and not any(module.off for module in own)
        assert all(module.off for module in model.lm.modules() if isinstance(module, lora.LoRALinear))


@pytest.mark.parametrize("stage", thinker.STAGES)
def test_stage_1a_trains_the_ear_alone_1b_the_lora_too_and_later_stages_nothing_of_the_ear(stage):
    model = student()
    named = thinker.set_stage(model, stage)
    assert list(named) == thinker.trainable_parameters(model, stage)
    ears = {name for name in named if name.startswith("ear.")}
    assert ears == (set(model.heard) if stage in ("1a", "1b") else set())
    assert any(thinker.is_lora(name) for name in named) == (stage != "1a")
    assert ("pin" in named) == (stage not in ("1a", "1b", "head"))  # the head LoRA is the LoRA alone
    assert ("proj.weight" in named) == (stage in ("3b", "4a", "4b"))
    assert set(named) - ears == {
        name for name in named if thinker.is_lora(name) or name in ("pin", "pout", "proj.weight")
    }
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.02)  # with B at zero no gradient reaches A
    fed = torch.randint(VOCAB, (2, 6))
    fed[:, 0], fed[:, 1], fed[:, 2] = CONTROL[15], CONTROL[16], CONTROL[3]  # SS and SE, frozen in stage 2, and a pause
    model.logits(model(model.fuse(model.hear(mel_frames(6, batch=2)), model.embed(fed)))).logsumexp(-1).sum().backward()
    for name, parameter in model.named_parameters():
        assert (parameter.grad is not None and bool(parameter.grad.any())) == (name in named), name


def test_a_frozen_ear_hears_without_dropout_and_one_that_trains_with_it():
    model, mel = student(), mel_frames(8)
    with torch.no_grad():
        for name, parameter in model.ear.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_()  # a LoRA that a stage trained: its dropout shows
    assert not model.ear.training and all(drops(model))  # a new model: what the ear trains asks for a gradient
    thinker.set_stage(model, "2")
    assert model.training and not any(drops(model))  # at once, and whatever sets the mode again
    model.eval()
    model.train()
    assert model.training and not model.ear.training and not any(drops(model))
    assert all(module.drop.training for module in model.lm.modules() if isinstance(module, lora.LoRALinear))
    assert torch.equal(model.hear(mel), model.hear(mel))
    thinker.set_stage(model, "1a")
    assert all(drops(model)) and not model.ear.training
    assert not torch.equal(model.hear(mel), model.hear(mel))
    assert not any(drops(model.eval())) and torch.equal(model.hear(mel), model.hear(mel))
    assert all(drops(model.train()))


def test_a_folded_ear_hears_what_the_ear_with_its_lora_hears_and_has_no_lora_left():
    model, mel = student().eval(), mel_frames(8)
    with torch.no_grad():
        for name, parameter in model.ear.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.05)  # a LoRA that training moved
    plain = ear.hear(encoder(), mel)  # another encoder: the fold is told from no LoRA at all
    wanted = model.hear(mel)
    names = set(model.ear.state_dict())
    assert lora.merge(model.ear) == 6 * LAYERS + 2
    assert not any(isinstance(module, lora.LoRALinear) for module in model.ear.modules())
    assert set(model.ear.state_dict()) == {name.replace(".base.", ".") for name in names if ".base." in name} | {
        name for name in names if not any(part in name for part in (".base.", ".A.", ".B."))
    }
    assert torch.allclose(model.hear(mel), wanted, atol=1e-5) and not torch.allclose(plain, wanted, atol=1e-2)
    assert lora.merge(model.ear) == 0 and torch.allclose(model.hear(mel), wanted, atol=1e-5)


def test_a_fold_sums_in_float32_and_keeps_the_type_of_the_frozen_layer():
    torch.manual_seed(0)
    root = nn.Sequential(nn.Linear(4, 3).to(torch.bfloat16))
    lora.inject(root, ("0",), rank=2)
    with torch.no_grad():
        root[0].B.weight.normal_()
    wanted = root[0].base.weight.float() + lora.ALPHA / lora.RANK * root[0].B.weight @ root[0].A.weight
    assert lora.merge(root) == 1 and root[0].weight.dtype == torch.bfloat16
    assert torch.equal(root[0].weight, wanted.to(torch.bfloat16))
