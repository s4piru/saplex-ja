"""The thinker wrapper on a tiny random backbone (docs/spec/04-thinker-training.md, "Components"), on the CPU."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from saplex.model import lora, thinker  # noqa: E402
from saplex.model.thinker import CARD, ROWS, Thinker  # noqa: E402

pytestmark = pytest.mark.torch
HIDDEN, HEADS, GROUPS, HEAD, LAYERS, VOCAB = 16, 4, 2, 8, 2, 64
CONTROL = range(40, 57)


class Attention(nn.Module):
    """Causal attention with fewer heads for keys and values than for queries, as in the thinker."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = nn.Linear(HIDDEN, HEADS * HEAD), nn.Linear(HEADS * HEAD, HIDDEN)
        self.k_proj, self.v_proj = nn.Linear(HIDDEN, GROUPS * HEAD), nn.Linear(HIDDEN, GROUPS * HEAD)

    def forward(self, x):
        def heads(y, count):
            y = y.view(*x.shape[:2], count, HEAD).transpose(1, 2)
            return y.repeat_interleave(HEADS // count, dim=1)

        q, k, v = heads(self.q_proj(x), HEADS), heads(self.k_proj(x), GROUPS), heads(self.v_proj(x), GROUPS)
        mixed = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(mixed.transpose(1, 2).reshape(*x.shape[:2], HEADS * HEAD))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(nn.ModuleDict({"self_attn": Attention()}) for _ in range(LAYERS))

    def forward(self, inputs_embeds):
        for layer in self.layers:
            inputs_embeds = inputs_embeds + layer["self_attn"](inputs_embeds)
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.lm_head = Decoder(), nn.Linear(HIDDEN, VOCAB, bias=False)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Thinker(LM(), CONTROL)


def frames(model, codes, fed):
    """The logits of every frame for the user's codes [B, T, 8] and the tokens fed before each frame [B, T]."""
    return model.logits(model(model.fuse(model.hear(codes), model.embed(fed))))


def test_the_counts_of_the_trained_parameters_are_the_papers_at_the_real_dimensions(model):
    real = thinker.parameter_counts(hidden=2048, layers=48, attention=4096, key_value=512)
    assert real == {"adapter": 75_532_288, "proj": 8_388_608, "rows": 69_632, "lora": 13_369_344}
    assert [round(real[group] / 1e6, 2) for group in ("adapter", "proj", "lora")] == [75.53, 8.39, 13.37]
    tiny, held = thinker.parameter_counts(HIDDEN, LAYERS, HEADS * HEAD, GROUPS * HEAD), dict(model.named_parameters())
    for group, names in thinker.GROUPS.items():
        assert sum(held[name].numel() for name in names) == tiny[group]
    assert sum(p.numel() for name, p in held.items() if thinker.is_lora(name)) == tiny["lora"]
    assert sum(p.numel() for p in held.values() if p.requires_grad) == sum(tiny.values())  # nothing else trains


def test_a_new_thinker_computes_what_the_llm_does_and_reads_its_own_rows_for_the_control_tokens(model):
    plain = LM()
    plain.load_state_dict(
        {k.replace(".base.", "."): v for k, v in model.lm.state_dict().items() if ".A." not in k and ".B." not in k}
    )
    ids = torch.tensor([[1, 2, CONTROL[0], CONTROL[3], 63]])
    rows = model.embed(ids)
    assert torch.equal(rows[0, :2], plain.model.embed_tokens(ids[0, :2])) and not rows[0, 2].any()  # PAD reads zero
    mean = plain.model.embed_tokens.weight[: CONTROL.start].mean(0)
    assert torch.allclose(rows[0, 3], mean) and torch.equal(rows[0, 4], plain.model.embed_tokens.weight[63])
    hidden = model(plain.model.embed_tokens(ids))  # LoRA starts at zero
    assert torch.allclose(hidden, plain.model(plain.model.embed_tokens(ids)).last_hidden_state, atol=1e-6)
    logits, base = model.logits(hidden), plain.lm_head(hidden)
    own = slice(CONTROL.start, CONTROL.stop)
    assert torch.allclose(logits[..., own], hidden @ model.pout.t()) and logits.shape == base.shape
    assert torch.equal(logits[..., : CONTROL.start], base[..., : CONTROL.start])
    assert torch.equal(logits[..., CONTROL.stop :], base[..., CONTROL.stop :])
    assert torch.allclose(model.pout, plain.lm_head.weight[: CONTROL.start].mean(0).expand(ROWS, -1))


def test_proj_starts_as_the_sum_of_the_users_frame_and_the_token_and_without_its_first_half_hears_nothing(model):
    codes, fed = torch.randint(CARD, (2, 5, 8)), torch.randint(VOCAB, (2, 5))
    user, tokens = model.hear(codes), model.embed(fed)
    assert user.shape == (2, 5, HIDDEN) and torch.allclose(model.fuse(user, tokens), user + tokens, atol=1e-6)
    other = torch.randint(CARD, (2, 5, 8))
    assert not torch.allclose(frames(model, codes, fed), frames(model, other, fed))
    with torch.no_grad():
        model.proj.weight[:, :HIDDEN] = 0  # [0, I]: the failure case of the paper
    assert torch.equal(frames(model, codes, fed), frames(model, other, fed))


def test_the_trained_parts_are_saved_under_the_authors_keys_and_come_back(model, tmp_path):
    with torch.no_grad():
        for parameter in thinker.trainable_state(model).values():
            parameter.normal_()
    thinker.save_trainable(model, tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt", weights_only=True)
    dense = {"pin", "pout", "proj.weight", "user_codebook_emb.weight", "user_in_proj.weight", "user_in_proj.bias"}
    low = {
        f"lora.model.layers.{k}.self_attn.{name}.{part}.weight"
        for k in range(LAYERS)
        for name in lora.TARGETS
        for part in "AB"
    }
    assert set(saved) == dense | low and saved["pin"].shape == (ROWS, HIDDEN)
    assert saved["proj.weight"].shape == (HIDDEN, 2 * HIDDEN) and saved["user_codebook_emb.weight"].shape[0] == 8 * CARD
    torch.manual_seed(1)
    other = Thinker(LM(), CONTROL)
    other.lm.load_state_dict(model.lm.state_dict())  # the frozen weights come from elsewhere
    thinker.load_trainable(other, tmp_path / "model.pt")
    codes, fed = torch.randint(CARD, (1, 4, 8)), torch.randint(VOCAB, (1, 4))
    model.eval(), other.eval()
    assert torch.equal(frames(model, codes, fed), frames(other, codes, fed))
    del saved["pout"]
    torch.save(saved, tmp_path / "less.pt")
    with pytest.raises(ValueError, match="pout"):
        thinker.load_trainable(other, tmp_path / "less.pt")


def test_a_run_left_at_its_checkpoint_keeps_what_it_trained_on_the_model_it_started_from(model, tmp_path):
    thinker.save_trainable(model, tmp_path / "model.pt")
    start = torch.load(tmp_path / "model.pt", weights_only=True)
    named = thinker.set_stage(model, "1a")  # the names of a checkpoint of the loop
    trained = {name: torch.full_like(parameter, 0.5) for name, parameter in named.items()}
    after = thinker.kept(start, trained)
    assert set(after) == set(start) and any(thinker.is_lora(name) for name in named)
    for name in named:
        assert torch.equal(after[thinker.file_key(name)], trained[name])
    for key in set(start) - {thinker.file_key(name) for name in named}:
        assert torch.equal(after[key], start[key])  # what the stage does not train stays
    torch.save(after, tmp_path / "kept.pt")
    thinker.load_trainable(model, tmp_path / "kept.pt")  # the file of a model
    with pytest.raises(ValueError, match="user_in_proj.bias"):
        thinker.kept({key: value for key, value in start.items() if key != "user_in_proj.bias"}, trained)
    with pytest.raises(ValueError, match="does not hold"):
        thinker.kept(start, {name: value[..., :1] for name, value in trained.items()})


@pytest.mark.parametrize("stage", thinker.STAGES)
def test_a_stage_gives_a_gradient_to_its_parameters_and_to_no_other(model, stage):
    named = thinker.set_stage(model, stage)
    assert list(named) == thinker.trainable_parameters(model, stage)
    groups = {group for group in ("adapter", "proj", "rows") if set(thinker.GROUPS[group]) <= set(named)}
    with_lora = any(thinker.is_lora(name) for name in named)
    assert groups | ({"lora"} if with_lora else set()) == set(thinker.STAGES[stage])
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_()  # with B at zero no gradient reaches A
    codes, fed = torch.randint(CARD, (2, 6, 8)), torch.randint(VOCAB, (2, 6))
    fed[:, 0], fed[:, 1] = CONTROL[15], CONTROL[16]  # SS and SE are read
    frames(model, codes, fed).logsumexp(-1).sum().backward()
    for name, parameter in model.named_parameters():
        assert (parameter.grad is not None and bool(parameter.grad.any())) == (name in named), name
    if "rows" in groups:
        frozen = list(thinker.FROZEN_ROWS.get(stage, ()))
        assert frozen == ([15, 16] if stage == "2" else [])
        for rows in (model.pin, model.pout):
            assert (
                not rows.grad[frozen].any() and rows.grad[1:15].any(1).sum() > 0 and rows.grad[-1].any() != bool(frozen)
            )


def test_a_later_stage_drops_the_gradients_that_an_earlier_one_left(model):
    thinker.set_stage(model, "1a")
    codes, fed = torch.randint(CARD, (1, 4, 8)), torch.randint(VOCAB, (1, 4))
    frames(model, codes, fed).sum().backward()
    assert model.user_in_proj.weight.grad is not None
    thinker.set_stage(model, "2")
    assert model.user_in_proj.weight.grad is None and not model.user_in_proj.weight.requires_grad


def test_a_stage_that_does_not_exist_and_a_wrong_number_of_control_tokens_are_refused(model):
    with pytest.raises(ValueError, match="no stage"):
        thinker.trainable_parameters(model, "5")
    with pytest.raises(ValueError, match="control tokens"):
        Thinker(LM(), range(40, 50))


def test_training_mode_reaches_the_dropout_of_lora_and_nothing_else_of_the_llm(model):
    own = [module.drop for module in model.lm.modules() if isinstance(module, lora.LoRALinear)]
    assert len(own) == 4 * LAYERS and model.training and all(drop.training for drop in own)
    assert not model.lm.training and not model.lm.model.layers[0]["self_attn"].training
    assert not model.eval().training and not any(drop.training for drop in own)
    assert model.train().training and all(drop.training for drop in own) and not model.lm.lm_head.training


def test_without_lora_the_lm_is_the_frozen_one_even_with_a_trained_adapter(model):
    plain = LM()
    plain.load_state_dict(
        {k.replace(".base.", "."): v for k, v in model.lm.state_dict().items() if ".A." not in k and ".B." not in k}
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    for name, p in model.lm.named_parameters():
        if name.endswith(".B.weight"):
            nn.init.normal_(p)
    model.lm.eval()
    x = plain.model.embed_tokens(ids)
    with lora.without(model.lm):
        inside = model.lm.model(x).last_hidden_state
    outside = model.lm.model(x).last_hidden_state
    assert torch.allclose(inside, plain.model(x).last_hidden_state, atol=1e-6)
    assert not torch.allclose(outside, inside, atol=1e-3)
