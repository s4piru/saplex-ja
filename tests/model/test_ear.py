"""The new layers of the ear (docs/plans/plan-v2.md, amendment 1), on the CPU."""

import pytest

torch = pytest.importorskip("torch")

import test_thinker  # noqa: E402

from saplex.model import ear, thinker  # noqa: E402

pytestmark = pytest.mark.torch


def layers(count=2, outer=24):
    """Layers whose last projection is not zero, as after training."""
    torch.manual_seed(0)
    made = ear.Layers(count, outer)
    torch.nn.init.normal_(made.leave.weight, std=0.1)
    return made.eval()


def test_an_ear_with_new_layers_hears_what_the_ear_without_them_does_and_a_file_gives_a_model_its_layers(tmp_path):
    torch.manual_seed(0)
    model = thinker.Thinker(test_thinker.LM(), test_thinker.CONTROL)
    codes = torch.randint(thinker.CARD, (2, 40, 8))
    heard = torch.arange(40) > 4
    before = model.hear(codes)
    thinker.save_trainable(model, tmp_path / "thin.pt")
    model.thicken(4)
    assert torch.equal(model.hear(codes), before) and torch.equal(model.hear(codes, heard.expand(2, -1)), before)
    assert model.added(codes, heard.expand(2, -1)) == 0
    zero = {name for name, value in model.user_layers.named_parameters() if not value.any()}
    assert zero == {"leave.weight", "leave.bias"} | {  # the last projection alone, and the biases as torch starts them
        name
        for name, _ in model.user_layers.named_parameters()
        if name.endswith(("before.bias", "after.bias", "norm.bias"))
    }
    assert sum(p.numel() for p in model.user_layers.parameters()) == 58_780_672
    torch.nn.init.normal_(model.user_layers.leave.weight, std=0.1)  # trained: the ear hears something else
    after = model.hear(codes)
    assert not torch.equal(after, before) and model.added(codes, heard.expand(2, -1)) > 0
    thinker.save_trainable(model, tmp_path / "thick.pt")
    thinker.load_trainable(model, tmp_path / "thin.pt")  # a model saved without the layers loads unchanged
    assert model.user_layers is None and torch.equal(model.hear(codes), before)
    assert not any(key.startswith(thinker.LAYERS) for key in thinker.trainable_state(model))
    thinker.load_trainable(model, tmp_path / "thick.pt")
    assert len(model.user_layers.blocks) == 4 and torch.equal(model.hear(codes), after)


def test_the_layers_fed_frame_by_frame_with_a_cache_give_the_whole_sequence():
    made, summed = layers(), torch.randn(2, 300, 24)
    with torch.no_grad():
        whole = made(summed)
        cache, steps = [], []
        for at in range(300):  # as the engine will: one frame a step, the frames before it in the cache
            steps.append(made(summed[:, at : at + 1], cache=cache))
        assert torch.allclose(torch.cat(steps, dim=1), whole, atol=1e-5)
        assert all(keys.shape[2] == ear.SPAN - 1 for keys, _ in cache)  # the cache does not grow
        cache = []
        parts = [made(summed[:, at : at + 7], cache=cache) for at in range(0, 300, 7)]
        assert torch.allclose(torch.cat(parts, dim=1), whole, atol=1e-5)


def test_a_frame_attends_to_the_last_ten_seconds_before_it_and_to_no_place_that_is_no_frame():
    made, summed = layers(count=1), torch.randn(1, 200, 24)
    with torch.no_grad():
        whole = made(summed)
        other = summed.clone()
        other[:, 150:] = torch.randn(1, 50, 24)
        assert torch.equal(made(other)[:, :150], whole[:, :150])  # nothing that follows a frame
        other = summed.clone()
        other[:, 0] = torch.randn(24)
        moved = (made(other) - whole).abs().amax(dim=(0, 2)) > 0
        assert moved[: ear.SPAN].all() and not moved[ear.SPAN :].any()  # one layer: SPAN frames, itself among them
        # Tokens before the audio, as in a training example: the frames give what they give without them.
        junk, heard = torch.randn(1, 6, 24), torch.arange(206) >= 6
        mixed = made(torch.cat([junk, summed], dim=1), heard[None])
        assert torch.allclose(mixed[:, 6:], whole, atol=1e-5) and mixed.isfinite().all()


def test_the_new_layers_train_with_the_adapter_at_their_own_rate_and_a_run_that_stopped_keeps_them(tmp_path):
    from saplex.train import thinker_train

    torch.manual_seed(0)
    model = thinker.Thinker(test_thinker.LM(), test_thinker.CONTROL)
    thinker.save_trainable(model, tmp_path / "start.pt")
    model.thicken(1)
    assert thinker.groups(model, "1a") == ("adapter", "lora", "layers")
    assert thinker.groups(model, "2") == ("lora", "rows")  # only where the adapter trains
    named, adam = thinker_train.optimizer(model, "1a", {"adapter": 1e-4, "lora": 2e-4, "layers": 3e-4})
    held = [(group["lr"], len(group["params"])) for group in adam.param_groups]
    assert held == [(1e-4, 3), (2e-4, 16), (3e-4, len(list(model.user_layers.parameters())))]
    with pytest.raises(ValueError, match="the rates are for"):
        thinker_train.optimizer(model, "1a", {"adapter": 1e-4, "lora": 1e-4})
    assert not any(name.startswith(thinker.LAYERS) for name in thinker.set_stage(model, "2"))
    assert not any(parameter.requires_grad for parameter in model.user_layers.parameters())
    # A run that added the layers and was left at its checkpoint: the model it started from has none.
    start = torch.load(tmp_path / "start.pt", weights_only=True)
    trained = {name: torch.full_like(parameter, 0.5) for name, parameter in named.items()}
    after = thinker.kept(start, trained)
    assert torch.equal(after["user_layers.leave.bias"], trained["user_layers.leave.bias"])
    torch.save(after, tmp_path / "kept.pt")
    model.thicken(0)
    thinker.load_trainable(model, tmp_path / "kept.pt")
    assert len(model.user_layers.blocks) == 1 and model.user_layers.enter.weight.eq(0.5).all()
