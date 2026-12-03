"""Tests of the talker model (docs/spec/05-talker.md, "Text input", "Model" and "Training phases").

The rule of what each training phase changes is plain Python and runs on the key names of the real checkpoint. The
tests marked `moshi` build tiny random models with torch and moshi (`pip install -e ".[moshi]"`, then
`pytest -m moshi`); they are seeded and use the CPU only.
"""

import pytest
import test_talker_keys
from test_talker_keys import CONTROL, LORA, TEXT, TINY, USER, real

from saplex.model.talker_keys import LAYERS, PHASES, trained

tiny = test_talker_keys.tiny  # the fixture: random weights in the layout of the checkpoint, and the `cfg` for them
FROZEN = USER | {"text_linear.weight", "text_emb.table", "depformer_text_emb.table"}  # in a candidate without LoRA
PAIRS = [(token, token * 7 % 20) for token in range(64)]  # (Qwen id, LLM-jp-Moshi id): too few for least squares


def names(candidate):
    """Every key of a candidate for the real checkpoint, in the order of its state dict."""
    return [key.name for key in real(candidate) if key.name]


@pytest.mark.parametrize("candidate", "ABCD")
def test_the_warm_up_changes_the_control_rows_and_the_projections_only(candidate):
    assert PHASES == ("warmup", "main")
    found = trained(names(candidate), "warmup", candidate == "D")
    assert len(found) == 4 and set(found) == TEXT


def test_the_main_phase_of_candidate_d_changes_the_lora_matrices_as_well():
    found = trained(names("D"), "main", True)
    assert len(found) == 4 + 128 and set(found) == TEXT | LORA


@pytest.mark.parametrize("candidate", "ABC")
def test_the_main_phase_of_a_candidate_with_fewer_layers_changes_all_but_the_frozen_keys(candidate):
    every = names(candidate)
    assert FROZEN < set(every)
    assert trained(every, "main", False) == [name for name in every if name not in FROZEN]  # in the order given


def test_a_phase_that_does_not_exist_raises():
    with pytest.raises(ValueError, match=r"^full: no phase of the talker's training, which are \('warmup', 'main'\)$"):
        trained(names("D"), "full", True)


# The tests below need torch and moshi.


def built(tiny, candidate, pairs=PAIRS):
    """A tiny talker candidate, the same one at every call."""
    import torch

    from saplex.model.talker import talker

    torch.manual_seed(0)
    return talker(candidate, tiny["cfg"], pairs)


def batch():
    """A fed stream [2, 6] that has two control tokens, and the agent's codes [2, 8, 6]."""
    import torch

    generator = torch.Generator().manual_seed(1)
    fed = torch.randint(CONTROL.start, (2, 6), generator=generator)  # no control token among these
    fed[0, 1], fed[1, 3] = CONTROL.start, CONTROL.start + 5
    return fed, torch.randint(TINY["card"], (2, 8, 6), generator=generator)


def step(lm, phase):
    """One optimizer step of training phase `phase`. Returns the optimizer and every parameter as it was before."""
    import torch

    from saplex.model.talker import forward, trainable_parameters

    parameters = dict(lm.named_parameters())
    optimizer = torch.optim.SGD([parameters[name] for name in trainable_parameters(lm, phase)], lr=0.1)
    before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    fed, codes = batch()
    logits, mask = forward(lm, fed, codes)
    torch.nn.functional.cross_entropy(logits[mask], codes[mask]).backward()
    optimizer.step()
    return optimizer, before


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
def test_forward_gives_logits_and_a_mask_for_the_eight_codebooks_of_the_agent(tiny, candidate):
    import torch

    from saplex.model.talker import forward

    lm = built(tiny, candidate)
    assert len(lm.transformer.layers) == len(LAYERS[candidate])
    fed, codes = batch()
    logits, mask = forward(lm, fed, codes)
    assert logits.shape == (2, 8, 6, TINY["card"]) and logits.dtype == torch.float32
    assert mask.shape == (2, 8, 6) and mask.dtype == torch.bool
    expected = torch.ones(2, 8, 6, dtype=torch.bool)
    expected[:, 1:, -1] = False  # moshi delays the codebooks 1 to 7 by one frame: their last frame is never predicted
    assert torch.equal(mask, expected) and torch.equal(logits.isfinite().all(-1), expected)
    codes[0, 2, 3] = -1  # moshi's "no code"
    assert torch.equal(forward(lm, fed, codes)[1], expected & (codes != -1))


@pytest.mark.moshi
def test_the_first_codebook_of_a_frame_reads_the_fed_stream_up_to_that_frame(tiny):
    import torch

    from saplex.model.talker import forward

    lm = built(tiny, "D")
    fed, codes = batch()
    logits, mask = forward(lm, fed, codes)
    other = fed.clone()
    other[:, 3] = (fed[:, 3] + 1) % CONTROL.start  # another token in frame 3
    same = (forward(lm, other, codes)[0] == logits).all(-1) | ~mask
    # `fed[t]` pairs with `codes[t]`. moshi predicts the codebooks 1 to 7 of a frame one step later, with `fed[t + 1]`.
    assert torch.equal(same[:, 0], torch.tensor([[True, True, True, False, False, False]] * 2))
    assert torch.equal(same[:, 1:], torch.tensor([[[True, True, False, False, False, True]] * 7] * 2))


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
@pytest.mark.parametrize("phase", PHASES)
def test_the_big_table_is_not_in_the_optimizer(tiny, candidate, phase):
    import torch

    from saplex.model.talker import trainable_parameters

    lm = built(tiny, candidate)
    table = lm.text_emb.table
    assert table.shape == (64, 6) and table is lm.depformer_text_emb.table
    assert not {name for name, _ in lm.named_parameters()} & {"text_emb.table", "depformer_text_emb.table"}
    optimizer, before = step(lm, phase)
    held = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert not any(parameter is table or parameter.shape == table.shape for parameter in held)
    assert torch.equal(table, tiny["qwen"]) and not table.requires_grad
    # The step changed nothing but what the phase trains.
    changed = {name for name, parameter in lm.named_parameters() if not torch.equal(parameter, before[name])}
    assert changed and changed <= set(trainable_parameters(lm, phase))
    assert (changed <= TEXT) == (phase == "warmup")


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
def test_the_embeddings_of_the_user_stream_add_nothing(tiny, candidate):
    import torch

    from saplex.model.talker import forward, trainable_parameters

    lm = built(tiny, candidate)
    fed, codes = batch()
    logits, mask = forward(lm, fed, codes)
    # Any code in the user's stream, moshi's start token (the last row of an embedding) included, gives the same.
    user = torch.randint(TINY["card"] + 1, (2, 8, 6), generator=torch.Generator().manual_seed(2))
    heard = lm(torch.cat([fed[:, None], codes, user], dim=1))
    assert torch.equal(heard.mask, mask) and torch.equal(heard.logits[mask], logits[mask])
    for phase in PHASES:
        assert not USER & set(trainable_parameters(lm, phase))
        step(lm, phase)
    assert all(not parameter.any() and not parameter.requires_grad for parameter in lm.emb[8:].parameters())
    assert all(parameter.any() for parameter in lm.emb[:8].parameters())  # the agent's stream is heard


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
@pytest.mark.parametrize("phase", PHASES)
def test_the_control_rows_are_trainable(tiny, candidate, phase):
    import torch

    from saplex.model.talker import trainable_parameters

    lm = built(tiny, candidate)
    rows = {"text_emb.control", "depformer_text_emb.control"}
    assert rows <= set(trainable_parameters(lm, phase))
    _, before = step(lm, phase)
    for name in rows:
        control = lm.get_parameter(name)
        assert control.shape == (17, 6) and control.requires_grad
        # The step moved the rows of the two control tokens that the fed stream has, and no other row.
        assert (control.grad != 0).any(1).nonzero().flatten().tolist() == [0, 5]
        assert (control != before[name]).any(1).nonzero().flatten().tolist() == [0, 5]
    assert torch.equal(lm.text_emb.table, tiny["qwen"])  # the rows of these tokens in the Qwen table stay


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "ABCD")
def test_trainable_parameters_names_what_each_phase_changes(tiny, candidate):
    from saplex.model.talker import trainable_parameters

    lm = built(tiny, candidate)
    parameters = dict(lm.named_parameters())
    assert set(trainable_parameters(lm, "warmup")) == TEXT
    main = trainable_parameters(lm, "main")
    assert main == [name for name, parameter in parameters.items() if parameter.requires_grad]  # as it is built
    if candidate == "D":
        assert set(main) == TEXT | {name for name in parameters if ".lora_" in name} and len(main) == 4 + 128
    else:
        assert set(main) == set(parameters) - USER - {"text_linear.weight"}
    with pytest.raises(ValueError, match="no phase"):
        trainable_parameters(lm, "full")


@pytest.mark.moshi
def test_the_canonicalizer_hook_replaces_tokens_of_the_fed_stream(tiny):
    import torch

    from saplex.model.talker import forward

    lm = built(tiny, "A")
    fed, codes = batch()
    canon = torch.arange(64)
    canon[fed[0, 2]], canon[fed[1, 0]] = 9, CONTROL.start  # a token to another token, and a token to a control token
    read = canon[fed]
    assert (read != fed).sum() >= 2
    plain, mask = forward(lm, fed, codes)
    found, _ = forward(lm, fed, codes, canon)
    assert torch.equal(found[mask], forward(lm, read, codes)[0][mask])
    assert not torch.equal(found[mask], plain[mask])
    assert torch.equal(forward(lm, fed, codes, torch.arange(64))[0][mask], plain[mask])


@pytest.mark.moshi
def test_ridge_init_reproduces_a_known_linear_map():
    import torch

    from saplex.model.text_emb import MIN_PAIRS, RIDGE, ridge_init

    generator = torch.Generator().manual_seed(0)
    known = torch.randn(16, 6, generator=generator)
    x = torch.randn(MIN_PAIRS, 6, generator=generator)
    found = ridge_init((x, x @ known.T))
    assert found.shape == (16, 6) and found.dtype == torch.float32
    torch.testing.assert_close(found, known, rtol=0, atol=1e-2)
    # With orthogonal columns the penalty shrinks each column of the weight by a known factor. The columns have
    # different lengths, so the factor shows that the penalty is RIDGE times the mean diagonal entry of x^T x.
    lengths = torch.arange(1, 7, dtype=torch.float64)
    x = torch.linalg.qr(x.double())[0] * lengths
    found = ridge_init((x, x @ known.double().T))
    shrink = 1 + RIDGE * lengths.square().mean() / lengths.square()
    torch.testing.assert_close(found * shrink, known.double(), rtol=0, atol=1e-9)
    # The tables of the checkpoints are bf16.
    found = ridge_init((x.bfloat16(), (x @ known.double().T).bfloat16()))
    assert found.dtype == torch.bfloat16


@pytest.mark.moshi
def test_ridge_init_with_too_few_pairs_is_random_with_the_rms_of_the_embedding_it_replaces():
    import torch

    from saplex.model.text_emb import MIN_PAIRS, ridge_init

    assert MIN_PAIRS == 1000
    generator = torch.Generator().manual_seed(0)
    known = torch.randn(16, 6, generator=generator)
    x = torch.randn(MIN_PAIRS - 1, 6, generator=generator)
    y = 5 * x @ known.T

    def drawn(seed, rows=MIN_PAIRS - 1):
        torch.manual_seed(seed)
        return ridge_init((x[:rows], y[:rows]))

    found = drawn(0)
    assert found.shape == (16, 6) and found.dtype == torch.float32
    assert (found - 5 * known).abs().max() > 1  # no fit
    torch.testing.assert_close((x @ found.T).square().mean().sqrt(), y.square().mean().sqrt(), rtol=1e-5, atol=0)
    assert torch.equal(found, drawn(0)) and not torch.equal(found, drawn(1))
    one = drawn(0, 1)
    torch.testing.assert_close((x[:1] @ one.T).square().mean().sqrt(), y[:1].square().mean().sqrt(), rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match="no pair of matched tokens"):
        drawn(0, 0)


@pytest.mark.moshi
def test_talker_initialises_both_projections_from_the_rows_of_the_matched_tokens(tiny):
    import torch

    from saplex.model.text_emb import MIN_PAIRS, ridge_init

    def rows(name, pairs):
        qwen, moshi = torch.tensor(pairs).T
        return tiny["qwen"][qwen], tiny["state"][f"{name}.weight"][moshi]

    def rms(tensor):
        return tensor.square().mean().sqrt()

    many = [(token % 64, token * 7 % 20) for token in range(MIN_PAIRS)]
    fitted, drawn = built(tiny, "D", many), built(tiny, "D")
    for name, dim in (("text_emb", TINY["dim"]), ("depformer_text_emb", TINY["depformer_dim"])):
        weight = fitted.get_submodule(name).proj.weight
        assert weight.shape == (dim, 6) and weight.requires_grad
        assert torch.equal(weight, ridge_init(rows(name, many)))
        x, y = rows(name, PAIRS)
        torch.testing.assert_close(rms(drawn.get_submodule(name).proj(x)), rms(y), rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match="no pair of matched tokens"):
        built(tiny, "D", [])
