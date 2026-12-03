"""Tests of the talker model (docs/spec/05-talker.md, "Text input" and "Training phases").

The rule of what each training phase changes is plain Python and runs on the key names of the real checkpoint. The
tests marked `moshi` need torch (`pip install -e ".[moshi]"`, then `pytest -m moshi`); they are seeded and use the
CPU only.
"""

import pytest
from test_talker_keys import LORA, TEXT, USER, real

from saplex.model.talker_keys import PHASES, trained

FROZEN = USER | {"text_linear.weight", "text_emb.table", "depformer_text_emb.table"}  # in a candidate without LoRA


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


# The tests below need torch.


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
    # With orthogonal columns of the same length the penalty shrinks every weight by the same known factor.
    x = torch.linalg.qr(x.double())[0]
    found = ridge_init((x, x @ known.double().T))
    torch.testing.assert_close(found * (1 + RIDGE), known.double(), rtol=0, atol=1e-9)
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
