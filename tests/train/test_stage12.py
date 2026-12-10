"""The examples and the losses of the stages with one stream (docs/spec/04-thinker-training.md): layouts token by
token on the CPU, and the losses on a tiny thinker (`pytest -m torch`)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.stream import IGNORE, Spec
from saplex.train import thinker_data

SPEC = Spec.from_first_id(40)  # the control tokens of the tiny thinker: PAD 40, EPAD 41, pauses 42.., SS 55, SE 56
PAD, EPAD, SS, SE, END = SPEC.pad, SPEC.epad, SPEC.ss, SPEC.se, 9
HEAD, TAIL = [1, 2, 3], [4, 5]


def codes(frames, first=0):
    return np.arange(first, first + 8 * frames).reshape(frames, 8) % 2049


def test_a_spoken_example_is_head_audio_tail_and_what_is_written_shifted_by_one():
    one = thinker_data.spoken(HEAD, codes(2), TAIL, [6, 7, END])
    assert one["ids"].tolist() == [1, 2, 3, 0, 0, 4, 5, 6, 7]
    assert one["audio"].tolist() == [False] * 3 + [True] * 2 + [False] * 4
    assert one["targets"].tolist() == [IGNORE] * 6 + [6, 7, END]  # the last token of the tail predicts the first
    assert np.array_equal(one["codes"][3:5], codes(2)) and not one["codes"][:3].any() and not one["codes"][5:].any()
    teacher = thinker_data.spoken([*HEAD, 8, 8, 8], codes(0), TAIL, [6, 7, END])  # three placeholders, no frame
    assert teacher["ids"].tolist() == [1, 2, 3, 8, 8, 8, 4, 5, 6, 7] and not teacher["audio"].any()
    assert teacher["targets"][teacher["targets"] != IGNORE].tolist() == [6, 7, END]
    for tail, written in (([], [6]), (TAIL, [])):
        with pytest.raises(ValueError, match="needs a token"):
            thinker_data.spoken(HEAD, codes(1), tail, written)


def record(fed, label):
    meta = SimpleNamespace(id="d1b-000001")
    return {"meta": meta, "fed": np.array(fed), "label": np.array(label), "user_codes": codes(len(fed), 100)}


def test_a_single_turn_reads_the_fed_stream_and_predicts_the_label_stream_between_se_and_ss():
    #        frame  0    1    2    3     4   5       6                 7       8    9   10
    fed = [PAD, PAD, SE, EPAD, 11, PAD, EPAD, 12, PAD, SS, PAD]
    label = [PAD, PAD, SE, EPAD, 11, SPEC.pause[1], IGNORE, 12, PAD, SS, PAD]
    one = thinker_data.single_turn(record(fed, label), HEAD, TAIL, SPEC, END)
    assert one["ids"].tolist() == [*HEAD, 0, 0, *TAIL, EPAD, 11, PAD, EPAD, 12, PAD]
    assert one["targets"].tolist() == [IGNORE] * 6 + [EPAD, 11, SPEC.pause[1], IGNORE, 12, PAD, END]
    assert one["audio"].tolist() == [False] * 3 + [True] * 2 + [False] * 8  # the frames before the SE
    assert np.array_equal(one["codes"][3:5], codes(2, 100))
    for wrong in (fed[:2] + [PAD] + fed[3:], fed + [SE, EPAD, 13, SS]):  # no turn, two turns
        with pytest.raises(ValueError, match="one turn of the agent"):
            thinker_data.single_turn(record(wrong, label + [PAD] * (len(wrong) - len(label))), HEAD, TAIL, SPEC, END)


def test_a_batch_fills_the_shorter_examples_up_at_the_end():
    short, long = (
        thinker_data.spoken(HEAD, codes(1), TAIL, [6, END]),
        thinker_data.spoken(HEAD, codes(3), TAIL, [6, 7, END]),
    )
    both = thinker_data.batch([short, long], pad=END)
    assert {name: array.shape for name, array in both.items()} == {
        "ids": (2, 10),
        "codes": (2, 10, 8),
        "audio": (2, 10),
        "targets": (2, 10),
    }
    assert both["ids"][0].tolist() == [1, 2, 3, 0, 4, 5, 6, END, END, END]
    assert both["targets"][0].tolist() == [IGNORE] * 5 + [6, END] + [IGNORE] * 3 and not both["audio"][0, 7:].any()
    assert np.array_equal(both["ids"][1], long["ids"]) and np.array_equal(both["codes"][1], long["codes"])
    kept = thinker_data.batch([short | {"wave": "a"}, long | {"wave": "b"}], pad=END)
    assert kept["wave"] == ["a", "b"] and set(kept) == {*both, "wave"}  # what else an example has comes as a list


@pytest.fixture
def tiny():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).parents[1] / "model"))
    import test_thinker

    from saplex.model.thinker import Thinker

    torch.manual_seed(0)
    model = Thinker(test_thinker.LM(), test_thinker.CONTROL)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.1)  # with B at zero no gradient reaches A
    return model


def examples():
    return [
        thinker_data.spoken(HEAD, codes(2), TAIL, [6, 7, END]),
        thinker_data.spoken(HEAD, codes(4, 50), TAIL, [PAD, 10, EPAD, END]),
        thinker_data.spoken(HEAD, codes(1, 9), TAIL, [12, END]),
    ]


@pytest.mark.torch
def test_the_nll_is_summed_over_the_targets_alone_and_a_position_sees_nothing_after_it(tiny):
    import torch

    from saplex.train import thinker_loss

    tiny.eval()  # no dropout in LoRA
    whole = thinker_data.batch(examples(), pad=END)
    logits, targets = thinker_loss.target_logits(tiny, whole)
    assert logits.shape == (9, 64) and targets.tolist() == [6, 7, END, PAD, 10, EPAD, END, 12, END]
    alone = thinker_loss.target_logits(tiny, thinker_data.batch(examples()[:1], pad=END))[0]
    assert torch.allclose(logits[:3], alone, atol=1e-5)  # what is filled in behind an example changes nothing
    value = thinker_loss.nll(logits, targets)
    assert torch.isclose(value, 9 * torch.nn.functional.cross_entropy(logits, targets))
    heard = thinker_loss.inputs(tiny, whole)
    assert torch.allclose(heard[0, 3], tiny.hear(torch.as_tensor(codes(2)[0])), atol=1e-6)
    assert torch.equal(heard[1, 9], tiny.pin[0]) and torch.equal(heard[0, 0], tiny.lm.model.embed_tokens.weight[1])


@pytest.mark.torch
def test_the_distillation_is_zero_for_the_teachers_own_logits_and_gives_the_teacher_no_gradient(tiny):
    import torch

    from saplex.train import thinker_loss

    student = torch.randn(5, 64, requires_grad=True)
    teacher = torch.randn(5, 64, requires_grad=True)
    assert thinker_loss.distill(student, student).item() == pytest.approx(0, abs=1e-6)
    value = thinker_loss.distill(student, teacher)
    wanted, given = (torch.log_softmax(logits / 1.5, -1) for logits in (teacher, student))
    assert torch.isclose(value, 1.5**2 * torch.nn.functional.kl_div(given, wanted, reduction="sum", log_target=True))
    value.backward()
    assert student.grad.abs().sum() > 0 and teacher.grad is None
    assert thinker_loss.distill(student[:0], teacher[:0]).item() == 0  # no answer position: zero, not NaN
    # With weights a position counts so many times: the ids that copy a detail of the question (stage 1b).
    apart = [thinker_loss.distill(student[at : at + 1], teacher[at : at + 1]).item() for at in range(5)]
    weights = torch.tensor([1.0, 2.5, 2.5, 1.0, 0.0])
    heavy = thinker_loss.distill(student, teacher, weights=weights).item()
    assert heavy == pytest.approx(apart[0] + 2.5 * apart[1] + 2.5 * apart[2] + apart[3], rel=1e-5)
    assert thinker_loss.distill(student, teacher, weights=torch.ones(5)).item() == pytest.approx(value.item(), rel=1e-6)


@pytest.mark.torch
def test_a_window_divides_by_its_whole_count_and_makes_no_update_without_a_target(tiny):
    import torch

    from saplex.model import thinker
    from saplex.train import thinker_loss

    named = thinker.set_stage(tiny, "2")

    def numerator(batch):
        return thinker_loss.nll(*thinker_loss.target_logits(tiny, batch))

    def gradients(batches):
        tiny.zero_grad()
        value = thinker_loss.window(batches, numerator)
        return value, {name: parameter.grad.clone() for name, parameter in named.items()}

    tiny.eval()  # no dropout: the two ways see the same model
    one, two, three = examples()
    whole, wanted = gradients([thinker_data.batch([one, two, three], pad=END)])
    split, found = gradients([thinker_data.batch([one, two], pad=END), thinker_data.batch([three], pad=END)])
    assert whole == pytest.approx(split, rel=1e-5) and whole == pytest.approx(
        float(numerator(thinker_data.batch([one, two, three], pad=END))) / 9, rel=1e-5
    )
    assert all(torch.allclose(wanted[name], found[name], atol=1e-5) for name in named)
    silent = thinker_data.batch([one], pad=END) | {"targets": np.full((1, 9), IGNORE)}
    tiny.zero_grad()
    assert thinker_loss.window([silent, silent], numerator) is None
    assert all(parameter.grad is None for parameter in tiny.parameters())
    mixed, _ = gradients([silent, thinker_data.batch([three], pad=END)])  # one micro-batch without a target
    assert mixed == pytest.approx(float(numerator(thinker_data.batch([three], pad=END))) / 2, rel=1e-5)
    assert all(torch.isfinite(parameter.grad).all() for parameter in named.values())
    # A numerator in parts: each is back-propagated before the next is made, and the sum is the same update.
    alive = []

    def parts(batch):
        for share in (0.25, 0.75):
            alive.append(all(parameter.grad is None for parameter in named.values()))
            yield share * numerator(batch)

    tiny.zero_grad(set_to_none=True)
    value = thinker_loss.window([thinker_data.batch([one, two, three], pad=END)], parts)
    assert value == pytest.approx(whole, rel=1e-5) and alive == [True, False]
    assert all(torch.allclose(wanted[name], named[name].grad, atol=1e-5) for name in named)
