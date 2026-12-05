"""The trainer of the thinker on a tiny model (docs/spec/04-thinker-training.md, "Trainer"): stage 2 overfits,
the checks hold and catch what they are for, a run that resumes is the run that never stopped."""

import itertools
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ("model", "cloud")]
import test_thinker  # noqa: E402

from saplex.model import thinker  # noqa: E402
from saplex.stream import IGNORE, Spec  # noqa: E402
from saplex.train import loop, thinker_data, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).parents[2]
SPEC = Spec.from_first_id(40)
HEAD, TAIL, END, PAD = [1, 2, 3], [4, 5], 9, 0
SETTINGS = {"steps": 400, "batch": 8, "accumulate": 1, "rates": {"lora": 1e-2, "rows": 3e-2}}


def turn(index):
    """A record with one turn: after a word piece comes the pause that the piece decides, then its forced frames."""
    rng = np.random.default_rng(index)
    quiet = int(rng.integers(2, 5))
    fed, label = [SPEC.pad] * quiet + [SPEC.se, SPEC.epad], [SPEC.pad] * quiet + [SPEC.se, SPEC.epad]
    for piece in rng.integers(10, 16, size=rng.integers(3, 6)).tolist():
        forced = piece % 3
        fed += [piece, SPEC.pad] + [SPEC.pad] * forced
        label += [piece, SPEC.pause[forced]] + [IGNORE] * forced
    fed, label = fed + [SPEC.ss, SPEC.pad], label + [SPEC.ss, SPEC.pad]
    codes = rng.integers(thinker.CARD, size=(len(fed), 8))
    return {"meta": SimpleNamespace(id=f"t{index}", frames=len(fed)), "fed": fed, "label": label, "user_codes": codes}


def example(index):
    return thinker_data.single_turn(turn(index), HEAD, TAIL, SPEC, END)


def model(seed=0):
    torch.manual_seed(seed)
    return thinker.Thinker(test_thinker.LM(), test_thinker.CONTROL)


def run(folder, tiny, settings=SETTINGS, count=32, deadline=None, **more):
    deadline = deadline or time.time() + 600
    return thinker_train.run(folder, tiny, "2", settings, count, example, PAD, 0, "m", deadline, **more)


def test_stage_2_overfits_32_examples_to_their_pauses_and_leaves_the_frozen_rows(tmp_path):
    tiny = model()
    start = {name: parameter.detach().clone() for name, parameter in tiny.named_parameters()}
    whole = [thinker_data.batch([example(i) for i in range(k, k + 8)], PAD) for k in range(0, 32, 8)]
    before = thinker_train.pause_accuracy(tiny, whole, SPEC)
    assert run(tmp_path, tiny) == 400
    assert before < 0.2 and thinker_train.pause_accuracy(tiny, whole, SPEC) > 0.95
    names = set(thinker.trainable_parameters(tiny, "2"))
    for name, parameter in tiny.named_parameters():
        assert torch.equal(parameter, start[name]) != (name in names), name
    for rows in ("pin", "pout"):  # SS and SE
        assert torch.equal(dict(tiny.named_parameters())[rows][15:], start[rows][15:])
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert saved["step"] == 400 and set(saved["named"]) == names


def test_the_optimizer_has_a_group_for_each_group_of_the_stage_and_the_check_finds_what_is_not_frozen():
    tiny = model()
    named, adam = thinker_train.optimizer(tiny, "2", {"lora": 1e-4, "rows": 1e-3})
    assert list(named) == thinker.trainable_parameters(tiny, "2")
    assert [(group["lr"], len(group["params"])) for group in adam.param_groups] == [(1e-4, 16), (1e-3, 2)]
    assert adam.defaults["betas"] == (0.9, 0.95) and adam.defaults["weight_decay"] == 0
    with pytest.raises(ValueError, match="the rates are for"):
        thinker_train.optimizer(tiny, "2", {"lora": 1e-4, "rows": 1e-3, "proj": 1e-4})
    batch = thinker_data.batch([example(0), example(1)], PAD)
    thinker_train.nll(tiny, batch).backward()
    thinker_train.check_frozen(tiny, adam, "2")
    tiny.trained_rows.fill_(1)  # the rows of SS and SE are no longer held
    batch["ids"][0, 0] = SPEC.ss
    thinker_train.nll(tiny, batch).backward()
    with pytest.raises(RuntimeError, match="frozen row"):
        thinker_train.check_frozen(tiny, adam, "2")
    tiny.zero_grad()
    tiny.trained_rows[15:] = 0
    tiny.user_in_proj.weight.requires_grad_(True)
    thinker_train.nll(tiny, batch).backward()
    with pytest.raises(RuntimeError, match="user_in_proj.weight"):
        thinker_train.check_frozen(tiny, adam, "2")
    tiny.user_in_proj.weight.requires_grad_(False).grad = None
    thinker_train.check_frozen(tiny, adam, "2")
    adam.add_param_group({"params": [tiny.user_in_proj.bias]})
    with pytest.raises(RuntimeError, match="user_in_proj.bias"):
        thinker_train.check_frozen(tiny, adam, "2")


def test_the_causality_check_passes_for_the_thinker_and_finds_attention_that_looks_ahead(tmp_path, monkeypatch):
    tiny = model()
    batch = thinker_data.batch([example(i) for i in range(4)], PAD)
    for seed in range(5):
        thinker_train.check_causal(tiny, batch, seed)
    assert tiny.training  # the check leaves the mode as it was
    both = torch.nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", lambda q, k, v, is_causal: both(q, k, v))
    with pytest.raises(RuntimeError, match="not causal"):
        thinker_train.check_causal(tiny, batch, 0)
    with pytest.raises(RuntimeError, match="not causal"):  # the run checks before its first step
        run(tmp_path, tiny)
    assert not (tmp_path / "checkpoint.pt").exists()


def test_a_run_that_resumes_is_the_run_that_never_stopped(tmp_path, monkeypatch):
    settings = SETTINGS | {"steps": 30, "accumulate": 2, "batch": 4}

    def trained(folder, clock):
        monkeypatch.setattr(loop, "time", SimpleNamespace(time=lambda: float(next(clock))))
        tiny = model()
        reached = run(folder, tiny, settings, deadline=100.0)
        return reached, thinker.trainable_state(tiny)

    whole = trained(tmp_path / "a", itertools.repeat(0))
    first = trained(tmp_path / "b", itertools.count(86))  # the deadline passes before step 15
    second = trained(tmp_path / "b", itertools.repeat(0))  # a new model: all it has comes from the checkpoint
    assert (whole[0], first[0], second[0]) == (30, 15, 30)
    changed = [key for key in whole[1] if not torch.equal(whole[1][key], first[1][key])]
    assert len(changed) == 18  # dropout is on, and the run that stopped is not yet the whole one
    assert all(torch.equal(whole[1][key], second[1][key]) for key in whole[1])


def test_the_picks_of_a_step_go_through_all_examples_once_in_a_pass():
    steps = [thinker_train.picks(10, 4, 0, step) for step in range(5)]
    flat = [index for step in steps for index in step]
    assert sorted(flat[:10]) == sorted(flat[10:]) == list(range(10)) and flat[:10] != flat[10:]
    assert steps[3] == thinker_train.picks(10, 4, 0, 3) != thinker_train.picks(10, 4, 1, 3)


def test_the_loop_makes_no_update_without_a_loss_cuts_the_gradient_and_keeps_a_constant_rate(tmp_path):
    weight = torch.nn.Parameter(torch.zeros(2))
    sgd, rates = torch.optim.SGD([weight], lr=0.5), []

    def learn(step):
        rates.append(sgd.param_groups[0]["lr"])
        if step == 1:
            return None
        weight.grad = torch.tensor([30.0, 40.0])  # of norm 50
        return 1.0

    reached = loop.train(
        tmp_path, {"w": weight}, sgd, 3, lambda s: s, learn, 0, "m", time.time() + 60, warm=None, clip=1.0
    )
    assert reached == 3 and rates == [0.5, 0.5, 0.5]
    assert torch.allclose(weight, -2 * 0.5 * torch.tensor([0.6, 0.8]))  # two updates of norm 1 times the rate
    assert loop.factor(0, 100, None) == loop.factor(99, 100, None) == 1.0 and loop.factor(0, 100, 0.03) == 1 / 3


def test_the_settings_of_the_stages_are_those_of_the_spec():
    read = {
        path.stem: tomllib.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "configs/stages").glob("*.toml")
    }
    assert {stage: (s["steps"], s["batch"], s["accumulate"], s["rates"]) for stage, s in read.items()} == {
        "1a": (2000, 16, 1, {"adapter": 1e-4}),
        "1b": (733, 8, 2, {"adapter": 1e-4}),
        "2": (1125, 8, 1, {"lora": 1e-4, "rows": 1e-3}),
    }
    for stage, settings in read.items():
        assert set(settings["rates"]) == set(thinker.STAGES[stage]) and "warm" not in settings


def test_the_script_trains_stage_2_on_the_single_turns_and_reports_the_pauses_of_an_overfit(tmp_path, monkeypatch):
    script = pytest.importorskip("train_thinker")
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(script.japanese, "END", END)
    monkeypatch.setattr(script.japanese, "PAD", PAD)
    two = turn(99) | {"fed": turn(98)["fed"] + turn(99)["fed"]}  # two turns: not an example of stage 2
    records, commits = [two] + [turn(index) for index in range(40)], []
    settings = SETTINGS | {"steps": 5}
    result = script.run(
        tmp_path / "a", model(), records, HEAD, TAIL, settings, 32, 0, time.time() + 600, lambda: commits.append(1)
    )
    assert result["reached"] == 5 and result["examples"] == 32 and 0 <= result["pause_accuracy"] <= 1 and commits == [1]
    result = script.run(tmp_path / "b", model(), records, HEAD, TAIL, settings, 0, 0, time.time() + 600, lambda: None)
    assert result == {"reached": 5, "examples": 40}
    with pytest.raises(ValueError, match="is of the run"):  # other examples: another manifest
        script.run(tmp_path / "b", model(), records, HEAD, TAIL, settings, 32, 0, time.time() + 600, lambda: None)

    class Tok:
        def __call__(self, text):
            return SimpleNamespace(input_ids=text.split("\n"))

    head, tail = script.turn_parts(Tok(), "persona")
    assert head == ["<|im_start|>system", "persona<|im_end|>", "<|im_start|>user", "<|audio_start|>"]
    assert tail == ["<|audio_end|><|im_end|>", "<|im_start|>assistant", ""]


def test_train_asks_for_one_job_with_the_settings_of_its_stage(monkeypatch, capsys):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    job = Job({"reached": 300, "examples": 32, "pause_accuracy": 0.987, "seconds": {"load": 200.0, "train": 400.0}})
    monkeypatch.setattr(script, "train_job", job)
    script.train.info.raw_f(stage="2", data="M1-14/run/train", start="M2-05/run", overfit=32, steps=300, minutes=30)
    options, (run_id, deadline, stage, settings, data, start, persona, overfit, seed) = job.asked
    assert options == {"gpu": "H200", "timeout": 2100} and time.time() + 1790 < deadline < time.time() + 1801
    assert (stage, data, start, overfit, seed) == ("2", "M1-14/run/train", "M2-05/run", 32, 0)
    assert settings == {"steps": 300, "batch": 8, "accumulate": 1, "rates": {"lora": 1e-4, "rows": 1e-3}}
    assert persona.startswith("あなたは") and not persona.endswith("\n")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"run {run_id} on H200: at most $") and out[1].startswith("300 of 300 steps in 600 s, $")
    assert out[2] == "pause accuracy on the 32 examples: 0.987"
