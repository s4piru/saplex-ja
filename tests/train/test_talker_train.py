"""Training of the talker (docs/spec/05-talker.md, "Training data" and "Training loop"): the examples, the loss,
the loop and the free run, on tiny random models with torch and moshi (`pytest -m moshi`), seeded, on the CPU.
"""

import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ("model", "datagen")]  # their fixtures
import test_talker_keys  # noqa: E402
from test_schema import META  # noqa: E402

from saplex.stream import Spec  # noqa: E402
from saplex.train import talker_data  # noqa: E402
from saplex.train.talker_data import CROP, PROMPT, SPACER  # noqa: E402

tiny = test_talker_keys.tiny  # the fixture: random weights in the layout of the checkpoint, and the `cfg` for them
SPEC = Spec.from_first_id(30)  # the 17 control tokens of the tiny Qwen table: PAD 30, EPAD 31, SS 45, SE 46
WORD, SILENT = 5, 0  # a word piece of the tiny table; the code of a silent frame
PREFIX = {"fed": [SPEC.pad] * (PROMPT + SPACER), "codes": np.full((PROMPT + SPACER, 8), 7)}


def record(fed, voice="a000"):
    """A record with the fed stream `fed`: the agent's codes of a frame are its number, modulo 8."""
    codes = np.repeat(np.arange(len(fed))[:, None] % 8, 8, axis=1).astype("int16")
    meta = dataclasses.replace(META, frames=len(fed), agent_voice=voice)
    return {"meta": meta, "fed": np.array(fed, "int32"), "agent_codes": codes}


TURN = [SPEC.se, SPEC.epad, WORD, WORD, SPEC.pad, SPEC.ss]
DIALOGUE = record([SPEC.ss, SPEC.pad, *TURN, SPEC.pad, SPEC.pad, *TURN, SPEC.pad])


def test_an_example_pairs_fed_and_codes_frame_by_frame_behind_the_prefix():
    assert talker_data.starts(DIALOGUE["fed"], SPEC) == [0, 2, 10]
    one = talker_data.example(DIALOGUE, PREFIX, 2, SPEC)
    assert one["fed"].shape == (72 + 15,) and one["codes"].shape == (8, 72 + 15) and one["keep"].shape == (87,)
    assert one["fed"][:72].tolist() == PREFIX["fed"] and (one["codes"][:, :72] == 7).all()
    assert one["fed"][72:78].tolist() == TURN and one["codes"][:, 72:78].tolist() == [[2, 3, 4, 5, 6, 7]] * 8
    # No loss in the prefix and before the first word piece, which is fed two frames after the SE.
    assert not one["keep"][:74].any() and one["keep"][74:].all()
    assert not talker_data.example(record([SPEC.pad] * 9), PREFIX, 0, SPEC)["keep"].any()  # no word at all
    long = talker_data.example(record([SPEC.ss, WORD] + [SPEC.pad] * 1500), PREFIX, 0, SPEC)
    assert len(long["fed"]) == 72 + CROP == 1272 and long["keep"].sum() == CROP - 1
    with pytest.raises(ValueError, match="a prefix has 72 frames"):
        talker_data.example(DIALOGUE, {"fed": [SPEC.pad] * 60, "codes": np.zeros((60, 8))}, 0, SPEC)


def test_jitter_moves_a_group_with_its_epad_by_one_or_two_frames_where_pad_gives_the_room():
    pad, epad, groups = SPEC.pad, SPEC.epad, [[5, 6], [7], [8, 9, 10]]
    fed = [SPEC.ss, pad, SPEC.se, epad, 5, 6, pad, pad, pad, epad, 7, pad, pad, pad, epad, 8, 9, 10, epad, 11, SPEC.ss]
    control, moved = {pad, epad, SPEC.ss, SPEC.se}, set()
    for seed in range(40):
        new = talker_data.jitter(fed, np.random.default_rng(seed), SPEC)
        assert len(new) == len(fed) and [t for t in new if t != pad] == [t for t in fed if t != pad]
        assert new[:6] == fed[:6] and new[-1] == SPEC.ss  # the first group stays behind its SE
        for group in groups[1:]:
            old, at = fed.index(group[0]), new.index(group[0])
            assert abs(at - old) <= 2 and new[at - 1] == epad and new[at : at + len(group)] == group
            moved.add((group[0], at - old))
        words = [frame for frame, token in enumerate(new) if token not in control]
        assert all(new[a + 1] in control for a, b in zip(words, words[1:], strict=False) if b - a > 1)
    assert {move for _, move in moved} == {-2, -1, 0, 1, 2}  # 0: the group before took the room
    assert talker_data.jitter([SPEC.se, epad, 5, epad, 6, SPEC.ss], np.random.default_rng(0), SPEC)[2] == 5
    # The last group of a turn stays before its SS, and a gap of 12 frames of PAD, the longest pause, does not grow.
    end = [SPEC.se, epad, 5, pad, pad, epad, 6, SPEC.ss]
    long = [SPEC.se, epad, 5, *[pad] * 12, epad, 6, pad, pad, epad, 7, SPEC.ss]
    assert all(talker_data.jitter(end, np.random.default_rng(seed), SPEC) == end for seed in range(40))
    # 6 moves earlier or stays: later, the gap before it would have 13 frames of PAD.
    assert {talker_data.jitter(long, np.random.default_rng(seed), SPEC).index(6) for seed in range(40)} == {14, 15, 16}


def test_a_longer_lead_pairs_a_token_with_the_codes_of_an_earlier_frame_and_a_shaken_batch_moves_groups():
    plain, late = (talker_data.example(DIALOGUE, PREFIX, 2, SPEC, extra) for extra in (0, 2))
    assert np.array_equal(plain["fed"], late["fed"]) and np.array_equal(plain["keep"], late["keep"])
    assert late["codes"][0, 72:78].tolist() == [0, 1, 2, 3, 4, 5] and plain["codes"][0, 72:78].tolist() == [
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert talker_data.example(DIALOGUE, PREFIX, 0, SPEC, 2)["codes"][0, 72:76].tolist() == [0, 0, 0, 1]
    wide = record([SPEC.ss, SPEC.se, SPEC.epad, WORD] + [SPEC.pad, SPEC.pad, SPEC.pad, SPEC.epad, WORD] * 30)
    still, shaken = (talker_data.batch([wide], {"a000": PREFIX}, 4, 3, 0, SPEC, share) for share in (0.0, 1.0))
    assert np.array_equal(still["codes"], shaken["codes"]) and not np.array_equal(still["fed"], shaken["fed"])
    assert sorted(still["fed"][0].tolist()) == sorted(shaken["fed"][0].tolist())


def test_a_prompt_is_the_start_of_the_clip_with_its_stream_and_the_silence_after_it():
    stream, frame = [SPEC.se, SPEC.epad, WORD, WORD, SPEC.ss], talker_data.SAMPLES
    fed, pcm = talker_data.prompt(stream, 2, np.ones(3 * frame, np.float32), SPEC)
    assert fed == stream + [SPEC.pad] * (PROMPT - 5 + SPACER) and pcm.shape == ((PROMPT + SPACER) * frame,)
    assert not pcm[: 2 * frame].any() and pcm[2 * frame : 5 * frame].all() and not pcm[5 * frame :].any()
    fed, pcm = talker_data.prompt(stream, -1, np.ones(3 * frame, np.float32), SPEC)  # the clip starts before the SE
    assert fed[:6] == [SPEC.pad, *stream] and pcm[: 3 * frame].all() and not pcm[3 * frame :].any()
    fed, pcm = talker_data.prompt([WORD] * 100, 1, np.ones(100 * frame, np.float32), SPEC)  # longer than a prompt
    assert fed == [WORD] * PROMPT + [SPEC.pad] * SPACER and len(pcm) == (PROMPT + SPACER) * frame
    assert pcm[frame : PROMPT * frame].all() and not pcm[PROMPT * frame :].any() and not pcm[:frame].any()


def test_a_batch_is_a_function_of_the_seed_and_the_step():
    records = [DIALOGUE, record([SPEC.ss, *TURN], "a001"), record([SPEC.ss, SPEC.pad, *TURN, *TURN, *TURN])]
    prefixes = {"a000": PREFIX, "a001": PREFIX | {"codes": np.full((72, 8), 6)}}
    made = [talker_data.batch(records, prefixes, 4, 7, step, SPEC) for step in (0, 1, 2, 1)]
    assert all(np.array_equal(made[1][name], made[3][name]) for name in ("fed", "codes", "keep"))
    assert any(not np.array_equal(made[0][name], made[1][name]) for name in ("fed", "codes"))
    other = talker_data.batch(records, prefixes, 4, 8, 1, SPEC)
    assert any(not np.array_equal(other[name], made[1][name]) for name in ("fed", "codes"))
    one = made[1]
    frames = one["fed"].shape[1]
    assert one["fed"].shape == (4, frames) and one["codes"].shape == (4, 8, frames) and one["keep"].shape == (4, frames)
    assert one["fed"].dtype == one["codes"].dtype == np.int64 and one["keep"].dtype == bool
    filled = one["codes"][:, 0] == -1  # a shorter example: PAD, no code and no loss behind its end
    assert filled.any() and (one["fed"][filled] == SPEC.pad).all() and not one["keep"][filled].any()
    assert set(np.unique(one["codes"][:, :, :72])) <= {6, 7}  # every example behind the prefix of its voice


def test_factor_warms_up_over_a_twentieth_of_the_steps_and_ends_at_zero():
    loop = pytest.importorskip("saplex.train.loop")
    values = [loop.factor(step, 1000) for step in range(1000)]
    assert values[0] == pytest.approx(0.02) and values[49] == 1.0 and max(values) == 1.0
    assert values[50] == 1.0 and values[525] == pytest.approx(0.5) and 0 < values[999] < 1e-5
    assert all(a >= b for a, b in zip(values[49:], values[50:], strict=False))
    assert [loop.factor(step, 3) for step in range(3)] == [1.0, 1.0, pytest.approx(0.5)]


@pytest.mark.moshi
def test_the_loss_does_not_count_the_excluded_regions():
    import torch

    from saplex.train.talker_loss import masked

    torch.manual_seed(0)
    logits, codes = torch.randn(2, 8, 6, 8), torch.randint(8, (2, 8, 6))
    mask = torch.ones(2, 8, 6, dtype=torch.bool)
    mask[:, 1:, -1] = False  # the later codebooks of the last frame: nothing to predict
    logits[:, 1:, -1] = float("nan")
    keep = torch.tensor([[False, False, True, True, True, True], [False] * 4 + [True] * 2])
    found = masked(logits, mask, codes, keep)
    by_hand = [
        -logits[b, k, t].log_softmax(-1)[codes[b, k, t]]
        for b in range(2)
        for k in range(8)
        for t in range(6)
        if keep[b, t] and mask[b, k, t]
    ]
    assert len(by_hand) == 8 * 6 - 7 * 2 and found.item() == pytest.approx(torch.stack(by_hand).mean().item(), rel=1e-5)
    noisy = logits.clone()
    noisy[0, :, :2], noisy[1, :, :4] = 50.0, -50.0  # whatever the talker says where the loss does not count
    assert masked(noisy, mask, codes, keep).item() == found.item()
    assert masked(logits, mask, codes, torch.ones_like(keep)).item() != found.item()


def pulses(count, frames, rng):
    """Records of `frames` frames with one word each, at a random tick: its sound, the codes 1, 2 and 3, starts
    three frames later (the lead is in the stream); every other frame is silent."""
    made = []
    for tick in rng.integers(2, frames - 7, size=count):
        one = record([SPEC.ss] + [SPEC.pad] * (frames - 1))
        one["fed"][tick] = WORD
        one["agent_codes"][:] = SILENT
        one["agent_codes"][tick + 3 : tick + 6] = [[1], [2], [3]]
        made.append(one)
    return made


@pytest.fixture(scope="module")
def trained(tiny, tmp_path_factory):
    """Candidate A on tiny weights, overfitted to 32 pulses: the model, its last losses and its folder."""
    import torch

    from saplex.model.talker import talker, trainable_parameters
    from saplex.train import loop
    from saplex.train.talker_loss import loss

    torch.manual_seed(0)
    lm = talker("A", tiny["cfg"], [(token, token % 20) for token in range(30)])
    records = pulses(32, 40, np.random.default_rng(0))
    names = set(trainable_parameters(lm, "main"))
    named = {name: parameter for name, parameter in lm.named_parameters() if name in names}
    folder = tmp_path_factory.mktemp("run")

    def learn(batch):
        value = loss(lm, batch)
        value.backward()
        return value.item()

    def run(steps, deadline=None, hook=None):
        optimizer = torch.optim.AdamW(named.values(), lr=3e-3)
        return loop.train(
            folder,
            named,
            optimizer,
            600,
            lambda step: talker_data.batch(records, {"a000": PREFIX_SILENT}, 8, 0, step, SPEC),
            learn,
            0,
            "pulses",
            deadline or time.time() + 600,
            every=steps,
            hook=hook,
        )

    return {"lm": lm, "run": run, "folder": folder, "records": records, "named": named}


PREFIX_SILENT = PREFIX | {"codes": np.full((PROMPT + SPACER, 8), SILENT)}


@pytest.mark.moshi
def test_the_loop_stops_at_its_deadline_and_goes_on_from_its_checkpoint(trained):
    import torch

    seen = []
    assert trained["run"](100, hook=seen.append) == 600 and seen == [100, 200, 300, 400, 500, 600]
    log = [json.loads(line) for line in (trained["folder"] / "log.jsonl").read_text().splitlines()]
    assert [line["step"] for line in log] == seen and log[-1]["loss"] < 0.05 < log[0]["loss"]  # overfitted
    assert all(0 < line["seconds"] < 600 for line in log)
    saved = torch.load(trained["folder"] / "checkpoint.pt", weights_only=True)
    assert saved["step"] == 600 and saved["run"] == {"seed": 0, "manifest": "pulses", "steps": 600}
    assert set(saved["named"]) == set(trained["named"]) and not (trained["folder"] / "checkpoint.tmp").exists()
    assert trained["run"](100, hook=seen.append) == 600 and len(seen) == 6  # nothing is left to do


@pytest.mark.moshi
def test_a_run_that_resumes_is_the_run_that_never_stopped(tmp_path, monkeypatch):
    import torch

    from saplex.train import loop

    def run(folder, clock, seed=3, manifest="m"):
        """40 steps towards a target drawn from the step, with a deadline of 100 on the clock `clock`."""
        monkeypatch.setattr(loop, "time", SimpleNamespace(time=lambda: float(next(clock))))
        weight, calls = torch.nn.Parameter(torch.zeros(3)), []
        optimizer = torch.optim.AdamW([weight], lr=0.1)

        def batch(step):
            calls.append(step)
            return torch.randn(3, generator=torch.Generator().manual_seed(step))

        def learn(target):
            value = ((weight - target) ** 2).sum()
            value.backward()
            return value.item()

        reached = loop.train(folder, {"w": weight}, optimizer, 40, batch, learn, seed, manifest, 100.0, 10)
        return reached, weight.detach().clone(), calls

    whole = run(tmp_path / "a", itertools.repeat(0))
    first = run(tmp_path / "b", itertools.count(86))  # the deadline passes before step 15
    assert first[0] == 15 and first[2] == list(range(15))
    second = run(tmp_path / "b", itertools.repeat(0))
    assert second[0] == 40 and second[2] == list(range(15, 40))  # the batch of step 15 is the next one
    assert torch.equal(second[1], whole[1]) and whole[2] == list(range(40))
    log = [json.loads(line)["step"] for line in (tmp_path / "b" / "log.jsonl").read_text().splitlines()]
    assert log == [10, 15, 20, 30, 40]
    for other in ({"seed": 4}, {"manifest": "other"}):
        with pytest.raises(ValueError, match="is of the run"):
            run(tmp_path / "b", itertools.repeat(0), **other)


@pytest.mark.moshi
def test_one_word_at_tick_22_sounds_from_frame_25_offline_and_frame_by_frame(trained):
    """The pulse test of spec 05: the lead of three frames is in the stream once, and both paths keep it."""
    import torch

    from saplex.model.talker import forward, speak

    if not (trained["folder"] / "checkpoint.pt").exists():
        trained["run"](600)
    lm, given = trained["lm"].eval(), PROMPT + SPACER
    stream = torch.full((40,), SPEC.pad)
    stream[0], stream[22] = SPEC.ss, WORD
    sound = torch.full((8, 40), SILENT)
    sound[:, 25:28] = torch.tensor([1, 2, 3])
    prefix = torch.full((8, given), SILENT)
    fed, codes = torch.cat([torch.tensor(PREFIX["fed"]), stream]), torch.cat([prefix, sound], dim=1)
    logits, mask = forward(lm, fed[None], codes[None])
    offline = logits[0].argmax(-1)[:, given:]  # under teacher forcing: every code from the codes before it
    assert (offline[:, :39] == sound[:, :39]).all() and offline[0, 39] == SILENT and not mask[0, 1:, -1].any()
    said = speak(lm, fed, prefix, sample=False)  # on its own codes, behind the prefix
    assert said.shape == (8, given + 39) and (said[:, :given] == prefix).all()
    assert (said[:, given:] == sound[:, :39]).all()
    assert (said[:, given : given + 25] == SILENT).all() and (said[:, given + 25] == 1).all()  # one offset of three
    sampled = speak(lm, fed, prefix)[:, given:]
    assert sampled.shape == (8, 39) and (sampled[:, 25:28] != SILENT).float().mean() > 0.9
    other = torch.arange(8)[:, None].repeat(1, 5)  # a prefix comes back as it was given
    assert (speak(lm, fed, other, sample=False)[:, :5] == other).all()


def test_pairs_match_the_tokens_with_one_surface_form_in_both_vocabularies():
    script = pytest.importorskip("train_talker")
    qwen = {1: "は".encode(), 2: b" the", 3: "い".encode()[:2], 4: "本".encode(), 5: "は".encode(), 6: b" "}
    pieces = ["<unk>", None, "▁the", "は", "い", "▁", "日本", "本"]
    assert script.pairs(qwen, pieces) == [(2, 2), (1, 3), (6, 5), (4, 7)]  # no half character, the first は


@pytest.mark.moshi
@pytest.mark.parametrize("candidate", "AD")
def test_the_optimizer_of_a_phase_holds_its_parameters_and_no_other(tiny, candidate):
    from saplex.model.talker import talker, trainable_parameters

    script = pytest.importorskip("train_talker")
    lm = talker(candidate, tiny["cfg"], [(token, token % 20) for token in range(30)])
    for phase in ("warmup", "main"):
        named, adam = script.optimizer(lm, phase)
        held = {id(p) for group in adam.param_groups for p in group["params"]}
        assert list(named) == trainable_parameters(lm, phase) and held == {id(p) for p in named.values()}
        assert {name for name, p in lm.named_parameters() if p.requires_grad} == set(named)
        rates = {
            name: group["lr"]
            for group in adam.param_groups
            for name, p in named.items()
            if any(p is q for q in group["params"])
        }
        lora = {name for name in named if ".lora_" in name}
        assert bool(lora) == (candidate == "D" and phase == "main")
        assert {rates[name] for name in lora} <= {2e-5} and {rates[name] for name in set(named) - lora} == {
            2e-4 if phase == "warmup" else 1e-4
        }


@pytest.mark.moshi
def test_run_trains_the_phases_in_their_order_and_goes_on_after_a_deadline(tiny, tmp_path, monkeypatch):
    import torch

    from saplex.model.talker import talker

    script = pytest.importorskip("train_talker")
    monkeypatch.setattr(script, "SPEC", SPEC)
    torch.manual_seed(0)
    lm = talker("D", tiny["cfg"], [(token, token % 20) for token in range(30)])
    records, seen = pulses(8, 40, np.random.default_rng(1)), []
    prefixes = {"a000": PREFIX_SILENT}
    steps = {"warmup": 3, "main": 4}
    late = script.run(tmp_path, lm, records, prefixes, steps, 2, 0, time.time() - 1, lambda *at: seen.append(at))
    assert late == {"warmup": 0} and seen == []  # the deadline had passed: nothing but a checkpoint
    done = script.run(tmp_path, lm, records, prefixes, steps, 2, 0, time.time() + 600, lambda *at: seen.append(at))
    assert done == steps and seen == [("warmup", 3), ("main", 4)]
    saved = {phase: torch.load(tmp_path / phase / "checkpoint.pt", weights_only=True) for phase in steps}
    assert saved["warmup"]["step"] == 3 and len(saved["warmup"]["named"]) == 4 < len(saved["main"]["named"])
    assert (
        saved["warmup"]["run"]["manifest"] == saved["main"]["run"]["manifest"]
        and len(saved["main"]["run"]["manifest"]) == 64
    )
    with pytest.raises(ValueError, match="is of the run"):  # other records: another manifest
        script.run(tmp_path, lm, records[:4], prefixes, steps, 2, 0, time.time() + 600, lambda *at: None)


def test_train_asks_for_one_job_with_its_deadline(monkeypatch, capsys):
    script = pytest.importorskip("train_talker")
    sys.path.insert(0, str(Path(__file__).parents[1] / "cloud"))
    from test_tts_bakeoff import Job

    job = Job({"reached": {"warmup": 500, "main": 120}, "seconds": {"load": 100.0, "train": 1700.0}})
    monkeypatch.setattr(script, "train_job", job)
    script.train.info.raw_f(data="M1-11/run1", minutes=30, run="20261204T000000Z")
    options, (run, deadline, data, candidate, steps, size, seed, start, shaken, lead) = job.asked
    assert options == {"gpu": "H200", "timeout": 2100} and time.time() + 1790 < deadline < time.time() + 1801
    assert (run, data, candidate, steps, size, seed) == (
        "20261204T000000Z",
        "M1-11/run1",
        "D",
        {"warmup": 500, "main": 6000},
        4,
        0,
    )
    assert (start, shaken, lead) == ("", 0.0, 3)
    job.asked.clear()
    script.train.info.raw_f(data="M4-05/a/train", warm=0, steps=900, start="M1-14/v0", jitter=0.3, lead=4)
    assert job.asked[1][4:] == ({"warmup": 0, "main": 900}, 4, 0, "M1-14/v0", 0.3, 4)
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("run 20261204T000000Z on H200: at most $") and out[1].startswith(
        "{'warmup': 500, 'main': 120} of"
    )


def test_the_checkpoints_of_a_start_run_are_loaded_in_the_order_of_the_phases(tmp_path):
    script = pytest.importorskip("train_talker")
    with pytest.raises(RuntimeError, match="has no checkpoint of a phase"):
        script.checkpoints(tmp_path / "run")  # a run id without its task, for one
    for phase in ("main", "warmup"):
        (tmp_path / "run" / phase).mkdir(parents=True)
        (tmp_path / "run" / phase / "checkpoint.pt").touch()
    assert [file.parent.name for file in script.checkpoints(tmp_path / "run")] == ["warmup", "main"]
    (tmp_path / "run/warmup/checkpoint.pt").unlink()  # a run of `--warm 0`
    assert [file.parent.name for file in script.checkpoints(tmp_path / "run")] == ["main"]


def test_prepare_and_evaluate_ask_for_one_job_each(monkeypatch, capsys):
    script = pytest.importorskip("train_talker")
    sys.path.insert(0, str(Path(__file__).parents[1] / "cloud"))
    from test_tts_bakeoff import Job

    job = Job({"records": {"M1-11/a train": [2, 80]}, "seconds": 60.0})
    monkeypatch.setattr(script, "prepare_job", job)
    script.prepare.info.raw_f(sets="M1-11/a,M1-10/b", minutes=20)
    options, (run, deadline, sets, agents, forbidden) = job.asked
    assert options == {"timeout": 1200} and time.time() + 1190 < deadline < time.time() + 1201
    assert sets == ["M1-11/a", "M1-10/b"] and [one["id"] for one in agents] == ["a000"]
    assert forbidden == ["basis-conversations-1500-ja", "irodori-tts-v5-small", "haru-4b", "haru-122b", "j-moshi-ext"]
    assert agents[0]["clip"].endswith("reference/a000/reference.wav") and agents[0]["text"]
    assert capsys.readouterr().out.startswith(f"run {run}: {{'M1-11/a train': [2, 80]}} in 60 s")

    job = Job({"speed": {"p50": 0.014}, "said": {"all": {"cer": 0.1}}, "real": {}, "seconds": 600.0, "rows": 9})
    monkeypatch.setattr(script, "evaluate_job", job)
    script.evaluate.info.raw_f(run="20261205T000000Z", data="M1-14/run/dev", minutes=20)
    options, (run, deadline, data, count, frames) = job.asked
    assert options == {"gpu": "H200", "timeout": 1500} and time.time() + 1190 < deadline < time.time() + 1201
    assert (run, data, count, frames) == ("20261205T000000Z", "M1-14/run/dev", 24, 500)
    assert '"cer": 0.1' in capsys.readouterr().out.splitlines()[1]


def test_the_data_of_the_talker_refuses_records_of_a_real_voice(tmp_path, monkeypatch):
    script = pytest.importorskip("train_talker")
    from test_shards import TEST, record

    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    for name, rights in (("synthetic", "synthetic-ja-v0"), ("basis", "basis-conversations-1500-ja")):
        one = record(f"d4a-{name}", 12)
        one["meta"] = dataclasses.replace(one["meta"], rights_id=rights)
        (tmp_path / name / "shards").mkdir(parents=True)
        script.write_shard([one], tmp_path / name / "shards" / "000000.tar", TEST)
    forbidden = script.rights.no_talker()
    assert [len(records) for records in script.talker_records(["synthetic"], forbidden)] == [1]
    with pytest.raises(ValueError, match="basis-conversations-1500-ja must not train the talker"):
        script.talker_records(["synthetic", "basis"], forbidden)
    with pytest.raises(ValueError, match="records of recorded voices must not train the talker"):
        script.talker_records(["synthetic", "/data/user-side/records/20261209T000000Z"], forbidden)
