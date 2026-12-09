"""The trainer of the thinker on a tiny model (docs/spec/04-thinker-training.md, "Trainer"): stage 2 overfits,
the checks hold and catch what they are for, a run that resumes is the run that never stopped."""

import contextlib
import hashlib
import itertools
import json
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

from saplex.cloud import japanese  # noqa: E402
from saplex.model import thinker  # noqa: E402
from saplex.stream import IGNORE, Spec  # noqa: E402
from saplex.train import loop, thinker_data, thinker_loss, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).parents[2]
SPEC = Spec.from_first_id(40)
HEAD, TAIL, END, PAD = [1, 2, 3], [4, 5], 9, 0
HOLD = "225"  # a show of J-CHAT that is held out for the split dev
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
    before = thinker_train.accuracies(tiny, whole, SPEC)
    assert run(tmp_path, tiny) == 400
    after = thinker_train.accuracies(tiny, whole, SPEC)
    pauses = sum(SPEC.pause[0] <= target <= SPEC.pause[-1] for n in range(32) for target in example(n)["targets"])
    pieces = sum(0 <= target < SPEC.pad for n in range(32) for target in example(n)["targets"])
    assert before["pause"]["count"] == after["pause"]["count"] == pauses and after["piece"]["count"] == pieces
    assert before["pause"]["exact"] < 0.2 * pauses and after["pause"]["exact"] > 0.95 * pauses
    assert after["pause"]["exact"] <= after["pause"]["near"] <= pauses and after["piece"]["exact"] <= pieces
    gold, got = after["written"][0]
    assert len(after["written"]) == 32 and gold == [t for t in example(0)["targets"].tolist() if 0 <= t < SPEC.pad]
    assert len(got) == len(gold) and tiny.training
    assert len(after["steps"]) == pauses and {gold for gold, _ in after["steps"]} == {0, 1, 2}
    assert sum(gold == got for gold, got in after["steps"]) == after["pause"]["exact"]
    assert min(got for _, got in before["steps"]) == -1  # a model that is not trained gives other tokens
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


def test_write_gives_the_llm_what_the_thinker_reads_filled_up_at_the_left(monkeypatch):
    tiny, asked = model(), {}

    def generate(**arguments):
        asked.update(arguments, training=tiny.training)
        return torch.tensor([[7, 8, END], [7, END, PAD]])

    tiny.lm.generate = generate
    prompts = [thinker_data.spoken(HEAD, turn(n)["user_codes"][:frames], TAIL, [END]) for n, frames in ((0, 2), (1, 4))]
    assert thinker_train.write(tiny, prompts, 5, END, PAD) == [[7, 8, END], [7, END, PAD]]
    limits = {name: asked[name] for name in ("max_new_tokens", "do_sample", "eos_token_id", "pad_token_id")}
    assert limits == {"max_new_tokens": 5, "do_sample": False, "eos_token_id": END, "pad_token_id": PAD}
    assert asked["attention_mask"].tolist() == [[0, 0, 1, 1, 1, 1, 1, 1, 1], [1] * 9] and asked["training"] is False
    read = asked["inputs_embeds"]
    assert read.shape == (2, 9, test_thinker.HIDDEN) and not read[0, :2].any() and tiny.training
    assert torch.equal(read[0, 2], tiny.lm.model.embed_tokens.weight[1])  # the first token of the head
    assert torch.allclose(read[1, 3], tiny.hear(torch.as_tensor(turn(1)["user_codes"][0])), atol=1e-6)
    assert torch.equal(read[1, -1], tiny.lm.model.embed_tokens.weight[5])  # the last token of the tail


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
        "1a": (6000, 4, 4, {"adapter": 1e-4, "lora": 1e-4}),  # the plan: the adapter alone (decision 0063)
        "1b": (1000, 4, 4, {"adapter": 1e-4, "lora": 1e-4}),  # the plan: 733 of 8 x 2 on 4,000 questions
        "2": (1125, 8, 1, {"lora": 1e-4, "rows": 1e-3}),
        "3a": (3375, 8, 1, {"lora": 1e-4, "rows": 1e-3}),  # the plan: 1,125 (decision 0049)
        "3b": (1000, 2, 6, {"lora": 1e-5, "rows": 1e-4, "proj": 1e-4, "adapter": 5e-5}),  # 12 dialogues an update
        "4a": (1000, 2, 6, {"lora": 1e-5, "rows": 1e-4, "proj": 1e-4, "adapter": 5e-5}),
        "4b": (1000, 2, 6, {"lora": 1e-5, "rows": 1e-4, "proj": 1e-4, "adapter": 5e-5}),
    }
    # Eq. 9: beta, and the weights of no target, PAD, a word piece, a pause, SS and SE.
    assert (read["3a"]["beta"], read["3a"]["weights"]) == (0.8, [0.0, 0.3, 1.5, 1.0, 1.5, 1.5])
    assert (read["3b"]["beta"], read["3b"]["weights"]) == (0.4, [0.0, 0.3, 1.0, 1.0, 1.5, 1.5])
    assert (read["3b"]["frames"], read["3b"]["warm"]) == (2048, 0.03)  # the stages of dialogues have a cosine
    assert {s: (read[s]["frames"], read[s]["beta"], read[s]["weights"]) for s in ("4a", "4b")} == {
        "4a": (2048, 0.4, read["3b"]["weights"]),
        "4b": (2560, 0.4, read["3b"]["weights"]),
    }
    for stage, settings in read.items():
        assert set(settings["rates"]) == set(thinker.STAGES[stage]) and ("warm" in settings) == (
            stage in ("3b", "4a", "4b")
        )


def test_f1_meets_a_target_with_one_position_within_the_tolerance():
    pairs = [([10, 20], [12, 15, 23]), ([5], []), ([], [7])]  # 12 meets 10; 15 is too many; 23 is too far from 20
    assert thinker_train.f1(pairs) == {"gold": 3, "given": 4, "matched": 1, "f1": 2 / 7}
    assert thinker_train.f1(pairs, 3)["matched"] == 2 and thinker_train.f1([([], [])])["f1"] is None
    assert thinker_train.f1([([10, 13], [11])])["matched"] == 1  # a given position meets one target only
    # A frame early with the record fed: the event is given again at its frame, and is one event at the first.
    assert thinker_train.f1([([100], [99, 100])]) == {"gold": 1, "given": 1, "matched": 1, "f1": 1.0}
    assert thinker_train.f1([([100], [96, 97, 98, 99, 100])])["matched"] == 0


class Tok:
    """In the place of the tokenizer: a text is its lines, a line with a number is that id."""

    def __call__(self, text):
        return SimpleNamespace(input_ids=[int(line) if line.isdecimal() else line for line in text.split("\n")])


@pytest.fixture
def script(monkeypatch):
    script = pytest.importorskip("train_thinker")
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(script.japanese, "END", END)
    monkeypatch.setattr(script.japanese, "PAD", PAD)
    monkeypatch.setattr(script, "turn_parts", lambda tok, persona: (HEAD, TAIL))
    monkeypatch.setattr(script, "EAR", ("1\n2\n3", "4\n5"))
    return script


def test_the_turns_of_the_user_are_clips_of_stage_1a_with_the_line_before_each_answer_kept(
    script, tmp_path, monkeypatch
):
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    (tmp_path / "M/audio").mkdir(parents=True)
    (tmp_path / "M/text/scripts").mkdir(parents=True)
    kept = {"kept": ["0007-01", "0007-03", "0012-01"]}  # the third exchange of 0007 was not kept
    (tmp_path / "M/audio/records.json").write_text(json.dumps(kept), encoding="utf-8")
    for number, lines in (("0007", "abcdef"), ("0012", "gh")):
        rows = "".join(json.dumps({"display": line}) + "\n" for line in lines)
        (tmp_path / f"M/text/scripts/text-{number}.jsonl").write_text(rows, encoding="utf-8")
    codes = np.arange(80).reshape(10, 8)
    events = [{"type": "user_turn", "start_f": 1, "end_f": 2}, {"type": "agent_turn"}]
    events += [{"type": "user_turn", "start_f": 5, "end_f": 8}, {"type": "agent_turn"}]
    records = [
        {"meta": SimpleNamespace(id="d3b-000007", events=events), "user_codes": codes},
        {"meta": SimpleNamespace(id="d3b-000012", events=events[:2]), "user_codes": codes + 1},
    ]
    monkeypatch.setattr(
        script, "dialogues", lambda folders, split: records if (folders, split) == (["M/audio"], "train") else []
    )
    texts, clips = script.user_turns([("M/audio", "M/text")])
    assert texts == ["a", "c", "g"] and [len(clip) for clip in clips] == [2, 4, 2]
    assert np.array_equal(clips[1], codes[5:9]) and np.array_equal(clips[2], codes[1:3] + 1)
    records[1]["meta"].events += events[2:]  # two turns of the user, one line kept
    with pytest.raises(ValueError):
        script.user_turns([("M/audio", "M/text")])


def test_the_loaders_fail_when_a_record_of_train_has_a_held_out_voice(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    (tmp_path / "M/run/shards").mkdir(parents=True)
    (tmp_path / "M/run/shards/000000.tar").touch()
    who, fed = [("train", "u000"), ("dev", "u183")], np.array([SPEC.pad, SPEC.se, SPEC.pad])
    monkeypatch.setattr(
        script,
        "read_shard",
        lambda shard: [{"meta": SimpleNamespace(split=split, user_voice=voice), "fed": fed} for split, voice in who],
    )
    assert [one["meta"].user_voice for one in script.single_turns(["M/run"], "dev")] == ["u183"]
    assert [one["meta"].user_voice for one in script.dialogues(["M/run"], "train")] == ["u000"]
    who.append(("train", "u190"))  # a sealed voice in a record of train
    assert len(script.dialogues(["M/run"], "dev")) == 1
    for load in (script.dialogues, script.single_turns):
        with pytest.raises(ValueError, match="held-out voices in training data: u190"):
            load(["M/run"], "train")


def test_the_script_trains_stage_2_on_single_turns_and_reports_the_pauses_of_an_overfit(script, tmp_path, monkeypatch):
    records, commits = [turn(index) for index in range(40)], []
    settings, late = SETTINGS | {"steps": 5}, time.time() + 600
    made = script.staged("2", records, None, Tok(), "persona")
    assert made[0][:2] == ["t0 " + str(turn(0)["meta"].frames), "t1 " + str(turn(1)["meta"].frames)]
    assert np.array_equal(made[1](3)["targets"], example(3)["targets"])
    result = script.run(tmp_path / "a", model(), "2", settings, made, 32, 0, late, lambda: commits.append(1))
    assert result["reached"] == 5 and result["examples"] == 32 and commits == [1]
    assert result["pause"]["count"] > 0 and result["piece"]["count"] > 0 and "text" not in result
    monkeypatch.setattr(script.japanese, "text", lambda tokens, ids: "".join(chr(0x3041 + token) for token in ids))
    numbers = script.timed(model(), made[1], 8, 4, tokens={0: b""})
    assert numbers["text"]["reference_chars"] == numbers["piece"]["count"] and 0 < numbers["text"]["cer"] <= 1
    assert sum(row[0] for row in numbers["by_steps"].values()) == numbers["pause"]["count"]
    assert sum(row[1] for row in numbers["by_steps"].values()) == numbers["pause"]["exact"]
    assert sum(row[2] for row in numbers["by_steps"].values()) == numbers["pause"]["near"]
    assert sum(count for _, count in numbers["given"]) == numbers["pause"]["count"]
    assert result["log"]["step"] == 5 and result["log"]["loss"] > 0
    result = script.run(tmp_path / "b", model(), "2", settings, made, 0, 0, late, lambda: None)
    assert (result["reached"], result["examples"]) == (5, 40) and "pause" not in result
    with pytest.raises(ValueError, match="is of the run"):  # other examples: another manifest
        script.run(tmp_path / "b", model(), "2", settings, made, 32, 0, late, lambda: None)
    with pytest.raises(ValueError, match="no examples for stage 5"):
        script.staged("5", records, None, Tok(), "persona")


def test_turn_parts_are_the_chat_turns_around_the_audio():
    head, tail = pytest.importorskip("train_thinker").turn_parts(Tok(), "persona")
    assert head == ["<|im_start|>system", "persona<|im_end|>", "<|im_start|>user", "<|audio_start|>"]
    assert tail == ["<|audio_end|><|im_end|>", "<|im_start|>assistant", ""]


def test_stage_1a_reads_the_windows_and_their_sentences(script, tmp_path):
    codes = np.arange(8 * 9).reshape(9, 8)
    np.savez(tmp_path / "train.npz", codes=codes, ends=np.array([4, 9]))
    (tmp_path / "train.json").write_text(json.dumps(["6\n7", "8"]), encoding="utf-8")
    texts, made, update = script.staged("1a", [], [tmp_path], Tok(), "persona")
    assert texts == ["6\n7", "8"]
    assert update(model(), [thinker_data.batch([made(0), made(1)], PAD)]) > 0  # the NLL of the window
    assert made(0)["ids"].tolist() == [1, 2, 3, 0, 0, 0, 0, 4, 5, 6, 7] and made(0)["targets"][-3:].tolist() == [
        6,
        7,
        END,
    ]
    assert np.array_equal(made(1)["codes"][3:8], codes[4:]) and made(1)["targets"][-2:].tolist() == [8, END]
    prompt = script.ear([tmp_path], "train", Tok())[1](1, written=False)
    assert prompt["ids"].tolist() == [1, 2, 3, 0, 0, 0, 0, 0, 4, 5] and prompt["targets"][-1] == END
    short, made, _ = script.staged("1a", [], [tmp_path], Tok(), "persona", {"longest": 4})
    assert short == ["6\n7"] and made(0)["targets"][-3:].tolist() == [6, 7, END]
    both, made = script.ear([tmp_path, tmp_path], "train", Tok())  # two folders, one after the other
    assert both == texts * 2 and np.array_equal(made(3)["codes"][3:8], codes[4:]) and len(made(2)["codes"]) == 11
    # A sentence of more than 1.5 characters per frame is not what its window says: training leaves it out.
    (tmp_path / "train.json").write_text(json.dumps(["6\n7", "8 8 8 8 8"]), encoding="utf-8")
    assert script.staged("1a", [], [tmp_path], Tok(), "persona")[0] == ["6\n7"]
    assert script.ear([tmp_path], "train", Tok())[0] == ["6\n7", "8 8 8 8 8"]  # as `hear` reads its clips: all


def test_a_question_is_the_user_before_the_se_for_both_ears(script, monkeypatch):
    def read(blob, dtype, always_2d):  # two channels at 24 kHz: the user's is its sample numbers
        frames = int(blob.read().decode())
        return np.stack(
            [np.arange(frames * 1920, dtype=np.float32), np.zeros(frames * 1920, np.float32)], axis=1
        ), 24000

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
    monkeypatch.setitem(sys.modules, "soxr", SimpleNamespace(resample=lambda wave, rate, to: wave[:: rate // 8000]))
    records = [turn(index) | {"audio": str(turn(index)["meta"].frames).encode()} for index in range(8)]
    records = [one | {"fed": np.array(one["fed"]), "label": np.array(one["label"])} for one in records]
    one, quiet = script.question(records[0], HEAD, TAIL), records[0]["fed"].tolist().index(SPEC.se)
    pieces = [token for token in records[0]["fed"].tolist() if token < SPEC.pad]
    assert one["targets"][one["targets"] != IGNORE].tolist() == [*pieces, END] and int(one["audio"].sum()) == quiet
    assert one["wave"].tolist() == list(range(0, quiet * 1920, 3))  # the user's channel before the SE
    prompt = script.question(records[0], HEAD, TAIL, answer=False)
    assert prompt["ids"].tolist() == [*HEAD, *[0] * quiet, *TAIL]
    assert script.own_prompts([prompt], [2]) == [[*HEAD, script.japanese.AUDIO, script.japanese.AUDIO, *TAIL]]


def test_stage_1b_distils_the_thinker_that_reads_an_utterance_and_keeps_the_read_out(script, tmp_path, monkeypatch):
    # Two utterances of `teach` with the answers that the teacher wrote, and the same folder as windows of 1a.
    np.savez(tmp_path / "train.npz", codes=np.arange(8 * 9).reshape(9, 8), ends=np.array([4, 9]))
    (tmp_path / "train.json").write_text(json.dumps(["6\n7", "8"]), encoding="utf-8")
    (tmp_path / "answers.json").write_text(json.dumps([[7, 8, END], [9, END]]), encoding="utf-8")
    tiny, read = model(), []
    state = {key: value.detach().clone() for key, value in thinker.trainable_state(tiny).items()}
    texts, made, update = script.staged("1b", [], [tmp_path], Tok(), "persona", state=state, taught=[tmp_path])
    assert texts == ["6\n7", "8"] and made(1)["targets"][-2:].tolist() == [9, END] and int(made(1)["audio"].sum()) == 5
    assert made(1)["ids"].tolist()[: len(HEAD)] == HEAD  # the student hears the utterance where the question was
    assert made(1)["prompt"] == Tok()(script.japanese.chat_prompt("persona", "8")).input_ids  # the teacher reads it
    assert [made(i)["heard"]["targets"][-2].item() for i in (0, 1)] == [7, 8]  # a window of 1a with each

    lora = [parameter for name, parameter in tiny.named_parameters() if ".B." in name]
    torch.nn.init.ones_(lora[0])  # a LoRA that an earlier stage trained
    plain = []

    def teacher(lm, prompts, written):
        read.append((lm is tiny.lm, prompts, written))
        plain.append(all(not parameter.any() for parameter in lora) and not tiny.training)
        return torch.zeros(sum(map(len, written)), test_thinker.VOCAB)  # a teacher without an opinion

    monkeypatch.setattr(script.japanese, "written_logits", teacher)
    batch = thinker_data.batch([made(0), made(1)], PAD)
    value = update(tiny, [batch])
    assert read == [(True, [made(0)["prompt"], made(1)["prompt"]], [[7, 8, END], [9, END]])]
    assert plain == [True] and lora[0].all() and tiny.training  # the teacher reads without the LoRA; it is back
    with torch.no_grad():
        student, _ = thinker_loss.target_logits(tiny, batch)
        distilled = thinker_loss.distill(student, torch.zeros(5, test_thinker.VOCAB)).item()
    assert value > distilled > 0  # the read-out of the windows is added
    settings = {"steps": 3, "batch": 2, "accumulate": 2, "rates": {"adapter": 1e-2, "lora": 1e-2}}
    result = script.run(tmp_path, tiny, "1b", settings, (texts, made, update), 0, 0, time.time() + 600, lambda: None)
    assert result["reached"] == 3 and result["examples"] == 2 and len(read) == 1 + 2 * 3


def test_both_ears_write_the_same_clips_and_the_thinker_judges_the_answers(script, monkeypatch):
    calls = []
    monkeypatch.setattr(script.japanese, "transcribe", lambda lm, tok, extractor, waves: [[1]] * len(waves))
    monkeypatch.setattr(script.japanese, "text", lambda tokens, ids: "".join(map(str, ids)))
    monkeypatch.setattr(script.japanese, "features", lambda lm, extractor, waves: ([1] * len(waves), {"f": 1}))

    def generate(lm, tok, prompts, audio=None, **settings):
        calls.append((prompts, audio, settings))
        return [[1, 2]] * len(prompts) if audio else [["yes"], ["No"], ["Yes."], ["no"]]

    monkeypatch.setattr(script.japanese, "generate", generate)
    monkeypatch.setattr(script, "cast", lambda model: contextlib.nullcontext())
    written = iter([[[1], [3]], [[1, 2], [1, 3]], [[9], [1, 2]]])
    write = lambda model, prompts, limit, end, pad: next(written)  # noqa: E731
    monkeypatch.setattr(thinker_train, "write", write)
    tiny = SimpleNamespace(lm=torch.nn.Identity())  # no LoRA to turn off for the own ear
    prompt = lambda index, written: {"index": index, "written": written}  # noqa: E731
    assert script.heard_rows(tiny, "tok", "ex", {}, prompt, [(4, "a"), (7, "b")]) == [
        {"own": "1", "new": "1"},
        {"own": "1", "new": "3"},
    ]
    questions = [{"wave": "w", "ids": np.array([5, 0, 6]), "audio": np.array([False, True, False])}] * 2
    rows = script.answered_rows(tiny, "tok", "ex", {}, questions, questions)
    assert rows == [
        {"own": "12", "new": "12", "other": "9", "same_new": True, "same_other": True},
        {"own": "12", "new": "13", "other": "12", "same_new": False, "same_other": False},
    ]
    assert calls[0][:2] == ([[5, script.japanese.AUDIO, 6]] * 2, {"f": 1}) and calls[1][2] == {"max_new_tokens": 4}
    assert (
        calls[1][0][1].startswith("<|im_start|>user\nDo these two replies")
        and "First: 12\nSecond: 13" in calls[1][0][1]
    )
    assert "Second: 9" in calls[1][0][2] and calls[1][0][3].endswith("Second: 12<|im_end|>\n<|im_start|>assistant\n")


def test_the_parts_of_the_windows_come_back_by_the_number_of_their_window(script, tmp_path):
    first = {7: np.arange(16).reshape(2, 8), 2: np.arange(24).reshape(3, 8) + 100}
    script.keep_part(tmp_path, "train", "0-000000", first)
    script.keep_part(tmp_path, "train", "1-000800", {5: np.zeros((1, 8), np.int16)})
    script.keep_part(tmp_path, "test", "0-000000", {0: np.ones((4, 8), np.int16)})
    kept = script.parts(tmp_path, "train")
    assert sorted(kept) == [2, 5, 7] and all(np.array_equal(kept[index], first[index]) for index in first)
    assert script.parts(tmp_path, "test")[0].shape == (4, 8) and script.parts(tmp_path, "other") == {}


def test_the_entries_ask_for_one_job_each(monkeypatch, capsys):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    seconds = {"load": 200.0, "train": 400.0}
    job = Job(
        {
            "reached": 300,
            "examples": 32,
            "pause": {"near": 9},
            "piece": 1,
            "seconds": seconds,
            "log": None,
            "allocated": 2**36,
        }
    )
    monkeypatch.setattr(script, "train_job", job)
    script.train.info.raw_f(stage="1a", data="w", scale=10.0, longest=150, minutes=5)
    assert job.asked[1][3] == {
        "steps": 6000,
        "batch": 4,
        "accumulate": 4,
        "rates": {"adapter": 1e-3, "lora": 1e-3},
        "longest": 150,
    }
    job.asked.clear()
    capsys.readouterr()
    script.train.info.raw_f(stage="2", data="M1-10/a,M1-10/b", start="M2-05/run", overfit=32, steps=300, minutes=30)
    options, (run_id, deadline, stage, settings, data, start, persona, overfit, seed, heard) = job.asked
    assert options == {"gpu": "H200", "timeout": 2100} and time.time() + 1790 < deadline < time.time() + 1801
    assert (stage, data, start, overfit, seed, heard) == ("2", "M1-10/a,M1-10/b", "M2-05/run", 32, 0, "")
    assert settings == {"steps": 300, "batch": 8, "accumulate": 1, "rates": {"lora": 1e-4, "rows": 1e-3}}
    assert persona.startswith("あなたは") and not persona.endswith("\n")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"run {run_id} on H200: at most $") and out[1].startswith("300 of 300 steps in 600 s, $")
    assert out[2].endswith("64.0 GiB of the GPU") and out[3] == "on the 32 examples: pauses {'near': 9}, word pieces 1"
    job.asked.clear()
    script.train.info.raw_f(stage="1b", data="M4-03/taught", start="M4-03/run", heard="w,M2-05/turns")
    assert job.asked[1][2] == "1b" and job.asked[1][-1] == "w,M2-05/turns"  # the windows of the read-out

    job = Job({"windows": 3, "seconds": {"fetch": 60.0, "encode": 60.0}})
    monkeypatch.setattr(script, "windows_job", job)
    script.windows.info.raw_f(count=100, minutes=20)
    assert job.asked[0] == {"timeout": 1200} and job.asked[1][2:] == (100, 12, 0, 0)
    job.asked.clear()
    script.windows.info.raw_f(count=100, most=1, minutes=20, skip=40)
    assert job.asked[1][2:] == (100, 1, 0, 40)
    job = Job({"seconds": 60.0, "utterances": 16})
    monkeypatch.setattr(script, "teach_job", job)
    script.teach.info.raw_f(data="w,M2-05/turns", count=8, minutes=20)
    assert job.asked[0] == {"timeout": 1200} and job.asked[1][2] == "w,M2-05/turns" and job.asked[1][4] == 8
    job = Job({"seconds": 60.0, "clips": 3})
    monkeypatch.setattr(script, "reazon_job", job)
    script.reazonspeech.info.raw_f(first=29, minutes=20)
    assert job.asked[0] == {"timeout": 1200} and job.asked[1][2:] == (29, 29)
    job = Job({"seconds": 60.0, "new": {"cer": 0.2}})
    monkeypatch.setattr(script, "hear_job", job)
    script.hear.info.raw_f(start="M2-05/run", data="w")
    assert job.asked[1][2:4] == ("M2-05/run", "w") and len(job.asked[1][4]) == 7  # the clips that are too short
    job = Job({"seconds": 60.0, "same_new": 9})
    monkeypatch.setattr(script, "answer_job", job)
    script.answer.info.raw_f(start="M2-05/run", data="M1-10/a")
    assert job.asked[1][2:4] == ("M2-05/run", "M1-10/a") and job.asked[1][5] == 8
    assert "'same_new': 9" in capsys.readouterr().out
    job = Job({"seconds": 60.0, "pause": {"near": 5}})
    monkeypatch.setattr(script, "pauses_job", job)
    script.pauses.info.raw_f(start="M2-06/run", data="M1-10/a")
    assert (
        job.asked[1][2:4] == ("M2-06/run", "M1-10/a")
        and job.asked[1][5:] == (8, "2", False)  # one stream unless a stage is named
        and "'near': 5" in capsys.readouterr().out
    )


def test_pools_give_each_source_its_share_in_a_pass_over_its_own_examples():
    pooled = thinker_train.pools(["jchat", "cv", "reazon"], [30, 10, 30], {"jchat": 0.75})
    assert pooled == [[0, 30, 750], [30, 10, 62], [40, 30, 188]]  # the rest goes by the number of examples
    drawn = [thinker_train.picks(70, 16, 3, step, pooled) for step in range(125)]  # 2,000 draws: two periods
    flat = [index for step in drawn for index in step]
    assert [sum(a <= index < a + n for index in flat) for a, n, _ in pooled] == [1500, 124, 376]
    assert flat[:1000] != flat[1000:] and all(0 <= index < 70 for index in flat)
    assert drawn[7] == thinker_train.picks(70, 16, 3, 7, pooled) != thinker_train.picks(70, 16, 4, 7, pooled)
    first = [index for index in flat[:1000] if index < 30]  # 750 draws of 30 examples: whole passes and a rest
    assert sorted(first[:30]) == list(range(30))
    for shares, names in (({"a": 0.5}, ["a"]), ({"a": 0.5, "b": 0.5}, ["a", "b", "c"]), ({"x": 0.5}, ["a", "b"])):
        with pytest.raises(ValueError):
            thinker_train.pools(names, [5] * len(names), shares)
    with pytest.raises(ValueError, match="no example in b"):
        thinker_train.pools(["a", "b"], [5, 0], {"a": 0.5})
    with pytest.raises(ValueError, match="too small for b"):
        thinker_train.pools(["a", "b", "c"], [5, 700, 200000], {"a": 0.75})
    assert thinker_train.pools(["a", "b"], [5, 5], {"a": 0.4, "b": 0.6}) == [[0, 5, 400], [5, 5, 600]]


def windows_folder(folder, sentences, sizes):
    folder.mkdir(parents=True)
    np.savez(folder / "train.npz", codes=np.arange(8 * sum(sizes)).reshape(-1, 8), ends=np.cumsum(sizes))
    (folder / "train.json").write_text(json.dumps(sentences), encoding="utf-8")
    return folder


def test_stage_1a_drops_windows_that_are_too_long_or_have_no_sentence_and_mixes_by_source(script, tmp_path):
    first = windows_folder(tmp_path / "a", ["6", "", "7 7", "8"], [4, 3, 40, 5])
    second = windows_folder(tmp_path / "b", ["9", "5"], [2, 6])
    texts, made, _ = script.staged("1a", [], [first], Tok(), "persona", {"longest": 10})
    assert texts == ["6", "8"] and made(1)["targets"][-2:].tolist() == [8, END]  # no empty one, none of 40 frames
    stored = script.stored([first, second], "train", lambda text, size: size <= 10 and text)
    assert stored[0] == ["6", "8", "9", "5"] and stored[2:] == ([0, 4, 9, 11], [4, 9, 11, 17])
    assert len(stored[1]) == 17 and stored[1][4:9].tolist() == np.arange(8 * 47, 8 * 52).reshape(-1, 8).tolist()
    empty = windows_folder(tmp_path / "empty", [], [])  # an archive of held-out shows only leaves an empty part
    assert script.stored([empty, second], "train")[0] == ["9", "5"]
    settings = {"longest": 10, "shares": {"a": 0.75}}
    texts, made, _ = script.staged("1a", [], {"a": [first], "b": [second]}, Tok(), "persona", settings)
    assert texts == ["6", "8", "9", "5"] and settings["pools"] == [[0, 2, 750], [2, 2, 250]]
    assert made(1)["targets"][-2:].tolist() == [8, END] and made(2)["targets"][-2:].tolist() == [9, END]


def test_a_run_with_other_shares_is_another_run_and_every_saves_the_trained_parts(script, tmp_path):
    records, late = [turn(index) for index in range(8)], time.time() + 600
    made = script.staged("2", records, None, Tok(), "persona")
    settings = SETTINGS | {"steps": 4, "every": 2}
    script.run(tmp_path, model(), "2", settings, made, 0, 0, late, lambda: None)
    assert sorted(file.name for file in tmp_path.glob("model-*.pt")) == ["model-000002.pt", "model-000004.pt"]
    thinker.load_trainable(model(1), tmp_path / "model-000002.pt")  # a file that a later stage or a job can load
    with pytest.raises(ValueError, match="is of the run"):
        script.run(tmp_path, model(), "2", settings | {"pools": [[0, 4, 500], [4, 4, 500]]}, made, 0, 0, late, print)


def test_the_data_of_jchat_are_all_finished_parts_or_named_ones_and_never_a_held_out_one(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.jchat, "ROOT", str(tmp_path))
    for folder, shows in (("windows/podcast-00001", ["s1"]), ("windows/youtube-00002", ["s2"])):
        windows_folder(tmp_path / folder, ["a"], [3])
        (tmp_path / folder / "meta.json").write_text(json.dumps({"shows": shows}), encoding="utf-8")
    (tmp_path / "windows/youtube-00003").mkdir()  # not finished: no meta.json
    (tmp_path / "heldout/dev/podcast-00018").mkdir(parents=True)
    groups = script.window_groups("jchat,jchat:youtube-00002,M4-03/run,cv")
    assert [folder.name for folder in groups["jchat"]] == ["podcast-00001", "youtube-00002"]
    assert [folder.name for folder in groups["jchat:youtube-00002"]] == ["youtube-00002"]
    assert groups["M4-03/run"] == [Path(script.volume.RUNS_MOUNT, "M4-03/run")]
    assert groups["cv"] == [Path(script.commonvoice.WINDOWS, "cv")]
    for named in ("jchat:podcast-00018", "jchat:podcast-00001+youtube-00024"):
        with pytest.raises(ValueError, match="held-out"):
            script.window_folders(named)
    with pytest.raises(FileNotFoundError, match="youtube-00003"):
        script.window_folders("jchat:youtube-00003")
    (tmp_path / "windows/podcast-00001/meta.json").write_text(json.dumps({"shows": [HOLD]}), encoding="utf-8")
    with pytest.raises(ValueError, match="1 held-out shows"):
        script.window_folders("jchat")


def test_hear_reads_the_stored_sets_after_their_codes_are_made_and_prints_one_table(monkeypatch, capsys):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    codes = Job({"cer-a": 3})
    monkeypatch.setattr(script, "set_codes_job", codes)
    job = Job({"seconds": 60.0, "sets": {"cer-a": {"clips": 3, "own": 0.1, "new": 0.5}}})
    monkeypatch.setattr(script, "hear_sets_job", job)
    script.hear.info.raw_f(start="M7-B2/run/model-001000.pt", sets="cer-a,cer-b", minutes=10)
    assert job.asked[1][2:] == ("M7-B2/run/model-001000.pt", ["cer-a", "cer-b"]) and codes.asked[0] == {"timeout": 600}
    assert "cer-a                            3   10.0   50.0" in capsys.readouterr().out
    train = Job({"reached": 1, "seconds": {"load": 1.0, "train": 1.0}, "log": None, "allocated": 2**30})
    monkeypatch.setattr(script, "train_job", train)
    script.train.info.raw_f(stage="1a", data="jchat,M4-03/a", shares="jchat=0.75", every=500, minutes=5)
    assert train.asked[1][3]["shares"] == {"jchat": 0.75} and train.asked[1][3]["every"] == 500


def test_a_result_of_a_step_file_goes_to_the_run_folder_under_a_name_with_the_step(script):
    base = Path(script.volume.RUNS_MOUNT)
    assert script.result_file("M7-B2/r", "hear.json") == base / "M7-B2/r/hear.json"
    assert script.result_file("M7-B2/r/model.pt", "hear.json") == base / "M7-B2/r/hear.json"
    assert script.result_file("M7-B2/r/model-000020.pt", "answer.json") == base / "M7-B2/r/answer-000020.json"
    assert script.result_file("M7-B2/r/model-000020.pt", "pauses.json") == base / "M7-B2/r/pauses-000020.json"


def test_a_resume_reads_the_jchat_parts_that_the_run_recorded_and_not_those_added_since(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(script.runs, "commit", lambda: None)
    for name in ("podcast-00001", "youtube-00002"):
        folder = tmp_path / "jchat/windows" / name
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"shows": ["s"]}), encoding="utf-8")
    out = tmp_path / "run"
    assert script.recorded_parts(out, "jchat,M4-03/a") == {"jchat": ["podcast-00001", "youtube-00002"]}
    new = tmp_path / "jchat/windows/youtube-00003"
    new.mkdir()
    (new / "meta.json").write_text(json.dumps({"shows": ["s"]}), encoding="utf-8")
    again = script.recorded_parts(out, "jchat,M4-03/a")
    assert [folder.name for folder in script.window_groups("jchat", again)["jchat"]] == [
        "podcast-00001",
        "youtube-00002",
    ]
    assert len(script.window_groups("jchat")["jchat"]) == 3  # a new run reads all three


def test_shares_are_for_stage_1a_and_not_with_an_overfit(monkeypatch):
    script = pytest.importorskip("train_thinker")
    monkeypatch.setattr(script, "train_job", None)  # nothing may start
    with pytest.raises(ValueError, match="stage 1a only"):
        script.train.info.raw_f(stage="2", data="a", shares="a=0.5")
    with pytest.raises(ValueError, match="--overfit"):
        script.train.info.raw_f(stage="1a", data="a,b", shares="a=0.5", overfit=8)


def test_all_jchat_parts_leave_out_the_empty_training_part_of_an_archive_of_held_out_shows(
    script, tmp_path, monkeypatch
):
    monkeypatch.setattr(script.jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(script.runs, "commit", lambda: None)
    for folder, shows in (
        ("windows/podcast-00001", ["s"]),
        ("windows/podcast-00018", []),
        ("heldout/dev/podcast-00018", ["d"]),
    ):
        (tmp_path / "jchat" / folder).mkdir(parents=True)
        (tmp_path / "jchat" / folder / "meta.json").write_text(json.dumps({"shows": shows}), encoding="utf-8")
    groups = script.window_groups("jchat", script.recorded_parts(tmp_path / "run", "jchat"))
    assert [folder.name for folder in groups["jchat"]] == ["podcast-00001"]


def test_a_run_of_a_constant_rate_goes_on_to_more_steps_and_one_with_a_schedule_does_not(tmp_path):
    weight = torch.nn.Parameter(torch.zeros(1))
    sgd, late = torch.optim.SGD([weight], lr=0.5), time.time() + 60

    def learn(step):
        weight.grad = torch.ones(1)
        return 1.0

    def train(steps, seed=0, warm=None):
        return loop.train(tmp_path, {"w": weight}, sgd, steps, lambda s: s, learn, seed, "m", late, warm=warm)

    assert train(2) == 2 and train(5) == 5 and weight.item() == -2.5  # three more updates, not five
    for other in ({"steps": 6, "warm": 0.1}, {"steps": 6, "seed": 1}):
        with pytest.raises(ValueError, match="is of the run"):
            train(**other)


def test_a_frame_goes_with_the_vector_of_the_own_ear_that_is_centred_at_or_before_its_start():
    places = thinker_loss.own_places(51).tolist()
    assert places[:25] == list(range(25))  # 13 vectors in the first second, 12 of the 13 of the second one
    assert places[25:27] == [26, 27] and places[50] == 52  # 25 frames take 26 vectors: one has no frame
    for count in range(1, 400):  # every frame of a window has its vector
        assert thinker_loss.own_places(count)[-1] < japanese.audio_tokens(8 * count)


def test_the_frame_loss_is_the_cosine_and_a_tenth_of_the_relative_distance_and_reaches_the_student_alone():
    torch.manual_seed(0)
    teacher = (torch.randn(50, 16) + 3).requires_grad_()
    assert thinker_loss.frames(teacher.detach().clone(), teacher).item() == pytest.approx(0, abs=1e-6)
    student = (3 * teacher.detach()).requires_grad_()  # the same direction, three times as long
    loss = thinker_loss.frames(student, teacher)
    loss.backward()
    assert loss.item() == pytest.approx(0.1 * 4, abs=1e-5) and teacher.grad is None and student.grad.any()
    assert thinker_loss.frames(-teacher.detach(), teacher).item() == pytest.approx(2 + 0.1 * 4, abs=1e-5)  # mirrored
    assert thinker_loss.frames(torch.zeros(50, 16), teacher).item() == pytest.approx(1 + 0.1, abs=1e-5)  # silent


def test_stage_1a_without_the_new_options_is_the_trainer_as_it_was(script, tmp_path):
    folder = windows_folder(tmp_path / "a", ["6", "7\n7", "8"], [4, 6, 5])
    texts, made, update = script.staged("1a", [], [folder], Tok(), "persona", {"distill": 0.0, "layers": 0})
    assert set(made(0)) == {"ids", "codes", "audio", "targets"}  # no audio is read
    tiny, late = model(), time.time() + 600
    window = [thinker_data.batch([made(0), made(1)], PAD), thinker_data.batch([made(2)], PAD)]
    torch.manual_seed(0)
    value = update(tiny, window)
    bias = tiny.user_in_proj.bias.grad.clone()
    tiny.zero_grad()
    torch.manual_seed(0)
    assert value == thinker_loss.window(window, lambda one: thinker_train.nll(tiny, one))  # the transcript loss
    assert torch.equal(tiny.user_in_proj.bias.grad, bias)
    settings = {"steps": 2, "batch": 2, "accumulate": 1, "rates": {"adapter": 1e-2, "lora": 1e-2}, "distill": 0.0}
    script.run(tmp_path / "run", tiny, "1a", settings | {"layers": 0}, (texts, made, update), 0, 0, late, print)
    saved = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert saved["run"]["manifest"] == hashlib.sha256("\n".join(texts).encode()).hexdigest()  # as without them
    assert not (tmp_path / "run" / "frames.jsonl").exists()
    for other in ({"distill": 0.5}, {"layers": 1}):  # another arm is another run
        with pytest.raises(ValueError, match="is of the run"):
            script.run(tmp_path / "run", model(), "1a", settings | other, (texts, made, update), 0, 0, late, print)


def test_the_frame_distillation_pairs_the_frames_of_a_window_with_the_vectors_of_the_own_ear(
    script, tmp_path, monkeypatch
):
    soundfile = pytest.importorskip("soundfile")
    first = windows_folder(tmp_path / "a", ["6", "7\n7", "8"], [30, 4, 26])
    wave = (np.arange(60 * 1280) % 2000 / 32768).astype(np.float32)
    soundfile.write(first / "audio.flac", wave, 16000)  # as a part of J-CHAT keeps the audio of its windows
    second = windows_folder(tmp_path / "b", ["9"], [5])  # a folder that keeps none
    texts, made, update = script.staged("1a", [], [first, second], Tok(), "persona", {"distill": 0.5}, extractor="x")
    assert made(3)["wave"] is None and np.allclose(made(2)["wave"], wave[34 * 1280 :], atol=1e-4)
    short = script.staged("1a", [], [first, second], Tok(), "persona", {"distill": 0.5, "longest": 28})
    assert short[0] == ["7\n7", "8", "9"] and np.allclose(short[1](1)["wave"], wave[34 * 1280 :], atol=1e-4)
    tiny, heard, compared = model(), [], []

    def own(lm, extractor, waves):  # the vector at the place k of the clip c is k + 100 c
        heard.append((lm is tiny.lm, extractor, [len(one) for one in waves]))
        counts = [japanese.audio_tokens(len(one) // 160) for one in waves]
        rows = [torch.arange(count) + 100.0 * at for at, count in enumerate(counts)]
        return counts, {}, [row[:, None].expand(-1, test_thinker.HIDDEN) for row in rows]

    def frames(student, teacher):
        compared.append((student, teacher))
        return student.pow(2).mean()

    monkeypatch.setattr(script.japanese, "own_ear", own)
    monkeypatch.setattr(thinker_loss, "frames", frames)
    window = [thinker_data.batch([made(0), made(3), made(2)], PAD), thinker_data.batch([made(3)], PAD)]
    torch.manual_seed(0)
    value = update(tiny, window)
    bias = tiny.user_in_proj.bias.grad.clone()
    assert heard == [(True, "x", [30 * 1280, 26 * 1280])] and len(compared) == 1  # the windows with audio alone
    student, teacher = compared[0]
    paired = [*range(25), *range(26, 31), *range(100, 125), 126]  # frame 25 goes with the vector 26
    assert teacher[:, 0].tolist() == paired and teacher.shape == (56, test_thinker.HIDDEN)
    with torch.no_grad():
        read = thinker_loss.inputs(tiny, window[0])
    assert torch.equal(student, read[[0, 2]][torch.as_tensor(window[0]["audio"][[0, 2]])])  # what the ear gives
    tiny.zero_grad()
    torch.manual_seed(0)
    assert value == pytest.approx(thinker_loss.window(window, lambda one: thinker_train.nll(tiny, one)))  # the NLL
    assert not torch.allclose(tiny.user_in_proj.bias.grad, bias)  # the frame loss was back-propagated with it
    targets = [int((one["targets"] != IGNORE).sum()) for one in window]
    assert update.seen == [pytest.approx(student.pow(2).mean().item() * targets[0] / sum(targets))]
    update.seen.clear()
    settings = {"steps": 2, "batch": 2, "accumulate": 2, "rates": {"adapter": 1e-3, "lora": 1e-3}}
    late, folder = time.time() + 600, tmp_path / "run"
    result = script.run(
        folder, tiny, "1a", settings | {"distill": 0.5, "every": 1}, (texts, made, update), 0, 0, late, print
    )
    lines = [json.loads(line) for line in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    assert result["reached"] == 2 and [line["step"] for line in lines] == [1, 2] and lines[0]["frame"] > 0
    with pytest.raises(ValueError, match="is of the run"):  # another weight is another run
        script.run(folder, tiny, "1a", settings | {"distill": 1.0}, (texts, made, update), 0, 0, late, print)


def test_the_new_options_of_stage_1a_go_into_the_settings_with_the_rate_of_the_layers(monkeypatch):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    plain = tomllib.loads((ROOT / "configs" / "stages" / "1a.toml").read_text(encoding="utf-8"))
    assert script.chosen("1a") == plain and script.chosen("1a", steps=7, every=3) == plain | {"steps": 7, "every": 3}
    made = script.chosen("1a", scale=2.0, distill=0.5, layers=4)
    assert made["distill"] == 0.5 and made["layers"] == 4
    assert made["rates"] == {"adapter": 2e-4, "lora": 2e-4, "layers": 2e-3}  # ten times the adapter's
    with pytest.raises(ValueError, match="stage 1a only"):
        script.chosen("2", layers=4)
    train = Job({"reached": 1, "seconds": {"load": 1.0, "train": 1.0}, "log": None, "allocated": 2**30})
    monkeypatch.setattr(script, "train_job", train)
    script.train.info.raw_f(stage="1a", data="a", distill=0.5, layers=4, minutes=5)
    assert train.asked[1][3]["distill"] == 0.5 and train.asked[1][3]["rates"]["layers"] == 1e-3


def test_a_run_of_stage_1a_trains_the_new_layers_of_the_ear_and_saves_them_with_the_model(script, tmp_path):
    folder = windows_folder(tmp_path / "a", ["6", "7\n7", "8"], [4, 6, 5])
    made, tiny, late = script.staged("1a", [], [folder], Tok(), "persona"), model(), time.time() + 600
    tiny.thicken(1)
    rates = {"adapter": 1e-2, "lora": 1e-2, "layers": 1e-2}
    settings = {"steps": 2, "batch": 2, "accumulate": 1, "every": 2, "layers": 1, "rates": rates}
    assert script.run(tmp_path / "run", tiny, "1a", settings, made, 0, 0, late, print)["reached"] == 2
    used = [json.loads(line) for line in (tmp_path / "run" / "layers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["step"] for line in used] == [2] and 0 < used[0]["added"]  # how much the layers add by now
    first = thinker_data.batch([made[1](i) for i in thinker_train.picks(3, 2, 0, 0)], PAD)
    with torch.no_grad():
        assert used[0]["added"] == tiny.added(torch.as_tensor(first["codes"]), torch.as_tensor(first["audio"]))
    other, codes = model(1), torch.randint(thinker.CARD, (1, 9, 8))
    thinker.load_trainable(other, tmp_path / "run" / "model-000002.pt")  # as `hear` and `answer` load a model
    assert other.user_layers.leave.weight.any() and torch.equal(other.hear(codes), tiny.hear(codes))
    with pytest.raises(ValueError, match="is of the run"):  # other layers: another run
        script.run(tmp_path / "run", tiny, "1a", settings | {"layers": 2}, made, 0, 0, late, print)
