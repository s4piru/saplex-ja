"""The stage of the head LoRA on a tiny model (docs/spec/04-thinker-training.md, "The head LoRA"): the positions
of text of a head record in what the thinker reads, where the KL from the pack is taken, and the stage itself."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ("datagen", "model")]
import test_head_record as fixture  # noqa: E402
import test_thinker  # noqa: E402
from test_thinker_train import Tok, script  # noqa: E402, F401

from saplex.datagen.head import with_scripts  # noqa: E402
from saplex.model import thinker  # noqa: E402
from saplex.serve.engines.script import CONFIRMED, DELEGATE, SCRIPT  # noqa: E402
from saplex.stream import IGNORE  # noqa: E402
from saplex.train import duplex_data, duplex_loss, loop, thinker_data, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
SPEC = fixture.SPEC
HEAD, PAD = [1, 2], 0
W = [0.0, 0.3, 1.0, 1.0, 1.5, 1.5, 1.5]  # of `configs/stages/head.toml`: the seventh weighs the token that delegates
PLAIN = ([IGNORE, SPEC.pad, SPEC.se, IGNORE, 21, 22, SPEC.ss, SPEC.pad], [SPEC.ss, SPEC.pad, SPEC.se, SPEC.epad])


def record(index):
    """A head record with the user's codes drawn with `index`: every third one is a turn that the mouth handles
    by itself, the others are the record of `test_head_record`, which delegates twice."""
    if index % 3 == 2:
        made = with_scripts(fixture.record(PLAIN[0], [*PLAIN[1], 21, 22, SPEC.ss, SPEC.pad]), [])
    else:
        made = with_scripts(fixture.record(), [fixture.WHOLE, fixture.CUT])
    codes = np.random.default_rng(index).integers(thinker.CARD, size=(made["meta"].frames, 8))
    return made | {"user_codes": codes}


def example(index):
    return duplex_data.scripted(duplex_data.two_channel(record(index), HEAD, SPEC), record(index)["script"], len(HEAD))


def model(seed=0):
    """The tiny thinker with the ids of the real one, whose tokens a head record has. Its output layer has a
    row for the ordinary tokens of the records alone, so that a few updates can tell them apart."""
    torch.manual_seed(seed)
    lm = test_thinker.LM()
    size, used = SPEC.se + 1, [*HEAD, 21, 22, 31, 32, 33, 34, 41, 42, DELEGATE, SCRIPT, CONFIRMED]
    lm.model.embed_tokens, lm.lm_head = torch.nn.Embedding(size, test_thinker.HIDDEN), torch.nn.Linear(16, size, False)
    with torch.no_grad():
        rows = lm.lm_head.weight[used].clone()
        lm.lm_head.weight.zero_()
        lm.lm_head.weight[used] = rows
    return thinker.Thinker(lm, range(SPEC.pad, size))


def state_of(tiny):
    return {key: value.detach().clone() for key, value in thinker.trainable_state(tiny).items()}


def test_a_position_of_text_stands_before_its_frame_with_no_audio_and_no_target():
    one, plain = record(0), duplex_data.two_channel(record(0), HEAD, SPEC)
    made, frames = example(0), len(one["fed"])
    rows = one["script"].tolist()
    assert len(made["ids"]) == len(plain["ids"]) + len(rows) == len(HEAD) + frames + 9
    texts = np.flatnonzero(~made["audio"][len(HEAD) :]) + len(HEAD)
    assert made["ids"][texts].tolist() == [SCRIPT, 31, 32, 33, 34, CONFIRMED, SCRIPT, 41, 42]
    assert (made["targets"][texts] == IGNORE).all() and not made["cls"][texts].any() and not made["codes"][texts].any()
    # The k-th position of text stands before the frame of its row: k positions of text and the head are before it.
    assert texts.tolist() == [len(HEAD) + frame + k for k, (frame, _) in enumerate(rows)]
    # The frames are those of the record, in their order: each reads its codes and the token fed before it.
    heard = made["audio"]
    assert int(heard.sum()) == frames and (made["codes"][heard] == one["user_codes"]).all()
    assert made["ids"][heard].tolist() == [SPEC.ss, *one["fed"][:-1]]
    assert made["targets"][heard].tolist() == one["label"] and made["cls"][heard].tolist() == one["cls"]
    assert made["cls"][heard].tolist().count(duplex_data.DELEGATE) == 2
    for name in plain:  # a record without a script is the example of stage 4b
        assert np.array_equal(duplex_data.scripted(plain, (), len(HEAD))[name], plain[name])
    for wrong in ([[0, SCRIPT]], [[frames, SCRIPT]], [[8, SCRIPT], [8, 31]], [[9, SCRIPT], [8, 31]]):
        with pytest.raises(ValueError, match="not rising frames of the example from 1"):
            duplex_data.scripted(plain, wrong, len(HEAD))


def test_the_decoder_reads_the_row_of_a_token_of_the_script_alone_and_nothing_before_it_changes():
    tiny = model().eval()
    made, plain = example(0), duplex_data.two_channel(record(0), HEAD, SPEC)
    with torch.no_grad():
        read = duplex_loss.inputs(tiny, thinker_data.batch([made], PAD))[0]
        bare = duplex_loss.inputs(tiny, thinker_data.batch([plain], PAD))[0]
        texts, heard = torch.as_tensor(~made["audio"]), torch.as_tensor(made["audio"])
        assert torch.equal(read[texts], tiny.embed(torch.as_tensor(made["ids"]))[texts].float())  # no frame of audio
        assert torch.equal(read[heard], bare[len(HEAD) :])  # a frame reads what it reads without the script
        ours, theirs = tiny(read[None])[0], tiny(bare[None])[0]
    first = int(np.flatnonzero(~made["audio"][len(HEAD) :])[0]) + len(HEAD)  # the first position of text
    assert torch.allclose(ours[:first], theirs[:first], atol=1e-6)  # causal: the frames before it are the same
    assert not torch.allclose(ours[first + 1], theirs[first], atol=1e-4)  # the frame behind it has read it
    # A cut keeps the positions before it, of text or of audio, and the wave of the frames kept.
    wave = np.arange(thinker_data.STEP * int(made["audio"].sum()), dtype=np.float32)
    cut = duplex_data.cropped(made | {"wave": wave}, len(HEAD) + 12)
    assert cut["ids"].tolist() == made["ids"][:14].tolist() and int((~cut["audio"]).sum()) == len(HEAD) + 3
    assert len(cut["wave"]) == thinker_data.STEP * 9


def test_the_kl_is_taken_at_the_targets_before_the_mouth_delegates_first():
    made = example(0)
    calm = duplex_data.calm(made)
    first = int(np.flatnonzero(made["targets"] == DELEGATE)[0])
    assert calm[:first].tolist() == (made["cls"][:first] > 0).tolist() and not calm[first:].any()
    assert int(calm.sum()) == 3  # PAD, PAD and SE: the forced frames have no target
    alone = example(2)  # the mouth answers by itself: the pack is the reference at every target
    assert duplex_data.calm(alone).tolist() == (alone["cls"] > 0).tolist() and int(duplex_data.calm(alone).sum()) == 6
    cut = duplex_data.cropped(made, first)  # a cut before the mouth delegates
    assert duplex_data.calm(cut).tolist() == calm[:first].tolist()
    batch = thinker_data.batch([made | {"kl": calm}, alone | {"kl": duplex_data.calm(alone)}], PAD)
    assert (
        batch["kl"].dtype == bool
        and batch["kl"].sum(1).tolist() == [3, 6]
        and not batch["kl"][1, len(alone["ids"]) :].any()
    )
    assert [one["kl"].shape for one in thinker_data.split(batch)] == [(1, len(made["ids"]))] * 2


def test_the_update_of_the_head_lora_is_eq_9_with_the_kl_over_every_id_at_those_positions():
    tiny, start = model(), state_of(model())
    named = thinker.set_stage(tiny, "head")
    assert all(thinker.is_lora(name) for name in named)  # the LoRA alone
    with torch.no_grad():
        for name, parameter in named.items():
            if name.endswith("B.weight"):
                parameter.normal_(std=0.05)  # a LoRA that has moved away from the pack
    tiny.eval()  # without the dropout of LoRA: the value by hand is of the same pass
    examples = [example(index) for index in range(3)]
    window = [
        thinker_data.batch([one | {"kl": duplex_data.calm(one)} for one in part], PAD)
        for part in (examples[:2], examples[2:])
    ]
    update = thinker_train.two_channels(start, W, 0.7, PAD, duplex_loss.inputs, whole=[])
    value = update(tiny, window)
    ce = weights = kl = count = 0
    for batch in window:
        targets, cls = torch.as_tensor(batch["targets"]), torch.as_tensor(batch["cls"])
        with torch.no_grad():
            logp = torch.log_softmax(tiny.logits(tiny(duplex_loss.inputs(tiny, batch))).float(), -1)
            with duplex_loss.as_reference(tiny, start):
                wanted = torch.log_softmax(tiny.logits(tiny(duplex_loss.inputs(tiny, batch))).float(), -1)
        at = cls > 0
        rated = torch.tensor(W)[cls[at]]
        ce += float((rated * -logp[at].gather(1, targets[at][:, None])[:, 0]).sum())
        weights += float(rated.sum())
        calm = torch.as_tensor(batch["kl"])
        kl += float((wanted[calm].exp() * (wanted[calm] - logp[calm])).sum())  # over the control tokens too
        count += int(calm.sum())
    assert count == 3 + 3 + 6 and kl > 0
    assert value == pytest.approx(ce / weights + 0.7 * kl / count, rel=1e-4)
    # The parts of the two micro-batches, for the log: the targets by kind, a word piece behind a delegation apart.
    first, second = update.parts
    assert first["targets"][6] == 4 and first["targets"][2] == 0 and first["targets"][duplex_loss.READ] == 14
    assert second["targets"] == [0, 2, 2, 0, 1, 1, 0, 0] and (first["calm"], second["calm"]) == (6, 6)
    rated = [*W, W[2]]  # a word piece that is read weighs what any word piece does
    assert sum(w * (a + b) for w, a, b in zip(rated, first["nll"], second["nll"], strict=True)) == pytest.approx(
        ce, rel=1e-4
    )
    assert first["kl"] + second["kl"] == pytest.approx(kl, rel=1e-4)
    held = dict(tiny.named_parameters())
    assert all((held[name].grad is not None) == (name in named) for name in held)  # nothing but the LoRA trains
    # Without a position of the KL in the window the update is the cross-entropy alone.
    late = [{name: value[:1, 9:] for name, value in window[0].items()}]
    assert not late[0]["kl"].any() and update(tiny, late) is not None
    late[0]["kl"][0, 10] = True  # a position behind the first delegation: not where the pack is the reference
    with pytest.raises(ValueError, match="the positions of the KL are not the first targets of their rows"):
        update(tiny, late)


def test_the_script_trains_the_head_lora_alone_from_its_pack_and_learns_to_delegate(script, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")  # for `Tok`: the system turn is the tokens 1 and 2
    records, tiny = [record(index) for index in range(12)], model()
    start = state_of(tiny)
    settings = {"steps": 60, "batch": 4, "accumulate": 2, "rates": {"lora": 2e-2}, "warm": 0.03}
    settings |= {"weights": W, "beta": 0.1, "frames": 30}
    lines, made, update = script.staged("head", records, None, Tok(), "persona", settings, start)
    one = made(0)
    assert "reference" not in one and one["ids"].tolist() == example(0)["ids"][:32].tolist()  # 30 positions kept
    assert one["kl"].tolist() == duplex_data.calm(one).tolist() and len(one["kl"]) == 32
    assert int((~one["audio"][2:]).sum()) == 8  # the positions of text count: 22 frames and 8 of them
    assert made(2)["kl"].sum() == 6 and len(made(2)["ids"]) == 10  # no script: the record of stage 4b

    before = script.timed(tiny, made, 12, 4, read=script.reader("head"))
    assert before["delegate"] == {"count": 16, "exact": 0, "false": 0}
    result = script.run(tmp_path, tiny, "head", settings, (lines, made, update), 12, 0, time.time() + 600, lambda: None)
    assert result["reached"] == 60 and result["delegate"]["count"] == 16
    parts = [json.loads(line) for line in (tmp_path / "parts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(parts) == 60 and set(parts[0]) == {"loss", "kl", "pad", "piece", "pause", "ss", "se", "delegate", "read"}
    assert parts[0]["kl"][0] == pytest.approx(0.0, abs=1e-5) and parts[-1]["kl"][0] > 0  # it starts as its pack
    assert parts[-1]["delegate"][0] < 0.5 * parts[0]["delegate"][0] and parts[-1]["read"][0] < parts[0]["read"][0]
    assert all(one["delegate"][1] + one["read"][1] + one["piece"][1] > 0 for one in parts)
    assert result["delegate"]["exact"] >= 12 and result["piece"]["exact"] > before["piece"]["exact"] + 30
    now = thinker.trainable_state(tiny)
    lora = [key for key in now if key.startswith("lora.")]
    assert lora and all(torch.equal(now[key], start[key]) for key in now if key not in lora)  # the pack is as it was
    assert any(not torch.equal(now[key], start[key]) for key in lora)
    # The longest micro-batch: the most positions behind the cut, and of those the fewest of text.
    long = with_scripts(fixture.record([*fixture.LABEL, SPEC.pad], [*fixture.FED, SPEC.pad]), [fixture.WHOLE])
    order = script.longest("head", [records[2], records[0], long], 30)
    assert order == [2, 1, 0] and script.longest("head", [records[2], records[0], long], 40) == [1, 2, 0]


def test_a_head_run_that_is_taken_up_has_one_line_of_parts_for_every_update(script, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records, tiny, clock, calls = [record(index) for index in range(12)], model(), [0.0], []
    monkeypatch.setattr(loop, "time", SimpleNamespace(time=lambda: clock[0]))
    settings = {"steps": 12, "batch": 4, "accumulate": 2, "rates": {"lora": 2e-2}, "warm": 0.03, "every": 4}
    settings |= {"weights": W, "beta": 0.1, "frames": 30}
    lines, made, update = script.staged("head", records, None, Tok(), "persona", settings, state_of(tiny))

    def halted(model, window):  # the 7th update ends with its container, behind the 10th the deadline has passed
        calls.append(None)
        if len(calls) == 7:
            raise RuntimeError("the container is gone")
        clock[0] = 2.0 if len(calls) == 10 else clock[0]
        return update(model, window)

    halted.parts = update.parts

    def run():
        clock[0] = 0.0
        return script.run(tmp_path, tiny, "head", settings, (lines, made, halted), 12, 0, 1.0, lambda: None)["reached"]

    def parts():
        return [json.loads(line)["loss"] for line in (tmp_path / "parts.jsonl").read_text("utf-8").splitlines()]

    with pytest.raises(RuntimeError, match="the container is gone"):
        run()
    assert len(parts()) == 4  # the updates 5 and 6 are in no checkpoint: the next run makes them again
    assert run() == 7 and len(parts()) == 7  # from the checkpoint of step 4 to the one of the deadline
    assert run() == 12 and len(parts()) == 12
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [one["step"] for one in log] == [4, 7, 8, 12]  # and a line of the parts is the update of its number
    for first, one in zip([0, 4, 7, 8], log, strict=True):
        assert one["loss"] == pytest.approx(sum(parts()[first : one["step"]]) / (one["step"] - first))


def test_the_job_tries_the_longest_micro_batch_first_and_says_that_its_lora_is_provisional(
    script,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    records, tiny, tried = [record(index) for index in range(6)], model(), []
    start = state_of(tiny)
    monkeypatch.setattr(script, "loaded", lambda stand_in, start: (tiny, Tok(), None))
    monkeypatch.setattr(script, "dialogues", lambda folders, split: records)
    monkeypatch.setattr(script, "fits", lambda model, stage, made, worst, stream: tried.append((stage, worst)) or 7)
    monkeypatch.setattr(script.runs, "commit", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "a GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    settings = {"steps": 2, "batch": 2, "accumulate": 1, "rates": {"lora": 1e-2}, "warm": 0.03}
    settings |= {"weights": W, "beta": 1.0, "frames": 30, "provisional": True}
    given = ("run", time.time() + 600, "head", settings, "M7-D2/a,M4-02/a", "M4-03/run/model.pt", "persona", 0, 0, "")
    result = script.train_job.local(*given)
    # The examples are cut behind 30 positions: the longest are the records that delegate, in their order.
    assert tried == [("head", [0, 1])] and result["worst"] == 7 and result["reached"] == 2
    assert result["provisional"] is True and result["stage"] == "head" and result["start"] == "M4-03/run/model.pt"
    saved = torch.load(tmp_path / script.TASK / "run" / "model.pt")
    dense = [key for key in saved if not key.startswith("lora.")]
    assert {"pin", "pout", "proj.weight"} <= set(dense) and all(torch.equal(saved[key], start[key]) for key in dense)
    assert any(not torch.equal(saved[key], start[key]) for key in saved if key.startswith("lora."))
    assert json.loads((tmp_path / script.TASK / "run" / "result.json").read_text(encoding="utf-8"))["provisional"]
