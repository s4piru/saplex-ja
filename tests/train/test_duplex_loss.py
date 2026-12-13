"""The examples and the loss of the stages with two channels on a tiny model (docs/spec/04-thinker-training.md,
"Loss (stage 3 onward)")."""

import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_thinker_train import END, HEAD, PAD, SPEC, TAIL, Tok, model, script, turn  # noqa: E402, F401

from saplex.model import thinker  # noqa: E402
from saplex.stream import IGNORE  # noqa: E402
from saplex.train import duplex_data, duplex_loss, thinker_data, thinker_loss, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
W = (0.0, 0.3, 1.5, 1.0, 1.5, 1.5)  # stage 3a: none, PAD, word piece, pause, SS, SE
LONG = [*TAIL, 6]  # a tail of three tokens: a target of one stream stands one position behind that of its frame


def record(index):
    """A record with one turn (`test_thinker_train.turn`) with the labels of a record at its forced frames: frame
    0 is (IGNORE, SS), and the EPAD behind the SE is no target."""
    one = turn(index)
    one["fed"][0], one["label"][0] = SPEC.ss, IGNORE
    one["label"][one["label"].index(SPEC.epad)] = IGNORE
    return one


def pair(indices):
    """The batch of the two channels for the records `indices`, and the batch that a reference of stage 2 reads."""
    ours = thinker_data.batch([duplex_data.two_channel(record(i), HEAD, SPEC) for i in indices], PAD)
    theirs = thinker_data.batch([duplex_data.one_stream(record(i), HEAD, LONG, SPEC, END) for i in indices], PAD)
    return ours, theirs


def state_of(tiny):
    return {key: value.detach().clone() for key, value in thinker.trainable_state(tiny).items()}


def terms(tiny, state, ours, theirs):
    """The sums of a micro-batch with the reference `state` reading one stream, as stage 3a has them."""
    at, there = duplex_data.word_index(ours, theirs)
    keep = duplex_loss.kept(tiny)
    wanted = duplex_loss.reference_logp(tiny, state, theirs, there, thinker_loss.inputs, keep)
    label, cls, scale = (torch.as_tensor(ours[name]) for name in ("targets", "cls", "scale"))
    hidden = tiny(duplex_loss.inputs(tiny, ours))
    return duplex_loss.loss_terms(hidden, label, cls, tiny.logits, wanted, at, torch.tensor(W), keep, scale)


def test_a_frame_of_two_channels_reads_the_users_audio_and_the_token_fed_before_it():
    one, example = record(3), duplex_data.two_channel(record(3), HEAD, SPEC)
    frames = len(one["fed"])
    assert example["ids"].tolist() == [*HEAD, SPEC.ss, *one["fed"][:-1]]
    assert example["audio"].tolist() == [False] * len(HEAD) + [True] * frames
    assert not example["codes"][: len(HEAD)].any() and (example["codes"][len(HEAD) :] == one["user_codes"]).all()
    assert example["targets"].tolist() == [IGNORE] * len(HEAD) + one["label"]
    kinds = {IGNORE: 0, SPEC.pad: 1, SPEC.ss: 4, SPEC.se: 5} | dict.fromkeys(SPEC.pause, 3)
    assert example["cls"].tolist() == [0] * len(HEAD) + [kinds.get(token, 2) for token in one["label"]]

    tiny = model()
    with torch.no_grad():
        tiny.proj.weight.mul_(2)  # not [I, I]: the frames go through `proj`, the head does not
        read = duplex_loss.inputs(tiny, thinker_data.batch([example], PAD))[0]
        tokens, heard = tiny.embed(torch.as_tensor(example["ids"])), tiny.hear(torch.as_tensor(example["codes"]))
    assert torch.allclose(read[: len(HEAD)], tokens[: len(HEAD)])
    assert torch.allclose(read[len(HEAD) :], 2 * (heard + tokens)[len(HEAD) :], atol=1e-5)


def test_the_word_pieces_are_matched_by_dialogue_and_running_index_and_a_mismatch_raises():
    ours, theirs = pair(range(4))
    assert ours["cls"].shape == ours["targets"].shape and theirs["cls"].shape == theirs["targets"].shape
    at, there = duplex_data.word_index(ours, theirs)
    pieces = [[t for t in record(i)["label"] if 0 <= t < SPEC.pad] for i in range(4)]
    assert at[:, 0].tolist() == there[:, 0].tolist() == [i for i, row in enumerate(pieces) for _ in row]
    assert ours["targets"][at[:, 0], at[:, 1]].tolist() == sum(pieces, [])
    assert theirs["targets"][there[:, 0], there[:, 1]].tolist() == sum(pieces, [])
    assert (at[:, 1] + 1 == there[:, 1]).all()  # the layouts differ: the same piece stands at another position
    assert END not in theirs["targets"][there[:, 0], there[:, 1]]  # the end of the turn is no word piece

    other = {name: np.array(value) for name, value in theirs.items()}
    row, position = there[2]
    other["targets"][row, position] += 1
    with pytest.raises(ValueError, match="word pieces of the reference"):
        duplex_data.word_index(ours, other)
    with pytest.raises(ValueError, match="word pieces of the reference"):  # another order of the dialogues
        duplex_data.word_index(ours, pair([1, 0, 2, 3])[1])
    with pytest.raises(ValueError, match="word pieces of the reference"):
        duplex_data.word_index(ours, pair(range(3))[1])


def test_the_terms_are_the_weighted_cross_entropy_and_the_kl_projected_at_the_needed_positions_alone():
    torch.manual_seed(0)
    hidden, size, keep = torch.randn(2, 5, 4), 12, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    head = torch.nn.Linear(4, size)
    label = torch.tensor([[IGNORE, 8, 3, 9, 10], [IGNORE, 8, 8, 11, 5]])
    cls = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 1, 5, 2]])
    index = np.array([[0, 2], [1, 4]])
    wanted = torch.log_softmax(torch.randn(2, 8), -1)
    seen = []

    def lm_head(states):
        seen.append(tuple(states.shape))
        return head(states)

    ones = torch.ones(2, 5)
    ce, weights, kl, count = duplex_loss.loss_terms(
        hidden, label, cls, lm_head, wanted, index, torch.tensor(W), keep, ones
    )
    assert seen == [(8, 4), (2, 4)]  # the positions with a target, then the word pieces: never [B, T, vocabulary]
    logp = torch.log_softmax(head(hidden), -1)
    by_hand = sum(W[cls[b, t]] * -logp[b, t, label[b, t]] for b in range(2) for t in range(1, 5))
    assert torch.allclose(ce, by_hand) and weights.item() == pytest.approx(0.3 * 3 + 1.5 * 4 + 1.0) and count == 2
    student = torch.log_softmax(head(hidden)[[0, 1], [2, 4]][:, :8], -1)  # normalized again over the kept ids
    assert torch.allclose(kl, (wanted.exp() * (wanted - student)).sum()) and kl.item() > 0


def test_a_batch_of_pad_alone_has_a_kl_of_zero_and_a_finite_loss():
    tiny = model()
    silence = {"fed": [SPEC.ss] + [SPEC.pad] * 7, "label": [IGNORE] + [SPEC.pad] * 7}
    silence |= {"user_codes": np.zeros((8, 8), np.int64)}
    batch = thinker_data.batch([duplex_data.two_channel(silence, HEAD, SPEC)] * 2, PAD)
    at, there = duplex_data.word_index(batch, batch)
    assert at.shape == there.shape == (0, 2)
    keep = duplex_loss.kept(tiny)
    wanted = duplex_loss.reference_logp(tiny, state_of(tiny), batch, there, duplex_loss.inputs, keep)
    assert wanted.shape == (0, 64 - 17)
    label, cls, scale = (torch.as_tensor(batch[name]) for name in ("targets", "cls", "scale"))
    hidden = tiny(duplex_loss.inputs(tiny, batch))
    ce, weights, kl, count = duplex_loss.loss_terms(
        hidden, label, cls, tiny.logits, wanted, at, torch.tensor(W), keep, scale
    )
    assert (kl.item(), count) == (0.0, 0) and torch.isfinite(ce) and weights.item() == pytest.approx(14 * 0.3)
    value = duplex_loss.window([batch], lambda one: (ce, weights, kl, count), W, 0.8)
    assert value == pytest.approx(ce.item() / (14 * 0.3)) and np.isfinite(value)


def test_a_window_without_a_target_makes_no_update():
    tiny = model()
    batch = thinker_data.batch([duplex_data.two_channel(record(0), HEAD, SPEC)], PAD)
    batch["targets"][:], batch["cls"][:] = IGNORE, 0

    def never(one):
        raise AssertionError("no micro-batch is read")

    assert duplex_loss.window([batch, batch], never, W, 0.8) is None
    assert all(parameter.grad is None for parameter in tiny.parameters())


def test_a_window_divides_by_the_weights_and_the_word_pieces_of_all_its_micro_batches():
    tiny, reference = model(), state_of(model(1))
    named = thinker.set_stage(tiny, "3a")
    batches = [pair(range(0, 3)), pair(range(3, 5))]
    parts = [terms(tiny, reference, *one) for one in batches]
    weights, words = sum(part[1].item() for part in parts), sum(part[3] for part in parts)
    assert words == sum(int((ours["cls"] == 2).sum()) for ours, _ in batches) and parts[0][1] != parts[1][1]
    by_hand = sum(part[0].item() / weights + 0.8 * part[2].item() / words for part in parts)

    lookup = {id(ours): theirs for ours, theirs in batches}
    value = duplex_loss.window(
        [ours for ours, _ in batches], lambda one: terms(tiny, reference, one, lookup[id(one)]), W, 0.8
    )
    assert value == pytest.approx(by_hand, rel=1e-5)
    # Stage 3a: LoRA and all 17 rows have a gradient, `proj` and the audio adapter have none.
    assert tiny.proj.weight.grad is None and tiny.user_in_proj.weight.grad is None
    assert all(parameter.grad is not None for parameter in named.values())
    assert tiny.pout.grad[15:].abs().sum() > 0 and tiny.pin.grad[16].abs().sum() > 0


def test_the_reference_reads_with_its_own_parts_in_evaluation_mode_and_leaves_the_model_as_it_was():
    tiny, other = model(), state_of(model(1))
    with torch.no_grad():
        for name, parameter in tiny.named_parameters():  # a LoRA that does something
            if name.endswith("B.weight"):
                parameter.normal_(std=0.5)
    mine = state_of(tiny)
    ours, theirs = pair(range(3))
    at, there = duplex_data.word_index(ours, theirs)
    keep = duplex_loss.kept(tiny)
    assert keep.tolist() == [*range(40), *range(57, 64)]

    own = duplex_loss.reference_logp(tiny, mine, ours, at, duplex_loss.inputs, keep)
    assert own.shape == (len(at), 47) and torch.allclose(own.exp().sum(-1), torch.ones(len(at)), atol=1e-5)
    assert torch.equal(own, duplex_loss.reference_logp(tiny, mine, ours, at, duplex_loss.inputs, keep))  # no dropout
    assert not own.requires_grad and tiny.training
    assert all(torch.equal(value, mine[key]) for key, value in thinker.trainable_state(tiny).items())

    theirs_logp = duplex_loss.reference_logp(tiny, other, theirs, there, thinker_loss.inputs, keep)
    assert theirs_logp.shape == own.shape and not torch.allclose(theirs_logp, own)
    assert all(torch.equal(value, mine[key]) for key, value in thinker.trainable_state(tiny).items())
    with duplex_loss.as_reference(tiny, other), torch.no_grad():
        assert not tiny.training
        inside = torch.log_softmax(tiny.logits(tiny(thinker_loss.inputs(tiny, theirs)))[:, :, keep], -1)
    assert torch.allclose(inside[there[:, 0], there[:, 1]], theirs_logp, atol=1e-5)

    # A student that is its own reference in the same layout has no KL when it draws no dropout.
    tiny.eval()
    label, cls, scale = (torch.as_tensor(ours[name]) for name in ("targets", "cls", "scale"))
    hidden = tiny(duplex_loss.inputs(tiny, ours))
    kl = duplex_loss.loss_terms(hidden, label, cls, tiny.logits, own, at, torch.tensor(W), keep, scale)[2]
    assert abs(kl.item()) < 1e-4


def test_the_parts_come_back_when_the_reference_pass_fails():
    tiny = model()
    mine, other = state_of(tiny), state_of(model(1))
    with pytest.raises(RuntimeError, match="stopped"), duplex_loss.as_reference(tiny, other):
        assert torch.equal(tiny.pin, other["pin"]) and not torch.equal(tiny.pin, mine["pin"])
        raise RuntimeError("stopped")
    assert tiny.training and all(torch.equal(value, mine[key]) for key, value in thinker.trainable_state(tiny).items())


def test_the_script_trains_stage_3a_against_the_model_it_starts_from(script, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")  # for `Tok`: the system turn is the tokens 1 and 2
    records, tiny = [record(index) for index in range(40)], model()
    start = state_of(tiny)
    settings = {"steps": 40, "batch": 8, "accumulate": 1, "rates": {"lora": 1e-2, "rows": 3e-2}}
    settings |= {"weights": list(W), "beta": 0.8}
    lines, made, update = script.staged("3a", records, None, Tok(), "persona", settings, start)
    one = made(3)
    assert one["ids"][:3].tolist() == [1, 2, SPEC.ss] and one["targets"][2:].tolist() == record(3)["label"]
    assert one["reference"]["ids"][:3].tolist() == HEAD and one["reference"]["targets"][-1] == END

    before = script.timed(tiny, made, 32, 8, read=script.reader("3a"))
    result = script.run(tmp_path, tiny, "3a", settings, (lines, made, update), 32, 0, time.time() + 600, lambda: None)
    assert result["reached"] == 40 and result["se"]["count"] == result["ss"]["count"] == 32
    assert result["pad"]["count"] > 0 and result["piece"]["count"] > 0 and result["pause"]["count"] > 0
    # The rows of SS and SE train from 3a on: a model that starts with one row for all control tokens finds them.
    assert before["se"]["exact"] + before["ss"]["exact"] < 8 and result["se"]["exact"] + result["ss"]["exact"] > 32
    assert result["pad"]["exact"] > before["pad"]["exact"] and result["log"]["step"] == 40
    now = thinker.trainable_state(tiny)
    assert torch.equal(now["proj.weight"], start["proj.weight"])  # frozen at [I, I], and so is the ear
    assert torch.equal(now["user_in_proj.weight"], start["user_in_proj.weight"])
    assert not torch.equal(now["pin"][15:], start["pin"][15:]) and not torch.equal(now["pout"], start["pout"])


def test_the_script_trains_stage_3b_on_cut_dialogues_with_the_ear_and_proj(script, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records, tiny = [record(index) for index in range(40)], model()
    start = state_of(tiny)
    rates = {"lora": 1e-2, "rows": 3e-2, "proj": 1e-3, "adapter": 1e-3}
    settings = {"steps": 40, "batch": 4, "accumulate": 2, "rates": rates, "warm": 0.03}
    settings |= {"weights": list(W), "beta": 0.4, "frames": 12}
    lines, made, update = script.staged("3b", records, None, Tok(), "persona", settings, start)
    one, whole = made(3), duplex_data.two_channel(record(3), [1, 2], SPEC)
    assert len(whole["ids"]) > 14 and {name: len(value) for name, value in one.items() if name != "reference"} == (
        dict.fromkeys(("ids", "codes", "audio", "targets", "cls", "scale"), 14)  # the persona and 12 frames
    )
    assert one["ids"].tolist() == whole["ids"][:14].tolist() and one["reference"]["ids"] is one["ids"]

    events = thinker_train.accuracies(tiny, [thinker_data.batch([made(3)], PAD)], SPEC, script.reader("3b"))["events"]
    gold = [at for at, target in enumerate(one["targets"].tolist()) if target == SPEC.se]
    assert events[0]["se"][0] == gold and len(gold) == 1 and events[0]["ss"][0] == []  # the SS is behind the cut

    before = script.timed(tiny, made, 32, 8, read=script.reader("3b"))
    result = script.run(tmp_path, tiny, "3b", settings, (lines, made, update), 32, 0, time.time() + 600, lambda: None)
    assert result["reached"] == 40 and result["f1"]["se"]["gold"] == result["se"]["count"] == 32
    assert before["f1"]["se"]["matched"] < 8 and result["f1"]["se"]["f1"] > 0.9
    now = thinker.trainable_state(tiny)  # from 3b on `proj` and the ear train too
    assert not torch.equal(now["proj.weight"], start["proj.weight"])
    assert not torch.equal(now["user_in_proj.weight"], start["user_in_proj.weight"])


def test_a_pad_inside_a_users_pause_weighs_held_and_the_default_leaves_the_loss_bit_for_bit(script, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    plain, seen = duplex_loss.window, []
    monkeypatch.setattr(duplex_loss, "window", lambda *args: seen.append(args[2]) or plain(*args))

    def paused(index, pause):
        """`record(index)` as composed before (no pause) or again with its PAD before the SE inside a pause."""
        one, se = record(index), record(index)["fed"].index(SPEC.se)
        one["meta"].events = [{"type": "user_turn", "start_f": 0, "end_f": se, "pause": [[0, se + 2]] if pause else []}]
        return one

    def update(records, more):
        tiny = model()
        settings = {"weights": list(W), "beta": 0.4, "frames": 64} | more
        _, made, update = script.staged("3b", records, None, Tok(), "persona", settings, state_of(model(1)))
        window = [thinker_data.batch([made(0), made(1)], PAD), thinker_data.batch([made(2), made(3)], PAD)]
        value = update(tiny, window)
        return value, {name: one.grad for name, one in tiny.named_parameters() if one.grad is not None}, window

    before, after = [paused(i, False) for i in range(4)], [paused(i, True) for i in range(4)]
    value, grads, _ = update(before, {})  # today's trainer on the records as they were
    for records, more in ((before, {"held": 0.3}), (after, {"held": 0.3}), (after, {})):
        again, same, _ = update(records, more)
        assert again == value and same.keys() == grads.keys() and all(torch.equal(same[k], grads[k]) for k in grads)
    assert seen[0] == list(W) and seen[2] == [*W, 0.0, 0.0, 0.3]
    _, _, window = update(after, {"held": 1.0})
    for batch, records in zip(window, (after[:2], after[2:]), strict=True):
        rated, cls = np.asarray(seen[-1])[batch["cls"]], batch["cls"]
        for row, one in enumerate(records):
            se = one["fed"].index(SPEC.se)  # the pause covers frame 0, the SE and the EPAD too: PAD alone is marked
            assert (cls[row] == duplex_data.HELD).sum() == one["label"][: se + 2].count(SPEC.pad)
        assert (rated[cls == duplex_data.HELD] == 1.0).all() and (rated[cls == 1] == 0.3).all() and (cls == 1).any()
    assert value != update(after, {"held": 1.0})[0]


def test_quiet_outside_keeps_the_question_and_takes_the_silence_of_the_agents_channel():
    one = record(2)
    frames, se = len(one["fed"]), one["fed"].index(SPEC.se)
    events = [{"type": "user_turn", "start_f": 1, "end_f": se - 1}, {"type": "agent_turn", "se_f": se}]
    one["meta"].events = events
    one["agent_codes"] = np.arange(frames * 8).reshape(frames, 8) + 5000  # no code of the user's channel
    codes = duplex_data.quiet_outside(one)["user_codes"]
    assert (codes[1 : se - 1] == one["user_codes"][1 : se - 1]).all() and (codes[:1] == one["agent_codes"][:1]).all()
    after = codes[se - 1 :]
    assert (after == np.resize(one["agent_codes"][:se], (len(after), 8))).all() and len(after) > se  # used again
    assert (one["user_codes"] < 5000).all()  # the record is not changed
