"""The word-loss weight of an agent turn of the real conversations (docs/spec/03-data-pipeline.md, "Real
conversations"; docs/spec/04-thinker-training.md, "Loss (stage 3 onward)"): the word pieces of a turn weighted down
weigh less in the cross-entropy on every path that the frames take, and a record without a weight trains as before,
to the bit."""

import copy
import functools
import platform
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_duplex_loss import state_of  # noqa: E402
from test_thinker_train import PAD, SETTINGS, SPEC, Tok, model, script, turn  # noqa: E402, F401
from torch.nn.functional import cross_entropy, log_softmax  # noqa: E402

from saplex.datagen import basis  # noqa: E402
from saplex.model import thinker  # noqa: E402
from saplex.stream import IGNORE  # noqa: E402
from saplex.train import duplex_data, duplex_loss, thinker_data  # noqa: E402

pytestmark = pytest.mark.torch
WEIGHTS = [0.0, 0.3, 1.0, 1.0, 1.5, 1.5]  # the class weights of stage 4b (`configs/stages/4b.toml`), `held` 0.3
PATHS = {  # the stage, its settings beside the weights, and whether the window is split as `spared` splits it
    "crop": ("4b", {"frames": 40}, False),
    "gaps": ("3b", {"frames": 4096, "gaps": 1.0, "gap_s": [2.0, 2.0]}, False),
    "padding": ("4b", {"frames": 4096}, False),
    "split": ("4b", {"frames": 4096}, True),
}
BEFORE = {  # `updated` of records without a weight on main before the weight (d334cf0), seeds 0 to 2, on arm64
    "crop": [4.178588151931763, 4.171467542648315, 4.173932075500488],
    "gaps": [4.1871254444122314, 4.187375426292419, 4.1778013706207275],
    "padding": [4.187695741653442, 4.188181757926941, 4.1781299114227295],
    "split": [4.1876954436302185, 4.188181698322296, 4.178129434585571],
}
HEAD = 2  # the positions of the persona before the first frame (`Tok` reads "1\n2")


def conversation(index, weighted=True):
    """A record laid out as a real conversation (`saplex.datagen.basis.lay`), drawn with `index`: a turn of the user
    (frames 1 to 5), a short turn of the agent of 2 tokens, a second turn of the user (30 to 36), a long turn of the
    agent of 20, 16 or 12 tokens; with `weighted`, each agent event has its word-loss weight (`basis.weight`).
    A long gap of 2 s puts 7 frames at frame 24, between the first SS and the user's second turn."""
    rng = np.random.default_rng(index)
    fed, label, events = [SPEC.ss], [IGNORE], []
    for begin, size in ((1, 2), (30, 20 - 4 * (index % 3))):
        rest = begin + 6 - len(fed) if begin > 1 else 4
        fed, label = fed + [SPEC.pad] * rest, label + [SPEC.pad] * rest
        events.append({"type": "user_turn", "start_f": begin, "end_f": len(fed), "pause": []})
        se = len(fed)
        fed, label = fed + [SPEC.se, SPEC.epad], label + [SPEC.se, IGNORE]
        for piece in rng.integers(10, 16, size=size).tolist():
            fed, label = fed + [piece, SPEC.pad], label + [piece, SPEC.pause[0]]
        weight = {"weight": basis.weight(size)} if weighted else {}
        events.append({"type": "agent_turn", "se_f": se, "ss_f": len(fed)} | weight)
        fed, label = fed + [SPEC.ss], label + [SPEC.ss]
    fed, label = fed + [SPEC.pad] * 3, label + [SPEC.pad] * 3
    meta = SimpleNamespace(id=f"c{index}", frames=len(fed), events=events)
    return {"meta": meta, "fed": fed, "label": label, "user_codes": rng.integers(thinker.CARD, size=(len(fed), 8))}


def turns(one):
    """The short and the long turn of the agent of a `conversation`."""
    return [event for event in one["meta"].events if event["type"] == "agent_turn"]


@functools.cache
def tiny():
    """The tiny model that every update here starts from, and the trained parts of its reference."""
    return model(), state_of(model(1))


def updated(script, path, seed):  # noqa: F811
    """One update of the tiny model on the path `path` (`PATHS`) as the trainer makes it: a window of two
    micro-batches of two records of `conversation` without a weight, drawn with `seed`. Its value, the gradients
    and the window."""
    stage, more, split = PATHS[path]
    records = [conversation(4 * seed + k, False) for k in range(4)]
    start, reference = tiny()
    settings = {"weights": WEIGHTS, "beta": 0.4, "held": 0.3} | more
    _, made, update = script.staged(stage, records, None, Tok(), "p", settings, reference)
    window = [thinker_data.batch([made(k), made(k + 1)], PAD) for k in (0, 2)]
    window = [one for batch in window for one in thinker_data.split(batch)] if split else window
    trained = copy.deepcopy(start)
    thinker.set_stage(trained, stage)
    torch.manual_seed(seed)
    value = update(trained, window)
    return value, {name: one.grad for name, one in trained.named_parameters() if one.grad is not None}, window


def terms_before(h, label, cls, lm_head, ref_logp_words, word_index, w, keep, scale):
    """`duplex_loss.loss_terms` of main before the weight (d334cf0), which reads no `scale`."""
    at = cls > 0
    weights = w[cls[at]]
    ce = (weights * cross_entropy(lm_head(h[at]).float(), label[at], reduction="none")).sum()
    if not len(word_index):
        return ce, weights.sum(), h.new_zeros((), dtype=torch.float32), 0
    logp = log_softmax(lm_head(h[word_index[:, 0], word_index[:, 1]])[:, keep].float(), -1)
    kl = (ref_logp_words.exp() * (ref_logp_words - logp)).sum()  # KL(reference || student)
    return ce, weights.sum(), kl, len(word_index)


def window_before(batches, terms, w, beta):
    """`duplex_loss.window` of main before the weight (d334cf0)."""
    classes = [np.asarray(one["cls"]) for one in batches]
    weights, words = (
        sum(float(np.asarray(w)[cls].sum()) for cls in classes),
        sum(
            int(np.asarray(one.get("kl", cls == duplex_data.WORD)).sum())
            for one, cls in zip(batches, classes, strict=True)
        ),
    )
    if not weights:
        return None
    value = 0.0
    for one in batches:
        ce, _, kl, _ = terms(one)
        part = ce / weights + (beta * kl / words if words else 0.0)
        part.backward()
        value += part.item()
    return value


def test_the_word_pieces_of_a_long_turn_have_its_weight_and_every_other_position_has_1():
    one = conversation(0)
    short, long = turns(one)
    assert (short["weight"], long["weight"]) == (1.0, 0.4)  # 2 and 20 tokens
    scale = duplex_data.word_scale(one)
    span = np.zeros(len(scale), bool)
    span[long["se_f"] : long["ss_f"] + 1] = True
    assert scale.dtype == np.float32 and (scale[span] == np.float32(0.4)).all() and (scale[~span] == 1).all()
    made = duplex_data.two_channel(one | {"scale": scale}, [1, 2], SPEC)
    pieces = (made["cls"] == duplex_data.WORD) & np.concatenate([[False] * HEAD, span])
    assert pieces.sum() == 20 and (made["scale"][pieces] == np.float32(0.4)).all()
    # SE, SS, the pauses and PAD of the long turn, the short turn, the persona: all 1.
    assert (made["scale"][~pieces] == 1).all() and made["cls"][HEAD + long["ss_f"]] == 4
    # A record without `scale` (stage 3a) or without a weight in its events: 1 everywhere.
    assert (duplex_data.two_channel(one, [1, 2], SPEC)["scale"] == 1).all()
    assert (duplex_data.word_scale(conversation(0, False)) == 1).all()
    assert basis.weight(basis.BACK_TOKENS) == 1.0  # a backchannel (at most two tokens) never weighs less


def test_a_cut_keeps_the_weights_of_the_positions_kept_and_the_text_of_a_head_record_has_1(script, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records = [conversation(0)]
    _, made, _ = script.staged("4b", records, None, Tok(), "p", {"weights": WEIGHTS, "beta": 0.4, "frames": 50})
    whole = duplex_data.two_channel(records[0] | {"scale": duplex_data.word_scale(records[0])}, [1, 2], SPEC)
    cut = made(0)
    assert len(cut["scale"]) == HEAD + 50 and np.array_equal(cut["scale"], whole["scale"][: HEAD + 50])
    assert (cut["scale"] == np.float32(0.4)).sum() == 6  # the word pieces of the long turn before the cut
    scripted = duplex_data.scripted(whole, [[3, 7], [40, 8]], HEAD)
    assert np.array_equal(scripted["scale"], np.insert(whole["scale"], [HEAD + 3, HEAD + 40], 1.0))
    assert scripted["scale"].dtype == np.float32


def test_a_long_gap_has_weight_1_and_the_turn_behind_it_keeps_its_weight(script, monkeypatch):  # noqa: F811
    one = conversation(0)
    values = np.arange(one["meta"].frames, dtype=np.float32) / 100  # weights of every frame, to follow them
    made = duplex_data.long_gaps(one | {"scale": values}, SPEC, 1.0, (2.0, 2.0), np.random.default_rng(0))
    assert np.array_equal(made["scale"], np.concatenate([values[:24], np.ones(7, np.float32), values[24:]]))
    assert made["scale"].dtype == np.float32 and len(made["scale"]) == len(made["fed"])
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    settings = {"weights": WEIGHTS, "beta": 0.4, "frames": 4096, "gaps": 1.0, "gap_s": [2.0, 2.0]}
    _, made, _ = script.staged("3b", [one], None, Tok(), "p", settings)
    example, long = made(0), turns(one)[1]
    assert len(example["ids"]) == HEAD + one["meta"].frames + 7
    pieces, behind = np.flatnonzero(example["scale"] < 1), HEAD + 7 + long["se_f"]  # the long turn, 7 frames later
    assert len(pieces) == 20 and (example["cls"][pieces] == duplex_data.WORD).all()
    assert behind < pieces.min() and pieces.max() < behind + long["ss_f"] - long["se_f"]
    assert (example["scale"][HEAD + 24 : HEAD + 31] == 1).all() and (example["cls"][HEAD + 24 : HEAD + 31] == 1).all()


def test_a_batch_fills_the_weights_up_with_1(script, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records = [conversation(2), conversation(0, False)]  # 12 and 20 tokens: the first is the shorter
    _, made, _ = script.staged("4b", records, None, Tok(), "p", {"weights": WEIGHTS, "beta": 0.4, "frames": 4096})
    batch = thinker_data.batch([made(0), made(1)], PAD)
    short = len(made(0)["ids"])
    assert batch["scale"].dtype == np.float32 and batch["scale"].shape == batch["cls"].shape and short == HEAD + 66
    assert np.array_equal(batch["scale"][0, :short], made(0)["scale"]) and (batch["scale"][0, short:] == 1).all()
    assert (batch["scale"][0] == np.float32(0.667)).sum() == 12 and (batch["scale"][1] == 1).all()
    assert not batch["cls"][0, short:].any()  # the positions filled in have no target: they weigh nothing


def test_a_window_split_into_single_examples_keeps_the_weights_of_each(script, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records = [conversation(0, False), conversation(1)]
    _, made, _ = script.staged("4b", records, None, Tok(), "p", {"weights": WEIGHTS, "beta": 0.4, "frames": 4096})
    batch = thinker_data.batch([made(0), made(1)], PAD)
    parts = thinker_data.split(batch)
    assert [one["scale"].shape for one in parts] == [(1, batch["ids"].shape[1])] * 2
    assert all(np.array_equal(one["scale"][0], row) for one, row in zip(parts, batch["scale"], strict=True))
    assert (parts[1]["scale"] == np.float32(0.5)).sum() == 16 and (parts[0]["scale"] == 1).all()


@pytest.mark.parametrize("path", PATHS)
def test_a_record_without_a_weight_trains_to_the_bit_as_before(script, monkeypatch, path):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    for seed, before in enumerate(BEFORE[path]):
        value, grads, window = updated(script, path, seed)
        assert all(batch["scale"].dtype == np.float32 and (batch["scale"] == 1).all() for batch in window)
        # Main's number, to the bit on the arm64 it was taken on; another CPU sums in another order.
        assert value == before if platform.machine() == "arm64" else value == pytest.approx(before, rel=1e-5)
        with monkeypatch.context() as old:  # main's loss on this CPU, to the bit
            old.setattr(duplex_loss, "loss_terms", terms_before)
            old.setattr(duplex_loss, "window", window_before)
            again, same, _ = updated(script, path, seed)
        assert again == value and same.keys() == grads.keys()
        assert all(torch.equal(same[name], grads[name]) for name in grads)


def test_a_window_of_turns_weighted_down_and_plain_records_has_the_loss_by_hand(script, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records = [conversation(0), conversation(1, False), conversation(2, False), conversation(5)]
    start, reference = tiny()
    settings = {"weights": WEIGHTS, "beta": 0.4, "held": 0.3, "frames": 4096}
    _, made, update = script.staged("4b", records, None, Tok(), "p", settings, reference)
    window = [thinker_data.batch([made(k), made(k + 1)], PAD) for k in (0, 2)]
    assert (window[0]["scale"][0] < 1).any() and (window[0]["scale"][1] == 1).all()  # real and plain in one batch
    terms, seen = duplex_loss.loss_terms, []
    monkeypatch.setattr(duplex_loss, "loss_terms", lambda *args: seen.append(terms(*args)) or seen[-1])
    trained = copy.deepcopy(start).eval()  # without the dropout of LoRA: the sums by hand are of the same pass
    thinker.set_stage(trained, "4b")
    value = update(trained, window)
    rated, keep = torch.tensor(duplex_data.rated(WEIGHTS, 0.3)), duplex_loss.kept(trained)
    ce, weights, plain, kl, words = [], [], [], 0.0, 0
    for batch in window:
        targets, cls, scale = (torch.as_tensor(batch[name]) for name in ("targets", "cls", "scale"))
        with torch.no_grad():
            logits = trained.logits(trained(duplex_loss.inputs(trained, batch))).float()
            with duplex_loss.as_reference(trained, reference):
                theirs = trained.logits(trained(duplex_loss.inputs(trained, batch))).float()
        at, pieces = cls > 0, cls == duplex_data.WORD
        nll = -log_softmax(logits[at], -1).gather(1, targets[at][:, None])[:, 0]
        ce.append(float((rated[cls[at]] * scale[at] * nll).sum()))
        weights.append(float((rated[cls[at]] * scale[at]).sum()))
        plain.append(float(rated[cls[at]].sum()))
        mine, wanted = (log_softmax(one[pieces][:, keep], -1) for one in (logits, theirs))
        kl, words = kl + float((wanted.exp() * (wanted - mine)).sum()), words + int(pieces.sum())  # not weighted
    assert [float(one[0]) for one in seen] == pytest.approx(ce, rel=1e-5)
    assert [float(one[1]) for one in seen] == pytest.approx(weights, rel=1e-6)
    # The 20 word pieces of 0.4 and the 12 of 0.667 weigh 20 * 0.6 + 12 * 0.333 less than they would.
    assert sum(plain) - sum(weights) == pytest.approx(20 * 0.6 + 12 * 0.333, rel=1e-5)
    assert value == pytest.approx(sum(ce) / sum(weights) + 0.4 * kl / words, rel=1e-5)


def test_the_head_lora_weighs_a_word_piece_as_the_other_stages_do():
    torch.manual_seed(0)
    h, head, w = torch.randn(1, 6, 8), torch.nn.Linear(8, 20), torch.tensor(WEIGHTS)
    label, cls = torch.randint(20, (1, 6)), torch.tensor([[0, 1, 2, 2, 5, 4]])  # PAD, two word pieces, SE, SS
    calm = torch.tensor([[False, True, True, False, False, False]])  # the first two targets
    ref_logp = log_softmax(torch.randn(2, 20), -1)
    scale = torch.ones(1, 6)
    scale[0, 3] = 0.5  # the second word piece, of a turn weighted down
    with torch.no_grad():
        ce, weights, kl, count = duplex_loss.calm_terms(h, label, cls, calm, head, ref_logp, w, [], scale)
        _, _, plain, _ = duplex_loss.calm_terms(h, label, cls, calm, head, ref_logp, w, [], torch.ones(1, 6))
        at = cls > 0
        rated = w[cls[at]] * scale[at]
        nll = cross_entropy(head(h[at]), label[at], reduction="none")
    assert float(weights) == pytest.approx(float(w[cls[at]].sum()) - 0.5, rel=1e-6)
    assert float(ce) == pytest.approx(float((rated * nll).sum()), rel=1e-6)
    assert count == 2 and float(kl) == float(plain)  # the KL is not weighted


def test_a_run_with_basis_counts_the_word_pieces_that_weigh_less(script):  # noqa: F811
    found = script.weighed([conversation(0), conversation(1), conversation(2, False)])
    pieces = 2 + 20 + 2 + 16 + 2 + 12
    assert found == {"pieces": pieces, "below": 36, "mean": pytest.approx((pieces - 20 * 0.6 - 16 * 0.5) / pieces)}
    assert script.weighed([]) == {"pieces": 0, "below": 0, "mean": None}


def test_a_run_with_basis_started_without_the_weights_is_not_resumed_with_them(script, tmp_path):  # noqa: F811
    records, late = [turn(index) for index in range(8)], time.time() + 600
    made = script.staged("2", records, None, Tok(), "persona")
    settings = SETTINGS | {"steps": 2, "pools": [[0, 4, 500], [4, 4, 500]]}
    weighed = {"weighed": script.weighed([conversation(0)])}
    script.run(tmp_path / "before", model(), "2", settings, made, 0, 0, late, print)  # started before the weights
    with pytest.raises(ValueError, match="is of the run"):
        script.run(tmp_path / "before", model(), "2", settings | weighed, made, 0, 0, late, print)
    script.run(tmp_path / "after", model(), "2", settings | weighed, made, 0, 0, late, print)
    assert script.run(tmp_path / "after", model(), "2", settings | weighed, made, 0, 0, late, print)["reached"] == 2
