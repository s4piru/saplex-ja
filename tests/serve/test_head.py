"""Tests of the head beside the mouth (docs/spec/07-serving.md, "The head"): the slices between two steps, on
stand-ins, and the head itself on a tiny thinker of the library (`pytest -m torch`, with the extra `thinker`)."""

import itertools
import re

import pytest

from saplex.cloud import japanese
from saplex.serve.engines import head

FRAME, STEP = 0.08, 0.055  # of the stand-in mouth: a step every 80 ms that takes 55
COSTS = {"read": 0.012, "step": 0.007}  # what a slice of the stand-in head takes, and what `fill` allows for it


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def answer(clock, written, tokens=40, took=COSTS):
    """A stand-in for `Head.answer`: three slices that read, then a token a slice, each the square of the one
    before. A slice takes its time on `clock`."""
    token = 3
    for _ in range(3):
        yield "read"
        clock.now += took["read"]
    for _ in range(tokens):
        yield "step"
        clock.now += took["step"]
        token = token * token % 1009
        written.append(token)


def converse(frames, clock, job=None, costs=COSTS, stop=None):
    """A stand-in mouth for `frames` frames with the slices of `job` between its steps; the job is closed after
    frame `stop`. Returns what the mouth said, a number a step that follows from the ones before, and how late
    each step began."""
    said, late, state = [], [], 7
    kind = next(job) if job else None
    for k in range(frames):
        clock.now = max(clock.now, k * FRAME)
        late.append(clock.now - k * FRAME)
        clock.now += STEP
        state = state * 31 % 997
        said.append(state)
        if k == stop:
            job.close()
        kind = head.fill(job, kind, (k + 1) * FRAME, costs, clock)
    return said, late


def test_no_step_of_the_mouth_is_late_and_the_head_writes_its_answer():
    clock, written = Clock(), []
    said, late = converse(30, clock, answer(clock, written))
    assert late == [0.0] * 30
    assert len(written) == 40  # two slices that read fit between two steps, or three tokens
    assert said == converse(30, Clock())[0]


def test_the_answer_between_the_steps_is_the_answer_of_the_head_alone():
    alone = []
    assert list(answer(Clock(), alone)) == ["read"] * 3 + ["step"] * 40
    clock, written = Clock(), []
    converse(30, clock, answer(clock, written))
    assert written == alone


def test_a_slice_that_would_end_after_the_step_is_due_does_not_start():
    clock, written = Clock(), []
    job = answer(clock, written)
    kind = next(job)
    clock.now = 0.07
    assert head.fill(job, kind, 0.08, COSTS, clock) == "read" and clock.now == 0.07  # 12 ms do not fit in 10
    assert head.fill(job, kind, 0.083, COSTS, clock) == "read" and clock.now == pytest.approx(0.082)  # one does
    slow = dict(COSTS, step=0.03)  # more than the 25 ms between two steps: no token is ever written
    clock, written = Clock(), []
    _, late = converse(30, clock, answer(clock, written), slow)
    assert written == [] and late == [0.0] * 30


def test_a_slice_that_takes_longer_than_its_budget_delays_a_step_by_no_more_than_the_excess():
    clock, written = Clock(), []
    took = dict(COSTS, step=0.0085)  # 1.5 ms more than `fill` allows
    _, late = converse(30, clock, answer(clock, written, took=took))
    assert 0 < max(late) <= 0.0015 + 1e-9 and len(written) == 40


def test_stopping_the_head_inside_an_answer_leaves_the_mouth_as_it_was():
    clock, written = Clock(), []
    job = answer(clock, written)
    said, late = converse(30, clock, job, stop=5)
    assert 0 < len(written) < 40 and late == [0.0] * 30
    assert said == converse(30, Clock())[0]
    assert head.fill(job, "step", 100.0, COSTS, clock) is None  # a closed answer has no slice left


def test_a_slice_that_raises_ends_the_job_and_leaves_the_mouth_its_steps(caplog):
    def broken(clock):
        yield "read"
        clock.now += COSTS["read"]
        yield "step"
        raise RuntimeError("a slice of the head")

    clock = Clock()
    job = broken(clock)
    _, late = converse(30, clock, job)
    assert late == [0.0] * 30
    assert [record.message for record in caplog.records] == ["the head failed in a slice step"]
    assert head.fill(job, "step", 100.0, COSTS, clock) is None  # a job that raised has no slice left


def test_a_budget_is_a_margin_over_what_99_of_100_slices_took():
    assert head.budgets({"read": [0.008, 0.01], "step": [0.004]}) == pytest.approx({"read": 0.0125, "step": 0.005})
    assert head.budgets({"step": [0.004] * 99 + [0.05]}) == pytest.approx({"step": 0.005})  # one slow slice of 100
    assert head.budgets({"step": [0.004] * 98 + [0.05] * 2}) == pytest.approx({"step": 0.0625})


SPECIAL = {"<|im_start|>": 151644, "<|im_end|>": japanese.END, "<|audio_pad|>": japanese.AUDIO}
SPECIAL |= {"<|audio_start|>": 151669, "<|audio_end|>": 151670}


def tokens(text):
    """A stand-in tokenizer: the special tokens of the prompt have their ids, every other character one of its own."""
    parts = re.split(r"(<\|[a-z_]+\|>)", text)
    return {"input_ids": [i for part in parts for i in ([SPECIAL[part]] if part in SPECIAL else map(ord, part))]}


@pytest.fixture(scope="module")
def thinker():
    """A tiny thinker of the library with random weights and a LoRA that changes what it writes, its feature
    extractor, and the head on it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")  # the extra `thinker`
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeThinkerConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    class Wrapped(torch.nn.Module):  # as the LoRA of the authors' loader wraps a projection
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = torch.nn.Linear(base.in_features, 4, bias=False)
            self.B = torch.nn.Linear(4, base.out_features, bias=False)

        def forward(self, x):
            return self.base(x) + 2.0 * self.B(self.A(x))

    torch.manual_seed(0)
    small = Qwen3OmniMoeThinkerConfig().to_dict()
    small["text_config"] |= {"hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "head_dim": 16}
    small["text_config"] |= {"num_key_value_heads": 2, "moe_intermediate_size": 32, "intermediate_size": 64}
    small["text_config"] |= {"num_experts": 8, "num_experts_per_tok": 2, "vocab_size": japanese.ROWS}
    small["audio_config"] |= {"d_model": 64, "encoder_layers": 2, "encoder_attention_heads": 4, "output_dim": 64}
    small["audio_config"] |= {"encoder_ffn_dim": 128, "downsample_hidden_size": 32, "n_window": 50}
    small["audio_config"] |= {"n_window_infer": 800}  # as the checkpoint has them: windows of 8 s
    small["vision_config"] |= {"hidden_size": 32, "depth": 1, "num_heads": 2, "intermediate_size": 64}
    small["vision_config"] |= {"out_hidden_size": 64, "deepstack_visual_indexes": []}
    small |= {"image_token_id": 151655, "video_token_id": 151656, "audio_token_id": japanese.AUDIO}
    small |= {"vision_start_token_id": 151652, "audio_start_token_id": 151669, "position_id_per_seconds": 13}
    config = Qwen3OmniMoeThinkerConfig.from_dict(small, experts_implementation="eager")
    model = Qwen3OmniMoeThinkerForConditionalGeneration(config).requires_grad_(False).eval()
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, Wrapped(getattr(layer.self_attn, name)))
    extractor = WhisperFeatureExtractor(feature_size=config.audio_config.num_mel_bins)
    one = head.Head(model, tokens, extractor, "話し相手です。")
    one.layers = 3  # two slices for the four layers
    one.open(graph=False)
    return model, extractor, one


def turn(seconds, seed):
    import torch

    return (0.1 * torch.randn(int(16000 * seconds), generator=torch.Generator().manual_seed(seed))).numpy()


def library(model, extractor, wave, most):
    """What the generation of the library writes for `wave` behind the persona of the fixture, in one go."""
    counts, audio = japanese.features(model, extractor, [wave])
    sound = "<|audio_start|>" + "<|audio_pad|>" * counts[0] + "<|audio_end|>"
    prompt = tokens(japanese.chat_prompt("話し相手です。", sound))["input_ids"]

    class Padded:  # `japanese.generate` pads a batch with the tokenizer: one row needs none
        def pad(self, rows, return_tensors):
            import torch
            from transformers import BatchEncoding

            ids = torch.tensor(rows["input_ids"])
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    written = japanese.generate(model, Padded(), [prompt], audio, max_new_tokens=most)[0]
    return [token for token in written if token not in (japanese.END, japanese.PAD)]


@pytest.mark.torch
@pytest.mark.parametrize("seconds", [5.0, 15.0])  # one window of the ear, and two
def test_the_head_writes_what_the_library_writes_without_the_lora(thinker, seconds):
    model, extractor, one = thinker
    wave = turn(seconds, 1)
    kinds = list(one.answer(wave, 12))
    assert kinds == ["mel"] + ["hear"] * (2 if seconds > 8 else 1) + ["read"] * 2 + ["part"] * 22
    assert one.written == library(one.lm, extractor, wave, 12)
    assert one.written != library(model, extractor, wave, 12)  # the mouth's own tree still has its LoRA


@pytest.mark.torch
def test_the_head_shares_the_weights_and_leaves_the_tree_of_the_mouth(thinker):
    model, _, one = thinker
    mouth, twin = model.model.layers[0], one.lm.model.layers[0]
    assert type(mouth.self_attn.q_proj).__name__ == "Wrapped" and twin.self_attn.q_proj is mouth.self_attn.q_proj.base
    assert twin.mlp.experts.gate_up_proj is mouth.mlp.experts.gate_up_proj and twin.mlp.gate is mouth.mlp.gate
    assert one.lm.audio_tower is model.audio_tower and one.lm.lm_head is model.lm_head
    assert {id(p) for p in one.lm.parameters()} < {id(p) for p in model.parameters()}


@pytest.mark.torch
def test_an_answer_between_steps_or_after_a_stopped_one_is_the_answer_alone(thinker):
    _, _, one = thinker
    wave = turn(5.0, 2)
    list(one.answer(wave, 12))
    alone = list(one.written)
    stopped = one.answer(turn(15.0, 3), 12)
    for _ in range(6):
        next(stopped)
    stopped.close()
    ticks, job = itertools.count(), one.answer(wave, 12)
    clock = lambda: next(ticks) / 100  # noqa: E731  10 ms pass between two looks at the clock
    kind, frames = next(job), 0
    while kind is not None:  # a slice of 10 ms a frame: a second one would end after the 25 ms
        kind, frames = head.fill(job, kind, clock() + 0.025, dict.fromkeys(head.KINDS, 0.01), clock), frames + 1
    assert one.written == alone and frames == 26


@pytest.mark.torch
def test_an_answer_is_cut_to_the_slots_of_the_cache_and_a_turn_that_does_not_fit_gets_none(thinker):
    _, _, one = thinker
    wave = turn(5.0, 2)
    list(one.answer(wave, 12))
    alone = list(one.written)
    assert list(one.answer(turn(165.0, 4), 12)) == ["mel"] + ["hear"] * 21  # 2,166 tokens behind the 17 of the persona
    assert one.written == [] and one.cache.get_seq_length() == one.prefix
    list(one.answer(turn(154.0, 4), 12))  # 2,023 tokens: 8 slots are left
    assert len(one.written) == 8 and one.cache.get_seq_length() == head.SLOTS - 1
    list(one.answer(wave, 12))
    assert one.written == alone
