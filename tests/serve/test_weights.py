"""The thinker's weights straight to the device (`saplex.serve.engines.weights`), on the CPU."""

import json
import struct
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from saplex.serve.engines import weights

pytestmark = pytest.mark.torch
OMNI = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
TYPES = {value: key for key, value in weights.TYPES.items()}


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def write(path, tensors, torch):
    """A file of safetensors with `tensors`, in their order."""
    header, data = {}, b""
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        dtype = TYPES[str(tensor.dtype).removeprefix("torch.")]
        header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header | {"__metadata__": {"format": "pt"}}).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)
    return str(path)


def test_the_reads_are_blocks_of_tensors_that_lie_one_behind_the_other():
    spans = [("a", 8, 20), ("b", 20, 21), ("c", 30, 50), ("d", 50, 50)]
    assert weights.cut(spans, 8) == [
        [8, 16, [("a", 0, 8)]],
        [16, 21, [("a", 8, 12), ("b", 0, 1)]],  # a block of at most 8 bytes, across two tensors
        [30, 38, [("c", 0, 8)]],  # not behind the last: a new block
        [38, 46, [("c", 8, 16)]],
        [46, 50, [("c", 16, 20)]],
    ]


def test_a_shard_reads_the_tensors_of_the_thinker_as_they_are_and_hands_each_over_once(torch, tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "BLOCK", 16)  # blocks across tensors and tensors across blocks
    tensors = {
        "thinker.b": torch.arange(10, dtype=torch.float32),
        "talker.x": torch.ones(3, dtype=torch.int64),  # not of the thinker, between two that are
        "thinker.a": torch.randn(3, 5, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16),
        "thinker.s": torch.tensor(7, dtype=torch.int32),
        "thinker.e": torch.zeros(0, 4, dtype=torch.float16),
    }
    file = write(tmp_path / "model.safetensors", tensors, torch)
    with ThreadPoolExecutor(3) as pool:
        shard = weights.Shard(file, torch.device("cpu"), pool)
        assert shard.keys() == list(tensors)
        assert set(shard.tensors) == {name for name in tensors if name.startswith("thinker.")}
        for name in ("thinker.a", "thinker.s", "thinker.e", "thinker.b"):
            got, tensor = shard.get_slice(name)[...], tensors[name]
            assert (got.dtype, got.shape, got.device.type) == (tensor.dtype, tensor.shape, "cpu")
            assert torch.equal(got, tensor), name
        assert shard.tensors == shard.reads == {}  # the shard keeps none of them
        shard.__exit__(None, None, None)


def test_a_shard_reads_any_other_tensor_from_the_file_when_it_is_asked_for(torch, tmp_path):
    pytest.importorskip("safetensors")
    file = write(tmp_path / "model.safetensors", {"talker.x": torch.arange(4, dtype=torch.int64)}, torch)
    with ThreadPoolExecutor(1) as pool:
        shard = weights.Shard(file, torch.device("cpu"), pool)
        assert shard.tensors == {} and torch.equal(shard.get_slice("talker.x")[...], torch.arange(4))


def test_within_straight_the_thinker_is_built_from_shards_on_its_device(torch, tmp_path, monkeypatch):
    file = write(tmp_path / "model-00001-of-00001.safetensors", {"thinker.w": torch.arange(6.0)}, torch)
    calls, opened = [], lambda path, **_: types.SimpleNamespace(keys=lambda: [])  # theirs
    placed = lambda device_map, name: device_map[""]  # noqa: E731

    class Pretrained:
        @classmethod
        def from_pretrained(cls, name, **kwargs):  # as transformers reads the files of `name`, and places them
            shard = modeling_utils.safe_open(file, framework="pt", device="cpu")
            calls.append((cls.__name__, name, kwargs, [loading.get_device({"": "cpu"}, key) for key in shard.keys()]))
            return {key: shard.get_slice(key)[...] for key in shard.keys()}

    class Thinker(Pretrained):
        pass

    modeling_utils, loading = types.SimpleNamespace(safe_open=opened), types.SimpleNamespace(get_device=placed)
    library = types.SimpleNamespace(modeling_utils=modeling_utils, core_model_loading=loading)
    monkeypatch.setitem(sys.modules, "transformers", library)
    qwen = types.SimpleNamespace(Qwen3OmniMoeThinkerForConditionalGeneration=Thinker)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe", qwen)
    with weights.straight("cpu"):
        built = Thinker.from_pretrained(OMNI, dtype=torch.bfloat16)
        assert (modeling_utils.safe_open, loading.get_device) == (opened, placed)  # only while the thinker is built
        assert Pretrained.from_pretrained(OMNI) == {}  # another model is read as before
    assert calls[0] == ("Thinker", OMNI, {"dtype": torch.bfloat16}, [torch.device("cpu")])
    assert torch.equal(built["thinker.w"], torch.arange(6.0))
    assert "from_pretrained" not in vars(Thinker)  # as it was


@pytest.mark.upstream
def test_a_thinker_built_on_a_gpu_gives_back_the_blocks_that_the_build_left_cached(torch, monkeypatch):
    built, emptied = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(list(built)))

    class Thinker:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            built.append(name)
            return name

    modeling_utils, loading = types.SimpleNamespace(safe_open=None), types.SimpleNamespace(get_device=None)
    library = types.SimpleNamespace(modeling_utils=modeling_utils, core_model_loading=loading)
    monkeypatch.setitem(sys.modules, "transformers", library)
    qwen = types.SimpleNamespace(Qwen3OmniMoeThinkerForConditionalGeneration=Thinker)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe", qwen)
    for device in ("cpu", "cuda"):
        with weights.straight(device):
            assert Thinker.from_pretrained(OMNI) == OMNI
    assert emptied == [[OMNI, OMNI]]  # on the GPU only, once the thinker is built


def test_what_straight_puts_in_place_is_in_the_library_and_is_put_back():
    pytest.importorskip("transformers")  # the extra `thinker`
    from transformers import core_model_loading, modeling_utils
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as qwen

    theirs = (
        modeling_utils.safe_open,
        core_model_loading.get_device,
        dict(vars(qwen.Qwen3OmniMoeThinkerForConditionalGeneration)),
    )
    with weights.straight("cpu"):
        assert "from_pretrained" in vars(qwen.Qwen3OmniMoeThinkerForConditionalGeneration)
    assert (
        modeling_utils.safe_open,
        core_model_loading.get_device,
        dict(vars(qwen.Qwen3OmniMoeThinkerForConditionalGeneration)),
    ) == theirs
