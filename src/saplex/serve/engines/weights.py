"""The thinker's weights straight to the device (task M7-C7, step 3; docs/spec/07-serving.md, "Operating mode").

Transformers reads a model a tensor at a time through a memory map into host memory, and the authors' loader then
moves the thinker to the device. Within `straight`, `from_pretrained` of the thinker of Qwen3-Omni opens its files
as `Shard`s instead: the tensors of the thinker in a file are read in blocks of at most BLOCK bytes, THREADS
blocks at once, each into a page-locked buffer of its thread and from there to the device, as soon as the file is
opened. Transformers then builds the model from those tensors as it would from the files (the same names, merges
and types), on the device from the start, and no copy of the thinker is made in host memory.
"""

import contextlib
import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

BLOCK, THREADS = 64 << 20, 16
PREFIX = "thinker."  # the tensors of the thinker in the files of Qwen3-Omni
TYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "I64": "int64", "I32": "int32", "U8": "uint8"}
_mine = threading.local()  # the buffer and the stream of a thread of the pool


def cut(spans, limit):
    """The reads of `spans`, (name, first byte, end) in the order of the file: [first, end, [(name, from, to)]],
    each of at most `limit` bytes of tensors that lie one behind the other; `from` and `to` count the bytes of the
    tensor."""
    reads = []
    for name, first, end in spans:
        at = first
        while at < end:
            if not reads or reads[-1][1] != at or reads[-1][1] - reads[-1][0] == limit:
                reads.append([at, at, []])
            take = min(end - at, limit - (reads[-1][1] - reads[-1][0]))
            reads[-1][2].append((name, at - first, at - first + take))
            reads[-1][1] += take
            at += take
    return reads


def _read(path, first, end, parts, device):
    """Bytes `first` to `end` of the file `path` into the buffer of this thread, and from there into `parts`, the
    bytes of tensors on `device` that lie one behind the other there. Returns once they are in place."""
    import torch

    if not hasattr(_mine, "buffer"):
        _mine.buffer = torch.empty(BLOCK, dtype=torch.uint8, pin_memory=device.type == "cuda")
        _mine.stream = torch.cuda.Stream(device) if device.type == "cuda" else None
    view = memoryview(_mine.buffer.numpy())
    with open(path, "rb", buffering=0) as file:
        file.seek(first)
        got = 0
        while got < end - first:
            if not (n := file.readinto(view[got : end - first])):
                raise EOFError(f"{path} ends before byte {first + got}")
            got += n
    at = 0
    with torch.cuda.stream(_mine.stream) if _mine.stream else contextlib.nullcontext():
        for part in parts:
            part.copy_(_mine.buffer[at : at + len(part)], non_blocking=True)
            at += len(part)
    if _mine.stream is not None:
        _mine.stream.synchronize()


class Shard:
    """A file of safetensors as the loader of transformers reads one (`keys`, `get_slice(name)[...]`, `__exit__`),
    whose tensors named PREFIX... `pool` reads to `device` from the moment it is opened. Any other tensor is read
    from the file when it is asked for."""

    def __init__(self, path, device, pool):
        import torch

        with open(path, "rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(size))
        header.pop("__metadata__", None)
        self.path, self.names, self.tensors, self.reads = path, list(header), {}, {}
        spans = sorted((8 + size + entry["data_offsets"][0], 8 + size + entry["data_offsets"][1], name)
                       for name, entry in header.items() if name.startswith(PREFIX))  # fmt: skip
        whole = {}
        for _, _, name in spans:
            entry = header[name]
            tensor = torch.empty(entry["shape"], dtype=getattr(torch, TYPES[entry["dtype"]]), device=device)
            self.tensors[name], self.reads[name], whole[name] = tensor, [], tensor.view(-1).view(torch.uint8)
        for first, end, parts in cut([(name, first, end) for first, end, name in spans], BLOCK):
            read = pool.submit(_read, path, first, end, [whole[name][a:b] for name, a, b in parts], device)
            for name, _, _ in parts:
                self.reads[name].append(read)

    def keys(self):
        return self.names

    def get_slice(self, name):
        return _Slice(self, name)

    def take(self, name):
        """The tensor `name` once it is in place; the shard keeps it no longer."""
        if name not in self.tensors:  # not of the thinker
            from safetensors import safe_open

            with safe_open(self.path, framework="pt") as file:
                return file.get_tensor(name)
        for read in self.reads.pop(name):
            read.result()
        return self.tensors.pop(name)

    def __exit__(self, *exception):
        self.tensors.clear()
        self.reads.clear()


class _Slice:
    def __init__(self, shard, name):
        self.shard, self.name = shard, name

    def __getitem__(self, index):
        return self.shard.take(self.name)[index]


@contextlib.contextmanager
def straight(device):
    """While the block runs, `from_pretrained` of the thinker of Qwen3-Omni builds it from `Shard`s of its files,
    which one pool of THREADS reads to `device`, and its loader leaves every tensor that it reads there (its
    `get_device`; a `device_map` would need accelerate, which the authors' environment has not). The rest is as
    before: what is not in the files, as the buffers that the model computes, is made in host memory and moved
    to the device with the thinker by the authors' loader. Built, the thinker gives the device back the blocks that
    its experts, read one by one and then fused, left in the cache of torch's allocator (about 30 GiB)."""
    import torch
    from transformers import core_model_loading, modeling_utils
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,
    )

    device = torch.device(device)
    theirs, own = Thinker.from_pretrained, vars(Thinker).get("from_pretrained")
    opened, placed = modeling_utils.safe_open, core_model_loading.get_device

    def read(*args, **kwargs):
        modeling_utils.safe_open = lambda path, **_: Shard(path, device, pool)
        core_model_loading.get_device = lambda *_, **__: device
        try:
            thinker = theirs(*args, **kwargs)
        finally:
            modeling_utils.safe_open, core_model_loading.get_device = opened, placed
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return thinker

    with ThreadPoolExecutor(THREADS) as pool:
        Thinker.from_pretrained = read
        try:
            yield
        finally:
            delattr(Thinker, "from_pretrained") if own is None else setattr(Thinker, "from_pretrained", own)
