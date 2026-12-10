"""Training records in WebDataset tar shards (docs/spec/03-data-pipeline.md, "Records").

A shard is a tar file of samples; the files of a sample share the name up to the first dot. The first sample is
the tone test: the codes of a signal with sound on the user's channel only, made by the code that encodes the
records. `read_shard` refuses a shard whose tone is on the other channel.
"""

import io
import tarfile
from collections import Counter

import numpy as np

from saplex.datagen.schema import DialogueMeta

CODEBOOKS = 8
ARRAYS = {"user_codes": ("int16", 2), "agent_codes": ("int16", 2), "fed": ("int32", 1), "label": ("int32", 1)}
ARRAYS |= {"cls": ("uint8", 1)}  # the arrays of a record: type and dimensions; the first dimension is T
SCRIPT = "script"  # of a head record alone (`saplex.datagen.head`): int32 [P, 2], a row for a position of text
TONE = "_tone"  # the name of the sample of the tone test
QUIET = 0.5  # of the frames of a channel hold one code of the first codebook: the channel is silent


def quiet(codes) -> bool:
    """Whether `codes` [T, 8] are those of a silent channel. Mimi gives silence one code of its first codebook in
    39 of the 50 frames of the tone test, and the rising note at most 7 times the same (M1-08)."""
    return Counter(np.asarray(codes)[:, 0].tolist()).most_common(1)[0][1] >= QUIET * len(codes)


def checked(record) -> dict:
    """`record` with its arrays in their types: `meta` (a DialogueMeta), the arrays of ARRAYS, each with
    `meta.frames` rows, and `audio`, the bytes of `audio.flac` or None; a head record has SCRIPT too. ValueError
    names an array of another shape, or with a value that its type does not hold."""
    meta, out = record["meta"], {"meta": record["meta"], "audio": record.get("audio")}
    if SCRIPT in record:
        rows = np.asarray(record[SCRIPT])
        out[SCRIPT] = rows.astype("int32")
        if rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype.kind not in "iu" or not np.array_equal(out[SCRIPT], rows):
            raise ValueError(f"{meta.id}: {SCRIPT} is {rows.dtype} {rows.shape}, expected int32 (P, 2)")
    for name, (kind, dimensions) in ARRAYS.items():
        array = np.asarray(record[name])
        shape = (meta.frames, CODEBOOKS) if dimensions == 2 else (meta.frames,)
        out[name] = array.astype(kind)
        if array.shape != shape or array.dtype.kind not in "iu" or not np.array_equal(out[name], array):
            raise ValueError(f"{meta.id}: {name} is {array.dtype} {array.shape}, expected {kind} {shape}")
    return out


def member(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def packed(array) -> bytes:
    data = io.BytesIO()
    np.save(data, array)
    return data.getvalue()


def write_shard(records, path, tone):
    """Write `records` to the shard `path`, behind the tone test `tone`: (user_codes, agent_codes) of a signal
    that sounds on the user's channel only. Refuses a tone that says anything else."""
    user, agent = (np.asarray(codes, "int16") for codes in tone)
    if quiet(user) or not quiet(agent):
        raise ValueError("the tone test must sound on the user's channel and be silent on the agent's")
    with tarfile.open(path, "w") as tar:
        member(tar, f"{TONE}.user_codes.npy", packed(user))
        member(tar, f"{TONE}.agent_codes.npy", packed(agent))
        for record in map(checked, records):
            name = record["meta"].id
            member(tar, f"{name}.meta.json", record["meta"].to_json().encode())
            for array in [*ARRAYS, *([SCRIPT] if SCRIPT in record else [])]:
                member(tar, f"{name}.{array}.npy", packed(record[array]))
            if record["audio"] is not None:
                member(tar, f"{name}.audio.flac", record["audio"])


def read_shard(path):
    """The records of the shard `path`, one after the other, as `write_shard` took them. ValueError if the shard
    does not start with a tone test on the user's channel, or for a record that `checked` refuses."""
    with tarfile.open(path) as tar:
        name, files, tested = None, {}, False
        for info in [*tar, None]:
            key, _, field = info.name.partition(".") if info else (None, "", "")
            if key != name and files:
                if not tested and name != TONE:
                    raise ValueError(f"{path}: the first sample is {name}, not the tone test")
                tested = True
                yield from loaded(name, files)
                files = {}
            if info:
                name, files[field] = key, tar.extractfile(info).read()


def loaded(name, files):
    """The record of the sample `name` with the files `files`; nothing for the tone test, which is checked."""
    arrays = {key[:-4]: np.load(io.BytesIO(data)) for key, data in files.items() if key.endswith(".npy")}
    if name == TONE:
        if quiet(arrays["user_codes"]) or not quiet(arrays["agent_codes"]):
            raise ValueError("the tone test is not on the user's channel: the channels of the shard are swapped")
        return
    meta = DialogueMeta.from_json(files["meta.json"].decode())
    yield checked(arrays | {"meta": meta, "audio": files.get("audio.flac")})


def without(path, out, ids):
    """Copy the shard `path` to `out` without the records `ids`, byte for byte otherwise."""
    with tarfile.open(path) as source, tarfile.open(out, "w") as copy:
        for info in source:
            if info.name.partition(".")[0] not in ids:
                copy.addfile(info, source.extractfile(info))
