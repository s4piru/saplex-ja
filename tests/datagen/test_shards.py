import dataclasses
import tarfile

import numpy as np
import pytest
from test_schema import META

from saplex.datagen.shards import TONE, checked, quiet, read_shard, write_shard

RNG = np.random.default_rng(0)
SILENCE = RNG.integers(0, 2048, (25, 8)).astype("int16")
SILENCE[5:20, 0] = 1316  # the first codebook holds one code in 15 of the 25 frames
SOUND = np.arange(200, dtype="int16").reshape(25, 8)
TEST = (SOUND, SILENCE)  # the tone on the user's channel


def record(name, frames, audio=None):
    """A record of `frames` frames with made-up codes; the arrays as lists and wide integers, as a caller has them."""
    meta = dataclasses.replace(META, id=name, frames=frames)
    codes = [RNG.integers(0, 2048, (frames, 8)) for _ in range(2)]
    label = [-100, *range(151676, 151676 + frames - 1)]
    out = {"meta": meta, "user_codes": codes[0], "agent_codes": codes[1], "fed": list(range(frames)), "label": label}
    return out | {"cls": [0] * frames, "audio": audio}


def test_a_shard_gives_back_its_records_in_their_types(tmp_path):
    records = [record("d3b-000001", 30), record("d3b-000002", 12, audio=b"fLaC...")]
    write_shard(records, tmp_path / "000000.tar", TEST)
    found = list(read_shard(tmp_path / "000000.tar"))
    assert [one["meta"] for one in found] == [one["meta"] for one in records]
    for one, wanted in zip(found, records, strict=True):
        assert {name: str(one[name].dtype) for name in ("user_codes", "agent_codes", "fed", "label", "cls")} == {
            "user_codes": "int16",
            "agent_codes": "int16",
            "fed": "int32",
            "label": "int32",
            "cls": "uint8",
        }
        assert all(
            np.array_equal(one[name], wanted[name]) for name in ("user_codes", "agent_codes", "fed", "label", "cls")
        )
        assert one["user_codes"].shape == (wanted["meta"].frames, 8) and one["audio"] == wanted["audio"]
    with tarfile.open(tmp_path / "000000.tar") as tar:  # the layout of WebDataset: a sample is a name up to the dot
        names = tar.getnames()
    assert names[:3] == [f"{TONE}.user_codes.npy", f"{TONE}.agent_codes.npy", "d3b-000001.meta.json"]
    assert names[-1] == "d3b-000002.audio.flac" and len(names) == 2 + 6 + 7


def test_swapped_channels_are_found_by_the_tone_test(tmp_path):
    assert quiet(SILENCE) and not quiet(SOUND)
    with pytest.raises(ValueError, match="must sound on the user's channel"):
        write_shard([record("d3b-000001", 30)], tmp_path / "a.tar", (SILENCE, SOUND))
    with pytest.raises(ValueError, match="must sound on the user's channel"):
        write_shard([], tmp_path / "a.tar", (SOUND, SOUND))
    write_shard([record("d3b-000001", 30)], tmp_path / "b.tar", TEST)
    with tarfile.open(tmp_path / "b.tar") as old, tarfile.open(tmp_path / "c.tar", "w") as new:
        for info in old:  # a shard whose writer took the channels the other way round
            data = old.extractfile(info)
            info.name = info.name.replace("user", "x").replace("agent", "user").replace("x", "agent")
            new.addfile(info, data)
    with pytest.raises(ValueError, match="the channels of the shard are swapped"):
        list(read_shard(tmp_path / "c.tar"))
    with tarfile.open(tmp_path / "b.tar") as old, tarfile.open(tmp_path / "d.tar", "w") as new:
        for info in list(old)[2:]:
            new.addfile(info, old.extractfile(info))
    with pytest.raises(ValueError, match="the first sample is d3b-000001, not the tone test"):
        list(read_shard(tmp_path / "d.tar"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fed": list(range(29))}, r"d3b-000001: fed is int64 \(29,\), expected int32 \(30,\)"),
        ({"agent_codes": np.zeros((30, 4), "int16")}, r"agent_codes is int16 \(30, 4\), expected int16 \(30, 8\)"),
        ({"cls": np.zeros(30, "float32")}, r"cls is float32 \(30,\), expected uint8 \(30,\)"),
    ],
)
def test_a_record_whose_arrays_do_not_have_the_frames_of_its_meta_is_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        checked(record("d3b-000001", 30) | change)
    with pytest.raises(ValueError, match=message):
        write_shard([record("d3b-000001", 30) | change], tmp_path / "a.tar", TEST)
