"""Window audio of read speech (`saplex.cloud.read_windows`) and its leak check, on stand-in data."""

import io
import json
import tarfile

import numpy as np
import pytest

from saplex.cloud import read_windows
from saplex.datagen import heldout

FRAME = read_windows.FRAME


class Sink:
    """In the place of a FLAC file: counts the samples written to each path."""

    def __init__(self):
        self.samples = {}

    def __call__(self, path):
        self.path = path
        self.samples[path] = 0
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def write(self, wave):
        self.samples[self.path] += len(wave)


def decode(blob):
    """A stand-in clip: a second of audio for every byte of `blob`; nothing for an empty one."""
    return np.full(len(blob) * read_windows.RATE, 0.1, np.float32)


def shard(tmp_path, clips):
    path = tmp_path / "shard.tar"
    with tarfile.open(path, "w") as tar:
        for name, content in clips.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    return lambda: path


def stored(folder):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return np.load(folder / "train.npz")["ends"], json.loads((folder / "train.json").read_text("utf-8")), meta


def test_a_reazonspeech_part_has_its_audio_in_whole_frames_and_a_name_for_every_clip(tmp_path):
    lines = ["000/z.flac\tいいえ", "001/a.flac\tはい", "001/b.flac\t今日は晴れです。"]
    lines += ["001/c.flac\t長い", "001/d.flac\t壊れ"]
    clips = {"001/a.flac": b"x", "001/b.flac": b"xx", "001/c.flac": b"x" * 13, "001/d.flac": b""}
    sink = Sink()
    stats = read_windows.reazonspeech(tmp_path, 1, lines, shard(tmp_path, clips), decode, sink, "s")
    folder = tmp_path / "reazonspeech" / "archive-001"
    ends, sentences, meta = stored(folder)
    assert stats == meta["stats"] == {"windows": 2, "left out": 2, "hours": int(ends[-1]) * 0.08 / 3600}
    assert sink.samples[folder / "audio.flac"] == int(ends[-1]) * FRAME  # ends x 1280 = samples
    assert np.diff(ends, prepend=0).tolist() == [-(-len(decode(clips[w[0]])) // FRAME) for w in meta["clips"]]
    assert sorted(meta["clips"]) == [["001/a.flac"], ["001/b.flac"]]  # longer than 12 s and broken: left out
    assert sentences == [dict(line.split("\t") for line in lines)[w[0]] for w in meta["clips"]]
    assert json.loads((tmp_path / "reazonspeech" / "held.json").read_text()) == []
    heldout.check_clips(tmp_path / "reazonspeech")
    never = lambda: pytest.fail("a finished part downloads nothing")  # noqa: E731
    assert read_windows.reazonspeech(tmp_path, 1, lines, never, decode, Sink(), "s") == stats


def test_the_same_seed_makes_the_same_choice():
    texts = {f"001/{n}.flac": str(n) for n in range(20)}
    assert read_windows.singles(texts, "a") == read_windows.singles(dict(reversed(texts.items())), "a")
    assert read_windows.singles(texts, "a") != read_windows.singles(texts, "b")
    assert sorted(w[0][0] for w in read_windows.singles(texts, "a")) == sorted(texts)


def tables():
    """Stand-in tables of Common Voice: the speaker `s1` has a clip in the test set and one more in `validated`."""
    rows = [{"client_id": f"s{n % 4}", "path": f"common_voice_ja_{n}.mp3", "sentence": f"文{n}。"} for n in range(12)]
    return {
        "validated.tsv": rows,
        "test.tsv": [rows[1]],
        "dev.tsv": [rows[2]],
        "clip_durations.tsv": [{"clip": row["path"], "duration[ms]": "2000"} for row in rows],
    }


def common_voice(root, seed="s"):
    members = lambda names: {name: b"xx" for name in names}  # noqa: E731
    return read_windows.common_voice(root, tables(), members, decode, Sink(), seed, 10, 2, 3)


def test_no_common_voice_window_holds_a_held_clip_and_no_speaker_is_written(tmp_path):
    stats = common_voice(tmp_path)
    root = tmp_path / "common-voice"
    held = set(json.loads((root / "held.json").read_text()))
    assert held == {f"common_voice_ja_{n}.mp3" for n in range(12) if n % 4 in (1, 2)}
    taken = [name for part in stats for window in stored(root / part)[2]["clips"] for name in window]
    assert taken and not held.intersection(taken) and len(taken) == len(set(taken))
    heldout.check_clips(root)
    written = "".join(path.read_text() for path in root.rglob("*.json"))
    assert not any(f'"s{n}"' in written for n in range(4))  # the speaker field stays in memory
    other = tmp_path / "again"
    assert common_voice(other) == stats
    assert all(stored(root / part)[2] == stored(other / "common-voice" / part)[2] for part in stats)


def test_a_folder_with_one_held_clip_raises(tmp_path):
    common_voice(tmp_path)
    root = tmp_path / "common-voice"
    window = stored(root / "part-000")[2]["clips"][0][0]
    read_windows.held(root, [window])
    with pytest.raises(ValueError, match="1 held-out clips in training windows"):
        heldout.check_clips(root)
    with pytest.raises(ValueError, match="held-out clips"):  # and at build time, before anything is written
        read_windows.part(root / "new", [[(window, "文")]], decode, Sink())
    assert not (root / "new").exists()
    (root / "held.json").unlink()
    with pytest.raises(FileNotFoundError):
        heldout.check_clips(root)
