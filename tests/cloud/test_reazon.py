import http.client
import io
import tarfile
import urllib.error

import pytest

from saplex.cloud import reazon


def test_the_names_of_the_files_are_those_of_the_loader_script():
    assert reazon.shard(0) == "data/000.tar" and reazon.shard(reazon.SHARDS - 1) == "data/073.tar"
    assert reazon.sentences("000/a.flac\t今日は晴れです。\n000/b.flac\tはい\n") == {
        "000/a.flac": "今日は晴れです。",
        "000/b.flac": "はい",
    }


def test_the_clips_of_an_archive_are_the_files_of_the_table(tmp_path):
    with tarfile.open(tmp_path / "000.tar", "w") as tar:
        for name, content in (("./000/a.flac", b"aa"), ("000/b.flac", b"b"), ("000/c.flac", b"ccc")):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    found = list(reazon.clips(tmp_path / "000.tar", {"000/a.flac", "000/c.flac", "001/d.flac"}))
    assert found == [("000/a.flac", b"aa"), ("000/c.flac", b"ccc")]


def test_a_dropped_download_starts_again_and_an_answer_of_the_server_is_final(tmp_path, monkeypatch):
    class Dropped(io.BytesIO):
        def read(self, *asked):
            raise http.client.IncompleteRead(b"par")

    answers = [Dropped(b"partial"), io.BytesIO(b"whole")]
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return answers.pop(0)

    monkeypatch.setattr(reazon.urllib.request, "urlopen", urlopen)
    reazon.fetch("tsv/medium.tsv", tmp_path / "table.tsv")
    assert (tmp_path / "table.tsv").read_bytes() == b"whole"
    assert asked == ["https://corpus.reazon-research.org/reazonspeech-v2/tsv/medium.tsv"] * 2

    def refused(url, timeout):
        asked.append(url)
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(reazon.urllib.request, "urlopen", refused)
    with pytest.raises(urllib.error.HTTPError):
        reazon.fetch("data/000.tar", tmp_path / "shard.tar")
    assert len(asked) == 3  # not asked again
