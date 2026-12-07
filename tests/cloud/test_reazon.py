import http.client
import io
import tarfile
import urllib.error
import urllib.request

import pytest

from saplex.cloud import reazon


def test_the_files_of_medium_are_the_first_archives_and_their_lines_of_the_table():
    assert reazon.shard(0) == "data/000.tar" and reazon.shard(reazon.SHARDS - 1) == "data/073.tar"
    lines = ["000/a.flac\t今日は晴れです。\n", "00a/b.flac\tはい\n", "00b/c.flac\tいいえ\n", "010/d.flac\tええ\n"]
    assert reazon.sentences(lines, 10, 2) == {"00a/b.flac": "はい", "00b/c.flac": "いいえ"}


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

    class Opener:
        answers = [Dropped(b"partial"), io.BytesIO(b"whole")]
        asked = []

        def open(self, request, timeout):
            self.asked.append((request.full_url, request.get_header("Authorization")))
            if not self.answers:
                raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)
            return self.answers.pop(0)

    monkeypatch.setattr(reazon.urllib.request, "build_opener", lambda handler: Opener())
    reazon.fetch("all.tsv", tmp_path / "table.tsv", "secret")
    assert (tmp_path / "table.tsv").read_bytes() == b"whole"
    assert Opener.asked == [(reazon.BASE + "all.tsv", "Bearer secret")] * 2
    with pytest.raises(urllib.error.HTTPError) as refused:
        reazon.fetch("data/000.tar", tmp_path / "shard.tar", "secret")
    assert len(Opener.asked) == 3 and "secret" not in str(refused.value)  # not asked again


def test_a_redirection_to_another_host_goes_without_the_token():
    request = urllib.request.Request(reazon.BASE + "data/000.tar", headers={"Authorization": "Bearer secret"})
    follow = reazon.Redirect().redirect_request
    there = follow(request, None, 302, "Found", {}, "https://cdn.example.org/data/000.tar?signed=1")
    here = follow(request, None, 302, "Found", {}, "https://huggingface.co/api/resolve-cache/000.tar")
    assert there.get_header("Authorization") is None and here.get_header("Authorization") == "Bearer secret"
