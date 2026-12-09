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


def test_an_archive_that_a_run_has_read_has_its_sentences_among_those_that_the_runs_kept():
    lines = ["000/a.flac\tはい\n", "000/b.flac\t今日は晴れです。\n", "073/c.flac\tええ\n"]
    lines += ["074/d.flac\tはい\n", "074/e.flac\t明日は雨です。\n", "074/f.flac\t\n"]
    assert reazon.read(lines, {"はい", "今日は晴れです。", "ええ"}) == {0: [2, 2], 0x73: [1, 1], 0x74: [3, 1]}


def test_the_clips_of_an_archive_are_the_files_of_the_table(tmp_path):
    with tarfile.open(tmp_path / "000.tar", "w") as tar:
        for name, content in (("./000/a.flac", b"aa"), ("000/b.flac", b"b"), ("000/c.flac", b"ccc")):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    found = list(reazon.clips(tmp_path / "000.tar", {"000/a.flac", "000/c.flac", "001/d.flac"}))
    assert found == [("000/a.flac", b"aa"), ("000/c.flac", b"ccc")]


def test_a_dropped_or_failed_download_starts_again_and_a_refusal_is_final(tmp_path, monkeypatch):
    class Answer(io.BytesIO):
        headers = {"Content-Length": "5"}

    class Dropped(Answer):
        def read(self, *asked):
            raise http.client.IncompleteRead(b"par")

    class Opener:
        answers = [
            Dropped(b"partial"),
            Answer(b"who"),
            Answer(b"whole"),
            502,
            Answer(b"again"),
            403,
            *[502] * reazon.TRIES,
        ]
        asked = []

        def open(self, request, timeout):
            self.asked.append((request.full_url, request.get_header("Authorization")))
            answer = self.answers.pop(0)
            if isinstance(answer, int):
                raise urllib.error.HTTPError(request.full_url, answer, "refused", {}, None)
            return answer

    monkeypatch.setattr(reazon.urllib.request, "build_opener", lambda handler: Opener())
    reazon.fetch("all.tsv", tmp_path / "table.tsv", "secret")
    assert (tmp_path / "table.tsv").read_bytes() == b"whole"
    assert Opener.asked == [(reazon.BASE + "all.tsv", "Bearer secret")] * 3  # dropped, cut short, whole
    reazon.fetch("all.tsv", tmp_path / "table.tsv", "secret")  # a failure of the server, then the file
    assert (tmp_path / "table.tsv").read_bytes() == b"again" and len(Opener.asked) == 5
    with pytest.raises(RuntimeError, match="data/000.tar: HTTP 403"):
        reazon.fetch("data/000.tar", tmp_path / "shard.tar", "secret")
    assert len(Opener.asked) == 6  # not asked again
    with pytest.raises(RuntimeError, match="data/000.tar: HTTP 502"):
        reazon.fetch("data/000.tar", tmp_path / "shard.tar", "secret")
    assert len(Opener.asked) == 6 + reazon.TRIES


def test_a_redirection_to_another_host_goes_without_the_token():
    request = urllib.request.Request(reazon.BASE + "data/000.tar", headers={"Authorization": "Bearer secret"})
    follow = reazon.Redirect().redirect_request
    there = follow(request, None, 302, "Found", {}, "https://cdn.example.org/data/000.tar?signed=1")
    here = follow(request, None, 302, "Found", {}, "https://huggingface.co/api/resolve-cache/000.tar")
    assert there.get_header("Authorization") is None and here.get_header("Authorization") == "Bearer secret"
