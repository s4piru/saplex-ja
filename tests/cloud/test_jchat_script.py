"""Tests of `scripts/jchat.py` that need no provider."""

import pytest

jchat = pytest.importorskip("jchat")  # needs the extra `cloud`


class Archives:
    """In the place of the cut job: a part that an earlier start finished gives its stored counts, without `chars`."""

    def starmap(self, calls):
        yield {"archive": "podcast-00000", "windows": {"train": 2}, "seconds": {"train": 30.0}, "took": 60.0}
        yield {
            "archive": "podcast-00001",
            "windows": {"train": 1},
            "seconds": {"train": 9.0},
            "chars": {"train": 40},
            "took": 30.0,
        }


def test_a_part_that_was_done_before_has_no_chars_and_still_adds_up(monkeypatch, capsys):
    monkeypatch.setattr(jchat, "archive_job", Archives())
    jchat.main.info.raw_f(archives="podcast:0,podcast:1", hours=1.0, minutes=10)
    out = capsys.readouterr().out
    assert '"chars:train": 40' in out and '"windows:train": 3' in out


class Folders:
    def remote(self):
        return ["heldout/dev/podcast-00018", "windows/podcast-00001"], ["windows/podcast-00050"]


class Retexts:
    """In the place of the rewrite job: the counts of each chunk of parts, and whether it was asked to write."""

    def map(self, chunks, kwargs):
        self.dry = kwargs["dry"]
        for chunk in chunks:
            if chunk:
                yield {"parts": 1, "texts": 10, "changed": 4, "empty": 1, "begin": 0, "end": 6}


def test_retext_is_dry_unless_asked_and_names_the_half_written_parts(monkeypatch, capsys):
    job = Retexts()
    monkeypatch.setattr(jchat, "folders_job", Folders())
    monkeypatch.setattr(jchat, "retext_job", job)
    jchat.retext.info.raw_f()
    out = capsys.readouterr().out
    assert job.dry and out.startswith("dry, nothing written: 2 parts, 8 of 20 texts changed, 2 empty, 0 begin and 12")
    assert "skipped (no meta.json): windows/podcast-00050" in out
    jchat.retext.info.raw_f(dry=False)
    assert not job.dry and capsys.readouterr().out.startswith("written: 2 parts")
