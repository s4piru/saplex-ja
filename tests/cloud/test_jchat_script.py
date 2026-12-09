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
