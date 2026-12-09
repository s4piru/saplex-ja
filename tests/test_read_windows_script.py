"""Tests of `scripts/read_windows.py` that need no provider."""

import pytest

read_windows = pytest.importorskip("read_windows")  # needs the extra `cloud`


class Archives:
    def starmap(self, calls):
        self.calls = calls
        for _, number in calls:
            yield {"archive": f"{number:03x}", "windows": 10, "left out": 0, "hours": 8.0, "took": 600.0}


def test_main_starts_an_archive_in_each_container_and_adds_up(monkeypatch, capsys):
    job = Archives()
    monkeypatch.setattr(read_windows, "reazon_job", job)
    read_windows.main.info.raw_f(archives="1,2", minutes=30)
    head, *_, last = capsys.readouterr().out.splitlines()
    rate = read_windows.price()
    assert [number for _, number in job.calls] == [1, 2]
    assert head == f"2 archives on CPU: at most ${2 * 1800 * rate:.2f} at list price"
    assert last == f"16.00 h, ${1200 * rate:.2f}"
