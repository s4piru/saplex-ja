"""The script that fetches a debug recording, with a stand-in for the volume of the provider."""

import sys
import types

import fetch_recording

FILES = {"20261208T200000Z-7/stereo.wav": [b"RIFF", b"data"], "20261208T200000Z-7/frames.json": [b"{}"]}


class Volume:
    def listdir(self, path):
        found = FILES if path != "/" else ["20261208T200000Z-7", "20261207T100000Z-3"]
        return [types.SimpleNamespace(path=name) for name in found]

    def read_file(self, path):
        return iter(FILES[path])


def test_the_script_lists_the_conversations_and_fetches_the_files_of_one(tmp_path, monkeypatch, capsys):
    modal = types.SimpleNamespace(Volume=types.SimpleNamespace(from_name=lambda name: {"saplex-debug": Volume()}[name]))
    monkeypatch.setitem(sys.modules, "modal", modal)
    fetch_recording.main()
    assert capsys.readouterr().out == "20261207T100000Z-3\n20261208T200000Z-7\n"  # the latest one last
    fetch_recording.main("20261208T200000Z-7", tmp_path)
    assert capsys.readouterr().out == "frames.json\nstereo.wav\n"
    assert (tmp_path / "20261208T200000Z-7" / "stereo.wav").read_bytes() == b"RIFFdata"
    assert (tmp_path / "20261208T200000Z-7" / "frames.json").read_bytes() == b"{}"
