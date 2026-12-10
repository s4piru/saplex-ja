"""Tests of `scripts/head_data.py` that need no provider: what its entry points start and print."""

import json
import time

import pytest
from test_tts_bakeoff import Job

head_data = pytest.importorskip("head_data")  # needs the extra `cloud`


class Store:
    """In the place of the volume of the runs: `labels.json` of a run."""

    def read_file(self, path):
        assert path == "M7-D2/labels/labels.json"
        return [json.dumps({"turns": [[0, 1, 2.0, 2.2, 9], [4, 0, 1.0, 3.0, 12]]}).encode()]


def test_write_takes_the_folders_of_the_stages_once_and_bounds_the_job(monkeypatch, capsys, tmp_path):
    stages = {"2": {"data": "M1-10/a,/data/user-side/records/b"}, "3b": {"data": "M2-04/c"}}
    manifest = tmp_path / "mix.json"
    manifest.write_text(json.dumps({"stages": stages}), encoding="utf-8")
    seconds = {"load": 100.0, "hear": 200.0, "read": 60.0}
    job = Job({"records": 6, "seconds": seconds})
    monkeypatch.setattr(head_data, "write_job", job)
    monkeypatch.setattr(head_data, "TASK", "M7-D2")
    monkeypatch.setattr(head_data.side, "TASK", "M7-D2")
    before = time.time()
    head_data.write.info.raw_f(manifest=str(manifest), count=6, compare=2, minutes=20)
    options, (run, attempt, deadline, persona, names, count, seed, compare) = job.asked[:2]
    assert options == {"timeout": 1200} and before + 1080 <= deadline <= time.time() + 1080
    assert names == ["M1-10/a", "/data/user-side/records/b", "M2-04/c"] and (count, seed, compare) == (6, 0, 2)
    assert persona.startswith("あなた") or len(persona) > 20
    out = capsys.readouterr().out
    assert f"run {run}: 3 folders, at most $2.05 at" in out and f"Run `{run}`: 360 s, $0.61 at" in out
    head_data.write.info.raw_f(manifest=str(manifest), folders="M7-B4/r/train-000,M7-B4/r/train-001", minutes=20)
    assert job.asked[3][4] == ["M7-B4/r/train-000", "M7-B4/r/train-001"]  # the folders themselves


def test_build_names_the_set_after_its_labels_and_gives_the_turns_below_the_margin(monkeypatch, capsys):
    made = {"counts": {"kept": 2}, "frames": 4500, "seconds": 100.0, "device": "cuda"}
    job = Job(made)
    monkeypatch.setattr(head_data, "build_job", job)
    monkeypatch.setattr(head_data, "runs", Store())
    monkeypatch.setattr(head_data, "TASK", "M7-D2")
    head_data.build.info.raw_f(run="scripts", audio="audio", labels="labels", margin=0.5, minutes=10)
    options, (name, attempt, deadline, run, audio, selves, seed) = job.asked[:2]
    assert (options["gpu"], options["timeout"]) == ("L4", 600)
    assert (name, run, audio, selves, seed) == ("scripts-labels", "scripts", "audio", [(0, 1)], 0)
    assert "Set `scripts-labels`: 0.10 h, 100 s on cuda" in capsys.readouterr().out
    head_data.build.info.raw_f(run="scripts", audio="audio", minutes=10)
    assert job.asked[3][0] == "scripts" and job.asked[3][5] == []
    head_data.build.info.raw_f(run="scripts", audio="audio", labels="labels", margin=9.0, alone=2.5, minutes=10)
    assert job.asked[5][5] == [(0, 1)]  # the loss without the script too
    head_data.build.info.raw_f(run="scripts", audio="audio", labels="labels", alone=2.5, minutes=10)
    assert job.asked[7][5] == [(0, 1)]  # by that loss alone, though the script lowers it (decision 0114)


def test_build_job_refuses_the_parts_of_a_build_that_was_started_with_other_turns(monkeypatch, tmp_path):
    monkeypatch.setattr(head_data.builds, "ROOT", str(tmp_path / "head"))
    monkeypatch.setattr(head_data.volume, "RUNS_MOUNT", str(tmp_path / "runs"))
    monkeypatch.setattr(head_data.volume, "claim", lambda marker, commit: None)
    out = tmp_path / "head" / "scripts-labels"
    told = {"run": "scripts", "audio": "audio", "seed": 0, "selves": [[0, 1]]}
    head_data.builds.started(out / "build.json", told, out / "shards")
    (out / "shards").mkdir()
    with pytest.raises(ValueError, match="build.json"):  # the same set name, another choice of --margin or --alone
        head_data.build_job.local("scripts-labels", "try", time.time() + 60, "scripts", "audio", [(0, 1), (4, 0)], 0)
    assert json.loads((out / "build.json").read_text(encoding="utf-8")) == told
