"""Tests of `scripts/head_data.py` that need no provider: what its entry points start and print."""

import json
import time
from pathlib import Path

import pytest
import tomllib
from test_tts_bakeoff import Job

head_data = pytest.importorskip("head_data")  # needs the extra `cloud`

TIMING = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text("utf-8"))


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
    head_data.write.info.raw_f(manifest=str(manifest), count=6, minutes=20)
    options, (run, attempt, deadline, persona, names, count, seed, after) = job.asked[:2]
    assert options == {"timeout": 1200} and before + 1080 <= deadline <= time.time() + 1080
    assert names == ["M1-10/a", "/data/user-side/records/b", "M2-04/c"] and (count, seed, after) == (6, 0, [])
    assert persona.startswith("あなた") or len(persona) > 20
    out = capsys.readouterr().out
    assert f"run {run}: 3 folders, at most $2.05 at" in out and f"Run `{run}`: 360 s, $0.61 at" in out
    head_data.write.info.raw_f(manifest=str(manifest), folders="M7-B4/r/train-000,M7-B4/r/train-001", minutes=20)
    assert job.asked[3][4] == ["M7-B4/r/train-000", "M7-B4/r/train-001"]  # the folders themselves
    head_data.write.info.raw_f(folders="/data/user-side/records/b", after="r1,r2", minutes=20)
    assert job.asked[5][7] == ["r1", "r2"]


def test_write_job_leaves_out_the_source_records_of_the_runs_after(monkeypatch, tmp_path):
    monkeypatch.setattr(head_data, "TASK", "M7-D2")
    monkeypatch.setattr(head_data.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(head_data.volume, "claim", lambda marker, commit: None)
    monkeypatch.setattr(head_data.side, "table", lambda name: TIMING)
    for run, ids in (("r1", ["d-1", "d-2"]), ("r2", ["d-3"])):
        (tmp_path / "M7-D2" / run).mkdir(parents=True)
        plans = [{"folder": "/data/user-side/records/b", "id": one} for one in ids]
        (tmp_path / "M7-D2" / run / "plan.json").write_text(json.dumps(plans), encoding="utf-8")
    asked = []
    monkeypatch.setattr(head_data.builds, "write", lambda *args: asked.append(args) or {})
    head_data.write_job.local(
        "r3", "try", time.time() + 60, "persona", ["/data/user-side/records/b"], 9, 1, ["r1", "r2"]
    )
    (*_, timing, taken), folder = asked[0], "/data/user-side/records/b"
    assert taken == {(folder, "d-1"), (folder, "d-2"), (folder, "d-3")} and timing == TIMING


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
    head_data.build.info.raw_f(run="scripts", audio="audio", labels="labels", alone=1.0, tag="c1", minutes=10)
    assert job.asked[9][0] == "scripts-labels-c1"  # the same plan again, as a set of its own


def test_build_job_refuses_the_parts_of_a_build_that_was_started_with_other_turns(monkeypatch, tmp_path):
    monkeypatch.setattr(head_data.builds, "ROOT", str(tmp_path / "head"))
    monkeypatch.setattr(head_data.volume, "RUNS_MOUNT", str(tmp_path / "runs"))
    monkeypatch.setattr(head_data.volume, "claim", lambda marker, commit: None)
    monkeypatch.setattr(head_data.side, "table", lambda name: TIMING if name == "timeline" else None)
    out = tmp_path / "head" / "scripts-labels"
    told = {"run": "scripts", "audio": "audio", "seed": 0, "selves": [[0, 1]], "se_offset": TIMING["se_offset"]}
    head_data.builds.started(out / "build.json", told, out / "shards")
    (out / "shards").mkdir()
    with pytest.raises(ValueError, match="build.json"):  # the same set name, another choice of --margin or --alone
        head_data.build_job.local("scripts-labels", "try", time.time() + 60, "scripts", "audio", [(0, 1), (4, 0)], 0)
    monkeypatch.setattr(head_data.side, "device", lambda: "cpu")
    with pytest.raises(FileNotFoundError, match="plan.json"):  # the same start goes on: to its plan, not here
        head_data.build_job.local("scripts-labels", "try", time.time() + 60, "scripts", "audio", [(0, 1)], 0)
    low, middle, high = TIMING["se_offset"]["clear"]
    later = TIMING | {"se_offset": TIMING["se_offset"] | {"clear": [low, middle, high + 1]}}  # a frame wider
    monkeypatch.setattr(head_data.side, "table", lambda name: later)
    with pytest.raises(ValueError, match="build.json"):  # the same set, another timeline: a new set (`--tag`)
        head_data.build_job.local("scripts-labels", "try", time.time() + 60, "scripts", "audio", [(0, 1)], 0)
    assert json.loads((out / "build.json").read_text(encoding="utf-8")) == told


def test_served_checks_the_dev_fact_items_against_the_measure_and_prints_what_differs(monkeypatch, capsys):
    rows = [{"id": "a", "pauses": 1, "same": True, "tokens": 9, "stored": 9, "stopped": [4]}]
    rows += [{"id": "b", "pauses": 2, "same": False, "tokens": 7, "stored": 8, "stopped": [3, 12]}]
    rows += [{"id": "c", "pauses": 0, "same": True, "tokens": 2, "stored": 2, "stopped": []}]
    job = Job({"items": rows, "seconds": 300.0})
    monkeypatch.setattr(head_data, "served_job", job)
    monkeypatch.setattr(head_data.side, "TASK", "M7-D2")
    head_data.served.info.raw_f(minutes=15)
    options, (run, attempt, deadline, persona, names, measured) = job.asked[:2]
    assert options == {"timeout": 900} and names == ["facts-dev-voices", "facts-common-voice-dev"]
    assert measured == "M7-D1/20261210T052200Z"
    out = capsys.readouterr().out
    assert "with a pause: 1 of 2 the same;" in out and "[('b', 7, 8)]" in out and "[3, 4, 12]" in out
    assert "without a pause: 1 of 1 the same;" in out


def test_users_speaks_a_statement_and_its_question_in_one_voice_and_keeps_the_pairs_that_pass(monkeypatch, capsys):
    import fresh_questions

    saved, asked = {}, []

    def synthesize(run, names, uses, lines, seed, parts, chunk, batch, minutes, spent):
        asked.append((uses, lines))
        spent["L4"] += 3600
        return {use["id"]: {"run": f"{run}-b1", "file": f"line/{use['voice']}/{use['id']}.wav"} for use in uses[1:]}

    monkeypatch.setattr(fresh_questions, "evaluation", lambda: {"keys": [], "frames": [], "whole": set()})
    monkeypatch.setattr(fresh_questions, "synthesize", synthesize)
    monkeypatch.setattr(fresh_questions, "save", lambda run, name, value: saved.update({name: value}))
    monkeypatch.setattr(head_data, "TASK", "M7-D2")
    monkeypatch.setattr(head_data.side, "TASK", "M7-D2")
    head_data.users.info.raw_f(count=3, voices_count=4, minutes=10)
    (uses, lines), records = asked[0], saved["turns.json"]["records"]
    assert [use["id"] for use in uses] == [f"k00000{n}-0-{k}" for n in range(3) for k in (0, 1)]
    assert [lines[use["id"]]["voice"] for use in uses[::2]] == [lines[use["id"]]["voice"] for use in uses[1::2]]
    assert lines["k000000-0-1"]["details"] == [] and lines["k000000-0-0"]["details"]
    assert [one["id"] for one in records] == ["k000001-0", "k000002-0"]  # the first statement did not pass
    run = records[0]["files"][0].split("/")[1].removesuffix("-b1")
    assert records[0]["files"] == [f"M7-D2/{run}-b1/line/{records[0]['voice']}/k000001-0-{k}.wav" for k in (0, 1)]
    assert set(saved["turns.json"]["cfg"]) == {"processed", "real"} and records[0]["kind"] in ("plain", "processed")
    assert "2 of 3 records" in capsys.readouterr().out
