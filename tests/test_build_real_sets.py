"""Tests of `scripts/build_real_sets.py` that need no provider: what the entry points start and print."""

import json
import time

import pytest

build_real_sets = pytest.importorskip("build_real_sets")  # needs the extra `cloud`, which make setup does not install


class Job:  # in the place of a cloud function
    def __init__(self, result):
        self.result, self.spawned = result, []

    def with_options(self, timeout):
        self.timeout = timeout
        return self

    def spawn(self, *arguments):
        self.spawned.append(arguments)
        return self

    def get(self):
        return self.result


def test_archives_prints_what_training_read_and_what_of_medium_is_left(monkeypatch, capsys):
    # The runs kept nine clips of ten of the archives 0 to 115 but 7, and one of ten of archive 7 and of the others.
    kept = {number: [10, 1 if number == 7 or number > 115 else 9] for number in range(120)}
    trained = {"M4-03/c": ["1a", "20261205T215042Z,M4-03/a"], "M4-03/d": ["1b", "M4-03/b"], "M4-03/e": ["1a", "x"]}
    job = Job({"folders": {"M4-03/a": 90, "M4-03/b": 5}, "trained": trained, "archives": kept})
    monkeypatch.setattr(build_real_sets, "archives_job", job)
    build_real_sets.archives.info.raw_f(tasks="M2-05,M4-03", minutes=5)
    lines = capsys.readouterr().out.splitlines()
    assert job.spawned == [(["M2-05", "M4-03"],)] and job.timeout == 300
    assert lines[0] == "sentences of windows that the runs kept: {'M4-03/a': 90, 'M4-03/b': 5}"
    assert lines[1] == "M4-03/c trained on 20261205T215042Z,M4-03/a"
    assert lines[2] == f"120 archives, read: {[n for n in range(116) if n != 7]}"
    assert lines[3] == "share of the clips whose sentence was kept: at least 0.900 in these, at most 0.100 in another"
    assert lines[4] == "archives of `medium` that no run has read: [7]"


def test_common_voice_starts_one_job_with_the_sizes_and_prints_its_numbers(monkeypatch, capsys):
    job = Job({"run": "x", "sets": {"cer-common-voice-dev": {"items": 5}}, "seconds": 600.0})
    monkeypatch.setattr(build_real_sets, "common_voice_job", job)
    build_real_sets.common_voice.info.raw_f(talks=2, facts=6, clips=5, root="sets-pilot", minutes=40)
    head, *body, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, sizes, root, questions),) = job.spawned
    assert head == f"run {run_id}: at most $0.21 at list price" and job.timeout == 2400
    assert sizes == {"talks": 2, "facts": 6, "clips": 5} and root == "sets-pilot"
    assert time.time() + 2390 < deadline <= time.time() + 2400
    assert json.loads("\n".join(body)) == job.result and last == "$0.05"


def test_check_prints_what_the_sets_on_the_volume_hold(monkeypatch, capsys):
    job = Job({"cer-common-voice-dev": {"items": 200, "clips": 200, "wrong": 0, "fast": 3}})
    monkeypatch.setattr(build_real_sets, "stored_job", job)
    build_real_sets.check.info.raw_f(root="sets")
    assert json.loads(capsys.readouterr().out) == job.result and job.spawned == [("sets",)]


def test_prune_rewrites_a_stored_fact_index_keeps_the_old_one_and_the_clips(monkeypatch, tmp_path):
    from saplex.cloud.real_sets import KINDS, details

    monkeypatch.setattr(build_real_sets, "data", type("Data", (), {"commit": lambda self: None})())
    folder, questions = tmp_path / "facts-common-voice-dev", {kind: ["何でしたか。"] * 3 for kind in KINDS}
    (folder / "clips").mkdir(parents=True)
    items = [
        {
            "id": f"{folder.name}-{k:03d}",
            "voice": "cv-d000",
            "clips": [{"file": f"clips/{folder.name}-{k:03d}-0.wav", "text": text + "何でしたか。", "role": "fact"}],
            "checks": [{"turn": 0, **details(text)[0], "distance": "same"}],
        }
        for k, text in enumerate(["日本語の誤りを指摘する", "大阪は遠い。", "集合は五時です。"])
    ]
    index = {"name": folder.name, "kind": "facts", "group": "common-voice", "split": "dev", "variant": "plain"}
    index["items"] = items
    (folder / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    clips = [folder / clip["file"] for item in index["items"] for clip in item["clips"]]
    for clip in clips:
        clip.write_bytes(b"x")
    dropped = build_real_sets.prune_job.local("a", str(tmp_path), questions)
    assert dropped == {folder.name: [f"{folder.name}-000"]}
    assert json.loads((folder / "index-a.json").read_text(encoding="utf-8")) == index
    assert len(json.loads((folder / "index.json").read_text(encoding="utf-8"))["items"]) == 2
    assert all(clip.exists() for clip in clips) and json.loads((tmp_path / "runs" / "a").read_text()) == dropped
    assert build_real_sets.prune_job.local("b", str(tmp_path), questions) == {folder.name: []}
    assert not (folder / "index-b.json").exists()


def test_prune_starts_one_job_and_prints_the_dropped_ids(monkeypatch, capsys):
    job = Job({"facts-common-voice-dev": ["facts-common-voice-dev-008"]})
    monkeypatch.setattr(build_real_sets, "prune_job", job)
    build_real_sets.prune.info.raw_f(root="sets")
    ((run_id, root, questions),) = job.spawned
    assert root == "sets" and sorted(questions) == ["name", "number", "time"]
    assert json.loads(capsys.readouterr().out) == job.result


def test_common_voice_does_not_build_over_stored_sets(monkeypatch, tmp_path):
    (tmp_path / "sets" / "x").mkdir(parents=True)
    (tmp_path / "sets" / "x" / "index.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(build_real_sets.commonvoice, "MOUNT", str(tmp_path))
    with pytest.raises(FileExistsError, match="--root"):
        build_real_sets.common_voice_job.local("a", time.time() + 60, {}, "sets", {})
    assert not (tmp_path / "sets" / "runs").exists()  # nothing claimed, nothing downloaded
