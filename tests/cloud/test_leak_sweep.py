"""Tests of the leak sweep: `saplex.cloud.user_side.leaks`, `held_of` and `sources`, and `clean` of
`scripts/user_side.py` with its job."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.cloud import user_side
from saplex.eval import sets

# The clips that a set of `real` was replied from: its records speak them from the clip 1 on.
STORED = [
    {"file": f"clips/{k:06d}.wav", "voice": voice, "text": text, "speech": [0.2, 0.2 + seconds]}
    for k, (voice, text, seconds) in enumerate(
        [("cv-1", "雨です。", 1.0), ("cv-1", "明日は晴れです。", 2.4), ("cv-1", "何でも。", 1.0)]
        + [("cv-2", "明日は晴れです。", 2.4), ("cv-3", "雪です。", 1.0)]
    )
]
SINGLES = [["d1b-000000", "train", "cv-1"], ["d1b-000001", "train", "cv-1"], ["d1b-000002", "train", "cv-2"]]
SINGLES.append(["d1b-000003", "train", "cv-3"])
DIALOGUES = [["d3b-000000", "train", "cv-1"], ["d3b-000001", "train", "cv-2"], ["d3b-000002", "train", "cv-3"]]


def test_leaks_names_the_records_that_may_speak_a_held_recording_by_held_set():
    held = {
        "b4": [("cv-1", "明日は晴れです。", 2.45)],
        "sealed": [(None, "雪です。", 1.05)],
        "voices": [("cv-3", None, None)],
    }
    assert user_side.leaks(SINGLES, held, STORED, 1) == {
        "b4": {"d1b-000000"},  # the clip 1 + 0; cv-2 says the same text, and stays
        "sealed": {"d1b-000003"},
        "voices": {"d1b-000003"},
    }
    assert user_side.leaks(DIALOGUES, held, STORED, 1) == {
        "b4": {"d3b-000000"},
        "sealed": {"d3b-000002"},
        "voices": {"d3b-000002"},
    }
    before = {"b4": [("cv-1", "雨です。", 1.0)]}  # held, but before the clips of the set: not in it
    assert user_side.leaks(DIALOGUES, before, STORED, 1) == {"b4": set()}


def test_a_set_of_facts_holds_its_recordings_without_the_questions_it_asks():
    one = [
        {"text": "三時に来ます。", "role": "fact", "seconds": 2.0},
        {"text": "何時？", "role": "question", "seconds": 0.8},
    ]
    index = {
        "kind": "facts",
        "items": [{"clips": one}, {"clips": [{"text": "五時です。何時？", "role": "fact", "seconds": 4.0}]}],
    }
    assert user_side.held_of(index, 0.1, 0.4) == [
        (None, "三時に来ます。", 2.0),
        (None, "五時です。", pytest.approx(2.6)),
    ]
    e11 = {"kind": "e11", "items": [{"clips": [{"text": "何時？", "role": "question", "seconds": 0.8}]}]}
    assert user_side.held_of(e11, 0.1, 0.4) == [(None, "何時？", 0.8)]  # a recorded question of E11 is held


def test_a_head_record_comes_from_the_record_of_its_plan():
    plan = [{"folder": "/data/user-side/records/a-3b", "id": "d3b-000004"}, {"folder": "M7-A3/b/0", "id": "d3b-1"}]
    manifest = [["h-000001", "train", "cv-1"], ["h-000000", "train", "cv-2"]]
    assert user_side.sources(manifest, plan) == {
        "h-000001": ("M7-A3/b/0", "d3b-1"),
        "h-000000": ("/data/user-side/records/a-3b", "d3b-000004"),
    }


script = pytest.importorskip("user_side")  # needs the extra `cloud`


def built(tmp_path, monkeypatch):
    """The volumes of a sweep below `tmp_path`: a build of M7-B4, a sealed set and its variant, the clips of a fetch,
    a set of singles that names them, its dialogues that do not, an unfinished set, a folder of the runs, a head
    set and read-out windows."""
    runs, data = tmp_path / "runs", tmp_path / "data"
    uses = [{"kind": "real", "split": "dev", "voice": "cv-1", "text": "明日は晴れです。", "speech": [0.0, 2.45]}]
    uses += [{"kind": "real", "split": "train", "voice": "cv-1", "text": "明日は、晴れです", "speech": [0.0, 2.4]}]
    uses += [{"kind": "synthetic", "split": "dev", "voice": "u001", "text": "何でも。", "speech": [0.0, 1.0]}]
    (runs / "M7-B4" / "b1").mkdir(parents=True)
    (runs / "M7-B4" / "b1" / "uses.json").write_text(json.dumps(uses), encoding="utf-8")
    item = {
        "id": "s-0",
        "voice": "cv-s000",
        "clips": [{"file": "clips/s-0-0.wav", "text": "雪です。", "role": "statement"}],
        "checks": [],
    }
    index = {"name": "cer-common-voice-sealed", "kind": "cer", "group": "common-voice", "split": "sealed"}
    for name in ("cer-common-voice-sealed", "cer-common-voice-sealed-ns"):  # 1.2 s: 1 s of speech
        found = index | {"name": name, "variant": "ns" if name.endswith("-ns") else "plain", "items": [item]}
        sets.write(data / "sets" / name, found, {"clips/s-0-0.wav": np.zeros(28800, np.float32)})
    (data / "user-side" / "f1").mkdir(parents=True)
    (data / "user-side" / "f1" / "clips.json").write_text(json.dumps(STORED), encoding="utf-8")
    records = data / "user-side" / "records"
    for name, manifest in (("r1", SINGLES), ("r1-3b", DIALOGUES)):
        (records / name / "shards").mkdir(parents=True)
        made = {"manifest": manifest, "frames": [10] * len(manifest)}
        if name == "r1":
            made["said"] = {"clips": "f1", "first": 1}
        (records / name / "records.json").write_text(json.dumps(made), encoding="utf-8")
        (records / name / "shards" / "000000.tar").touch()
    (records / "r2").mkdir()  # no records.json yet
    (runs / "M7-C1" / "rep1").mkdir(parents=True)
    (runs / "M7-C1" / "rep1" / "said.json").write_text(json.dumps({"clips": "f1", "first": 1}), encoding="utf-8")
    (runs / "M7-A3" / "x" / "0").mkdir(parents=True)
    plain = {"manifest": [["s-1", "train", "u183"], ["s-2", "train", "u002"], ["s-3", "dev", "u183"]]}  # u183: sealed
    (runs / "M7-A3" / "x" / "0" / "records.json").write_text(json.dumps(plain), encoding="utf-8")
    (data / "head" / "h1-l1").mkdir(parents=True)
    heads = {"manifest": [["h-000000", "train", "cv-2"], ["h-000001", "train", "cv-1"]]}
    (data / "head" / "h1-l1" / "records.json").write_text(json.dumps(heads), encoding="utf-8")
    plan = [
        {"folder": str(records / "r1-3b"), "id": "d3b-000001"},
        {"folder": str(records / "r1-3b"), "id": "d3b-000000"},
    ]
    (runs / "M7-D1" / "h1").mkdir(parents=True)
    (runs / "M7-D1" / "h1" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (data / "read-windows" / "common-voice" / "part-0").mkdir(parents=True)
    windows = json.dumps(["明日は晴れです", "雪です。", "雨です。"], ensure_ascii=False)
    (data / "read-windows" / "common-voice" / "part-0" / "train.json").write_text(windows, encoding="utf-8")
    from saplex.cloud import head_data, read_windows

    for where, name, value in (
        (script.volume, "RUNS_MOUNT", str(runs)),
        (script.builds, "ROOT", str(data / "user-side")),
        (script.builds, "RECORDS", str(records)),
        (script, "SETS", str(data / "sets")),
        (head_data, "ROOT", str(data / "head")),
        (read_windows, "ROOT", str(data / "read-windows")),
        (sets, "USED", str(runs / "used.jsonl")),
        (script, "TASK", "M7-C8"),
    ):
        monkeypatch.setattr(where, name, value)
    for name in ("data", "runs"):
        monkeypatch.setattr(script, name, SimpleNamespace(commit=lambda: None))
    first = {"meta": SimpleNamespace(gen={"audio": "M7-C1/r0"})}  # composed again from the replies of r0
    monkeypatch.setattr(script.shards, "read_shard", lambda path: iter([first]))
    return runs, records


def test_the_sweep_finds_every_leak_by_folder_and_counts_the_trained_ones(tmp_path, monkeypatch):
    runs, records = built(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="no reply run for the sets r1-3b"):  # its records.json does not say
        script.clean_job.local("s0", {}, ["M7-A3/x/0"])
    made = script.clean_job.local("s1", {"r1": "rep1"}, ["M7-A3/x/0", str(records / "r1")])  # or of r1-3b's own run
    assert made["found"] == {
        str(records / "r1"): {"M7-B4/b1": ["d1b-000000"], "cer-common-voice-sealed": ["d1b-000003"]},
        str(records / "r1-3b"): {"M7-B4/b1": ["d3b-000000"], "cer-common-voice-sealed": ["d3b-000002"]},
        "M7-A3/x/0": {"heldout.json": ["s-1"]},
        str(tmp_path / "data" / "head" / "h1-l1"): {"their sources": ["h-000001"]},
    }
    said = json.loads((records / "r1-3b" / "records.json").read_text(encoding="utf-8"))["said"]
    assert said == {"clips": "f1", "first": 1}  # written where the records are, for the next sweep
    counts = json.loads((runs / "M7-C8" / "s1" / "clean.json").read_text(encoding="utf-8"))
    assert counts == made["counts"]
    assert counts["held"]["M7-B4/b1"] == 1 and counts["held"]["cer-common-voice-sealed"] == 1
    assert "cer-common-voice-sealed-ns" not in counts["held"] and counts["headers opened"] == 1
    assert counts["1b"] == {"M7-B4/b1": 1, "cer-common-voice-sealed": 0, "heldout.json": 0}
    assert counts["read windows"] == {"M7-B4/b1": 1, "cer-common-voice-sealed": 1, "heldout.json": 0}
    assert counts["unfinished"] == [str(records / "r2")]
    used = [json.loads(line) for line in (runs / "used.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(one["set"], one["gate"], one["run"]) for one in used][-1] == (
        "cer-common-voice-sealed",
        "leak",
        "M7-C8/s1",
    )
    assert len(used) == 2  # one read a sweep, never of a variant


def test_clean_writes_left_out_for_what_is_still_to_be_trained_and_never_exits_on_a_match(
    tmp_path, monkeypatch, capsys
):
    manifest = {"stages": {"2": {"data": "T"}, "3a": {"data": "T,A"}, "3b": {"data": "A,B"}}}
    (tmp_path / "mix.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = {"T": {"records": ["t0"], "why": "as stage 2 read it"}, "B": {"records": ["b0"], "why": "old"}}
    before["gone"] = {"records": ["g0"], "why": "old"}
    (tmp_path / "left_out.json").write_text(json.dumps(before), encoding="utf-8")
    found = {"T": {"b4": ["t1"]}, "A": {"b4": ["a1"], "cer": ["a1", "a2"]}, "N": {"cer": ["n1"]}, "B": {}}
    asked = []
    made = {"counts": {"1b": {"b4": 2}}, "found": found}
    monkeypatch.setattr(script, "clean_job", SimpleNamespace(remote=lambda *given: asked.append(given) or made))
    monkeypatch.setattr(script.rules, "LEFT_OUT", tmp_path / "left_out.json")
    monkeypatch.setattr(script, "TASK", "M7-C8")
    script.clean.info.raw_f(replies="r1=rep1,r2=rep2", manifest=str(tmp_path / "mix.json"))
    ((run, replies, named),) = asked
    assert replies == {"r1": "rep1", "r2": "rep2"} and named == ["A", "B", "T"]
    written = json.loads((tmp_path / "left_out.json").read_text(encoding="utf-8"))
    assert written == {
        "A": {"records": ["a1", "a2"], "why": f"clean M7-C8/{run}: 1 by b4, 2 by cer"},  # read by 3b too
        "N": {"records": ["n1"], "why": f"clean M7-C8/{run}: 1 by cer"},  # a folder that no stage reads yet
        "T": before["T"],  # stages 2 and 3a alone read it: as they began, its match counted
    }
    assert json.loads(capsys.readouterr().out) == made["counts"]
