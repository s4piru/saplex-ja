"""Tests of `scripts/user_side.py` that need no provider: what its entry points start and print."""

import json
import time
from types import SimpleNamespace

import pytest
from test_tts_bakeoff import Job
from test_voice_bank import RATES, folder, heard

from saplex.cloud import voice_bank
from saplex.datagen import voices

user_side = pytest.importorskip("user_side")  # needs the extra `cloud`
CHAIN = json.dumps([{"step": "level", "dbfs": -20.0}, {"step": "opus", "kbps": 16}])


def test_a_run_needs_its_task(monkeypatch):
    with pytest.raises(SystemExit, match="run it with SAPLEX_TASK=M7-A3"):
        monkeypatch.setattr(user_side, "TASK", "M1-03")
        user_side.begin()


def test_summary_counts_the_utterances_that_are_heard_otherwise_by_step():
    level = json.dumps([{"step": "level", "dbfs": -30.0}])
    rows = [["M2-04/a", "d3b-000001", CHAIN, 0, 20], ["M2-04/a", "d3b-000002", CHAIN, 5, 20]]
    rows.append(["M2-04/a", "d3b-000003", level, 1, 10])
    assert user_side.summary(rows) == {
        "all": {"utterances": 3, "cer": 0.12, "above_gate": 1},
        "level": {"utterances": 3, "cer": 0.12, "above_gate": 1},
        "opus": {"utterances": 2, "cer": 0.125, "above_gate": 1},
    }


def test_process_spreads_the_sources_over_its_jobs_and_prints_the_cost_of_an_hour(monkeypatch, capsys):
    part = {"frames": [1125, 1125], "back": 2}  # 90 s each
    made = {"parts": {"M2-04/a": part}, "seconds": {"job": 180.0}, "device": "cuda", "peak": 2**31}
    first = Job(made)
    second = Job({"rows": [["M2-04/a", "d3b-000000", CHAIN, 1, 25]], "seconds": {"job": 60.0}})
    for name, job in (("TASK", "M7-A3"), ("process_job", first), ("heard_job", second)):
        monkeypatch.setattr(user_side, name, job)
    before = time.time()
    user_side.process.info.raw_f(data="M2-04/a,M4-01/b,M4-02/c", jobs=2, longest=8, minutes=20)
    options, (run, deadline, sources, count, longest, seed, sample) = first.asked[:2]
    assert (options["gpu"], options["timeout"], sources, count, longest, seed, sample) == (
        "L4",
        1200,
        [(0, "M2-04/a"), (2, "M4-02/c")],
        0,
        8,
        0,
        2,
    )
    assert first.asked[3][2] == [(1, "M4-01/b")] and first.asked[3][0] == run  # one run, the other job
    assert before + 1200 <= deadline <= time.time() + 1200 and second.asked[1] == (run, deadline)
    out = capsys.readouterr().out
    # 360 s of an L4 for 0.1 h of audio in two parts: $0.106, which is $1.06 an hour of audio.
    assert "2 of 3 parts, 4 records (4 read back), 0.10 h of audio, 360 s, $0.11, 2.0 GiB" in out
    assert "$1.057 an hour of audio" in out and '"cer": 0.04' in out and "heard in 60 s, $0.02" in out
    second.asked.clear()
    user_side.process.info.raw_f(kind="bargein", run="20261209T000000Z", sample=0)
    assert (
        first.asked[-1][0] == "20261209T000000Z" and [s for _, s in first.asked[-1][2]][0] == "M7-A4/20261207T033302Z"
    )
    assert second.asked == []


def test_reply_gives_the_job_the_clips_and_refuses_more_than_a_run_can_number(monkeypatch, capsys):
    result = {"dialogues": {"started": 3, "finished": 2}, "counts": {"agent": {"kept": 2}}, "seconds": {"job": 300.0}}
    job = Job(result)
    monkeypatch.setattr(user_side, "TASK", "M7-A3")
    monkeypatch.setattr(user_side, "reply_job", job)
    with pytest.raises(SystemExit, match="at most 10,000 clips a run"):
        user_side.reply.info.raw_f(clips="20261209T000000Z", count=10_001)
    user_side.reply.info.raw_f(clips="20261209T000000Z", first=100, count=50, minutes=10)
    options, (run, deadline, persona, code, clips, first, count) = job.asked
    assert options == {"timeout": 600} and (clips, first, count) == ("20261209T000000Z", 100, 50)
    assert persona == (user_side.CONFIGS / "persona_ja.txt").read_text(encoding="utf-8") and len(code) == 40
    assert "300 s, $0.53" in capsys.readouterr().out  # an H200 with 8 cores and 128 GiB


def test_real_has_the_agent_say_the_replies_and_gives_the_last_job_what_passed(tmp_path, monkeypatch, capsys):
    scripts = folder(tmp_path, 3)
    (scripts / "said.json").write_text(json.dumps({"clips": "20261209T000000Z", "first": 0}), encoding="utf-8")
    rows = [row | {"target": "", "yomi": ""} for row in voice_bank.lines(scripts, 10**9)]
    replies = [row for row in rows if row["role"] == "agent"]
    agent = voice_bank.voice("a", 0, voices.AGENT)
    cells = [voice_bank.cell("line", agent, 1, replies)]
    clips, found = heard([agent], cells, rows, RATES, {}, ("line/a000/0001-03",))
    passing = [clip["file"] for clip in clips if clip["cell"] == "line" and "0001-03" not in clip["file"]]
    said = {"run": "run1", "clips": clips, "gpu": "NVIDIA L4", "seconds": {"job": 60.0}}
    aligned = {"rows": [{"file": file, "kana": [], "spans": [[0, 1]]} for file in passing], "seconds": {"job": 10.0}}
    one = {"groups": 5, "dropped": {}, "rights": ["common-voice-27.0-ja"], "frames": [250, 250], "back": 2}
    made = {"sets": {"run1": one | {"bytes": 2_000_000}}, "exchanges": 5, "seconds": {"job": 30.0}, "device": "cuda"}
    jobs = [Job(said), Job({"rows": found, "seconds": {"job": 20.0}}), Job(aligned), Job(made)]
    monkeypatch.setattr(user_side.bake, "synthesize_job", jobs[0])
    monkeypatch.setattr(user_side, "hear_job", jobs[1])
    monkeypatch.setattr(user_side.bake, "second_job", jobs[2])
    monkeypatch.setattr(user_side, "real_job", jobs[3])
    monkeypatch.setattr(user_side, "TASK", "M7-A3")
    monkeypatch.setattr(user_side.bake, "left", lambda run, name: None)
    monkeypatch.setattr(user_side, "begin", lambda: "run1")
    user_side.real.info.raw_f(scripts=str(scripts), times=2, minutes=20)
    _, (_, _, spoke, planned, _) = jobs[0].asked
    assert jobs[1].asked[1][0] == "run1" and jobs[1].asked[1][3] == user_side.tts_bakeoff.asked(rows, clips)
    assert [who["id"] for who in spoke] == ["a000"] and planned == cells  # the agent alone speaks: the users are clips
    assert sorted(clip["file"] for clip in jobs[2].asked[1][3]) == sorted(passing)
    options, (run, _, deadline, link, lines, voice, by_row, words, spans, times, seed, source) = jobs[3].asked
    assert (options["gpu"], run, voice, times, seed, source) == ("L4", "run1", "a000", 2, 0, "")
    assert link == {"clips": "20261209T000000Z", "first": 0} and lines == rows
    assert set(by_row) == {row["id"] for row in replies} - {"0001-03"}
    assert by_row["0000-01"]["file"] == "run1/line/a000/0000-01.wav" in words
    assert spans == {f"run1/{file}": [[0, 1]] for file in passing}
    out = capsys.readouterr().out
    assert "6 replies, 5 clips pass their gates" in out and "120 s for the four jobs, $0.04 at list price" in out
    assert "run1: 2 records of 5 (2 read back), 0.01 h" in out
    monkeypatch.setattr(user_side.bake, "left", lambda run, name: aligned)  # a run that was aligned before
    for job in jobs:
        job.asked.clear()
    user_side.real.info.raw_f(scripts=str(scripts), run="run1")
    assert jobs[0].asked[1][0] == jobs[1].asked[1][0] == jobs[3].asked[1][0] == "run1" and jobs[2].asked == []
    # Composed again from the replies of a finished run of another task: nothing is made, heard or timed again.
    stored = {"synthesis": said, "recognition": {"rows": found, "seconds": {"job": 20.0}}, "alignment": aligned}
    monkeypatch.setattr(user_side.bake, "stored", lambda run, name: stored[name] if run == "old" else None)
    monkeypatch.setattr(user_side.bake, "SOURCE", "M7-A3")
    monkeypatch.setattr(user_side, "begin", lambda: "run2")
    for job in jobs:
        job.asked.clear()
    user_side.real.info.raw_f(scripts=str(scripts), times=2, again="old")
    assert jobs[0].asked == jobs[1].asked == jobs[2].asked == []
    _, (run, *_, by_row, words, spans, times, seed, source) = jobs[3].asked
    assert (run, times, seed, source) == ("run2", 2, 0, "M7-A3")
    assert by_row["0000-01"]["file"] == "old/line/a000/0000-01.wav" in words and set(spans) == {
        f"old/{file}" for file in passing
    }


def test_manifest_counts_the_training_records_of_every_folder_and_writes_what_data_takes(tmp_path, monkeypatch):
    def read_file(path):
        rows = [[f"d3b-{n:06d}", "train", "u001"] for n in range(20)] + [["d3b-900000", "dev", "u185"]]
        return [json.dumps({"manifest": rows, "frames": [450] * 21}).encode()]  # 36 s each

    parts = [SimpleNamespace(path=f"M7-A3/{kind}/{n:03d}") for kind in ("p1", "p2", "p3", "p4") for n in range(2)]
    monkeypatch.setattr(user_side, "TASK", "M7-A3")
    monkeypatch.setattr(user_side.runs, "read_file", read_file)
    monkeypatch.setattr(user_side.data, "read_file", read_file)
    monkeypatch.setattr(user_side.runs, "listdir", lambda run: [p for p in parts if p.path.startswith(run + "/")])
    out = tmp_path / "mix.json"
    processed = "single=p1,dialogues=p2,bargein=p3,backchannel=p4"
    user_side.manifest.info.raw_f(processed=processed, real="single=r1,dialogues=r1-3b+r2-3b", out=str(out))
    made = json.loads(out.read_text(encoding="utf-8"))
    assert made["pools"]["single"]["real"] == {"folders": 1, "records": 20, "hours": 0.2}
    assert made["pools"]["single"]["processed"]["folders"] == 2 and "real" not in made["pools"]["bargein"]
    assert "/data/user-side/records/r1" in made["stages"]["2"]["data"].split(",")
    assert made["stages"]["4b"]["data"].startswith(made["stages"]["4a"]["data"])


def test_survey_counts_the_pauses_and_the_silences_by_stage_and_pool_and_the_onsets_by_sound(
    tmp_path, monkeypatch, capsys
):
    one = {"records": 2, "turns": 5, "pauses": [[7, True], [30, False]], "quiet": [0, 6, 20, 13, 40]}
    one["onsets"] = {"audio": [["user_turn", 0], ["barge_in", 1]], "wave": [["user_turn", 0]], "codes": []}
    folders = ["M2-04/a", "M7-A3/p/000", "/data/user-side/records/r-3b"]
    job = Job({folder: one for folder in folders})
    monkeypatch.setattr(user_side, "TASK", "M7-C1")
    monkeypatch.setattr(user_side, "survey_job", job)
    stages = {"3b": {"data": ",".join(folders)}, "4a": {"data": ",".join([*folders, "M2-04/a"])}}
    (tmp_path / "mix.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    user_side.survey.info.raw_f(manifest=str(tmp_path / "mix.json"), stages="3b,4a")
    assert job.asked[0][1:] == (sorted(folders), 20, 2)  # every folder once, whatever reads it
    lines = capsys.readouterr().out.splitlines()
    counts = {"records": 2, "turns": 5, "paused": 2, "1.0 s or more": 1, "not held": 1}
    counts |= {"silence 0.4-1.0 s": 1, "silence 1.0-2.5 s": 2, "silence longer": 1}
    assert lines[0] == "3b plain " + json.dumps(counts) and lines[1].startswith("3b processed ")
    assert lines[3] == "4a plain " + json.dumps({key: 2 * value for key, value in counts.items()})  # read twice
    assert lines[6] == "audio [(('barge_in', 1), 3), (('user_turn', 0), 3)]" and lines[-1].startswith("run 2026")


def test_natural_gives_the_job_its_split_and_the_clips_to_look_at_and_prints_the_cost(monkeypatch, capsys):
    job = Job({"run": "r", "split": "dev", "turns": 50, "counts": {}, "lengths": {}, "seconds": {"job": 600.0}})
    monkeypatch.setattr(user_side, "TASK", "M7-C1")
    monkeypatch.setattr(user_side, "natural_job", job)
    user_side.natural.info.raw_f(split="dev", clips="", parts=2, windows=500, most=60, gpu="L4", minutes=30)
    options, (run, deadline, split, clips, parts, windows, most) = job.asked
    assert options["gpu"] == "L4" and options["timeout"] == 1800 and deadline > time.time()
    assert (split, clips, parts, windows, most) == ("dev", [], 2, 500, 60)
    assert '"usd"' in capsys.readouterr().out
