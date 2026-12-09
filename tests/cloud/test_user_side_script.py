"""Tests of `scripts/user_side.py` that need no provider: what its entry points start and print."""

import json
import time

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


def test_process_starts_the_two_jobs_and_prints_the_cost_of_an_hour(monkeypatch, capsys):
    rows = [["M2-04/a", f"d3b-{n:06d}", "train", "u001", 1125, CHAIN] for n in range(4)]  # 90 s each
    made = {"rows": rows, "back": 4, "bytes": 9_000_000, "seconds": {"job": 360.0}, "device": "cuda"}
    made["sampled"] = [["M2-04/a", "d3b-000000", CHAIN]]
    first = Job(made)
    second = Job({"rows": [["M2-04/a", "d3b-000000", CHAIN, 1, 25]], "seconds": {"job": 60.0}})
    for name, job in (("TASK", "M7-A3"), ("process_job", first), ("heard_job", second)):
        monkeypatch.setattr(user_side, name, job)
    before = time.time()
    user_side.process.info.raw_f(data="M2-04/a,M4-01/b", count=2, minutes=20)
    options, (run, deadline, sources, count, seed, sample) = first.asked
    assert (options["gpu"], options["timeout"], sources, count, seed, sample) == (
        "L4",
        1200,
        ["M2-04/a", "M4-01/b"],
        2,
        0,
        40,
    )
    assert before + 1200 <= deadline <= time.time() + 1200 and second.asked[1] == (run, deadline)
    out = capsys.readouterr().out
    # 360 s of an L4 for 0.1 h of audio: $0.106, which is $1.06 an hour of audio.
    assert "4 records (4 read back), 0.10 h of audio, 9 MB, 360 s, $0.11: $1.057 an hour of audio" in out
    assert '"cer": 0.04' in out and "heard in 60 s, $0.02" in out
    first.result = made | {"sampled": []}  # nothing to hear: one job
    second.asked.clear()
    user_side.process.info.raw_f(data="M2-04/a", sample=0)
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
    one = {"groups": 5, "dropped": {}, "rights": ["common-voice-27.0-ja"], "frames": [250, 250], "same": 2}
    made = {"sets": {"run1": one | {"bytes": 2_000_000}}, "exchanges": 5, "seconds": {"job": 30.0}, "device": "cuda"}
    jobs = [Job(said), Job({"rows": found, "seconds": {"job": 20.0}}), Job(aligned), Job(made)]
    for name, job in zip(("synthesize_job", "recognize_job", "second_job"), jobs, strict=False):
        monkeypatch.setattr(user_side.bake, name, job)
    monkeypatch.setattr(user_side, "real_job", jobs[3])
    monkeypatch.setattr(user_side, "TASK", "M7-A3")
    user_side.real.info.raw_f(scripts=str(scripts), times=2, minutes=20)
    _, (_, _, spoke, planned, _) = jobs[0].asked
    assert [who["id"] for who in spoke] == ["a000"] and planned == cells  # the agent alone speaks: the users are clips
    assert sorted(clip["file"] for clip in jobs[2].asked[1][3]) == sorted(passing)
    options, (run, _, deadline, link, lines, voice, by_row, words, spans, times, seed) = jobs[3].asked
    assert (options["gpu"], run, voice, times, seed) == ("L4", "run1", "a000", 2, 0)
    assert link == {"clips": "20261209T000000Z", "first": 0} and lines == rows
    assert set(by_row) == {row["id"] for row in replies} - {"0001-03"}
    assert by_row["0000-01"]["file"] == "run1/line/a000/0000-01.wav" in words
    assert spans == {f"run1/{file}": [[0, 1]] for file in passing}
    out = capsys.readouterr().out
    assert "6 replies, 5 clips pass their gates" in out and "120 s for the four jobs, $0.04 at list price" in out
    assert "run1: 2 records of 5 (2 read back), 0.01 h" in out


def test_mix_counts_the_training_records_of_every_folder_and_prints_what_data_takes(monkeypatch, capsys):
    counts = {"M7-A3/real": 90, "M7-A3/processed": 60, "M2-04/a": 50, "M2-04/b": 50}

    def read_file(path):
        folder = path.removesuffix("/records.json")
        rows = [[f"d3b-{n:06d}", "train", "u001"] for n in range(counts[folder])] + [["d3b-900000", "dev", "u185"]]
        return [json.dumps({"manifest": rows}).encode()]

    monkeypatch.setattr(user_side.runs, "read_file", read_file)
    user_side.mix.info.raw_f(real="M7-A3/real", processed="M7-A3/processed", plain="M2-04/a,M2-04/b", seed=3)
    named, shares = capsys.readouterr().out.splitlines()
    assert sorted(named.split(",")) == sorted({"M7-A3/real", "M7-A3/processed"} | {named.split(",")[0]})
    assert json.loads(shares) == {"plain": 0.25, "processed": 0.3, "real": 0.45}
