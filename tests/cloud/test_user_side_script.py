"""Tests of `scripts/user_side.py` that need no provider: what its entry points start and print."""

import json
import re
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
        first.asked[-1][0] == "20261209T000000Z"
        and [s for _, s in first.asked[-1][2]][0] == "M7-C8/20261206T153045Z-4a-p"  # the first of `[sets].bargein`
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
    one |= {"asides": 1, "owners": [1, 2]}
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
    options, (run, _, deadline, link, lines, voice, by_row, words, spans, times, seed, *how) = jobs[3].asked
    assert (options["gpu"], run, voice, times, seed, how) == ("L4", "run1", "a000", 2, 0, ["", "", ["3b"], 0, 3, ""])
    # how[-1]: dialogues of 3 to 6 exchanges, but of a run of `floor` (`--fewest 2`)
    assert link == {"clips": "20261209T000000Z", "first": 0} and lines == rows
    assert set(by_row) == {row["id"] for row in replies} - {"0001-03"}
    assert by_row["0000-01"]["file"] == "run1/line/a000/0000-01.wav" in words
    assert spans == {f"run1/{file}": [[0, 1]] for file in passing}
    out = capsys.readouterr().out
    assert "6 replies, 5 clips pass their gates" in out and "120 s for the four jobs, $0.04 at list price" in out
    assert "run1: 2 records of 5 (2 read back), 0.01 h" in out
    assert "user backchannels: 1 of 2 voices have clips of their own, 1 of 2 records have one (50%)" in out
    monkeypatch.setattr(user_side.bake, "left", lambda run, name: aligned)  # a run that was aligned before
    for job in jobs:
        job.asked.clear()
    user_side.real.info.raw_f(scripts=str(scripts), run="run1", only="dialogues")
    assert jobs[0].asked[1][0] == jobs[1].asked[1][0] == jobs[3].asked[1][0] == "run1" and jobs[2].asked == []
    assert jobs[3].asked[1][-1] == "dialogues"  # that set alone
    with pytest.raises(SystemExit, match="singles or dialogues"):
        user_side.real.info.raw_f(scripts=str(scripts), run="run1", only="both")
    # Composed again from the replies of a finished run of another task: nothing is made, heard or timed again.
    stored = {"synthesis": said, "recognition": {"rows": found, "seconds": {"job": 20.0}}, "alignment": aligned}
    monkeypatch.setattr(user_side.bake, "stored", lambda run, name: stored[name] if run == "old" else None)
    monkeypatch.setattr(user_side.bake, "SOURCE", "M7-A3")
    monkeypatch.setattr(user_side, "begin", lambda: "run2")
    for job in jobs:
        job.asked.clear()
    user_side.real.info.raw_f(scripts=str(scripts), times=2, again="old", stage="4a,4b", draw=1)
    assert jobs[0].asked == jobs[1].asked == jobs[2].asked == []
    _, (run, *_, by_row, words, spans, times, seed, source, again, stage, draw, fewest, _) = jobs[3].asked
    assert (run, times, seed, source, again, stage, draw) == ("run2", 2, 0, "M7-A3", "old", ["4a", "4b"], 1)
    assert fewest == 3
    assert by_row["0000-01"]["file"] == "old/line/a000/0000-01.wav" in words and set(spans) == {
        f"old/{file}" for file in passing
    }


def test_manifest_counts_the_training_records_of_every_folder_and_writes_what_data_takes(tmp_path, monkeypatch, capsys):
    sources = {}  # the folder that a processed part was made from
    texts = {}  # the text run of a folder's dialogues

    def read_file(path):
        folder = path.removesuffix("/records.json")
        late = folder.startswith(("M4-02", "M7-A3/p3", "M7-C8/p4")) or folder.endswith("-4a")
        size = 1000 if folder.startswith("M7-A4") else 600 if late else 20  # the kinds of 4b fill its 12,000 records
        rows = [[f"d3b-{n:06d}", "train", "u001"] for n in range(size)] + [["d3b-900000", "dev", "u185"]]
        found = {"manifest": rows, "frames": [450] * (size + 1), "source": sources.get(folder, f"M7-A2/{folder}")}
        return [json.dumps(found | texts.get(folder, {})).encode()]  # 36 s each

    count = {"p1": 2, "p2": 2, "p3": 6}
    parts = [SimpleNamespace(path=f"M7-A3/{kind}/{n:03d}") for kind in count for n in range(count[kind])]
    parts += [SimpleNamespace(path=f"M7-C8/p4/{n:03d}") for n in range(2)]  # a run of `process` of another task
    monkeypatch.setattr(user_side, "TASK", "M7-A3")
    monkeypatch.setattr(user_side.runs, "read_file", read_file)
    monkeypatch.setattr(user_side.data, "read_file", read_file)
    monkeypatch.setattr(user_side.runs, "listdir", lambda run: [p for p in parts if p.path.startswith(run + "/")])
    out = tmp_path / "mix.json"
    # The sets of the repository, with plain sets of the barge-in and backchannel kinds of this test's own and
    # `late_real` at 0.30, for which its pools are sized (as tests/datagen/test_mix.py).
    configs = tmp_path / "configs"
    (configs / "data").mkdir(parents=True)
    (configs / "stages").mkdir()
    (configs / "stages" / "4b.toml").write_bytes((user_side.CONFIGS / "stages" / "4b.toml").read_bytes())
    tables = (user_side.CONFIGS / "data" / "user_side.toml").read_text(encoding="utf-8")
    tables = re.sub(r"(?m)^late_real = [0-9.]+", "late_real = 0.30", tables)
    tables = re.sub(r"(?ms)^bargein = \[.*?\]\n", 'bargein = ["M7-A4/a", "M7-A4/b", "M7-A4/c", "M7-A4/d"]\n', tables)
    tables = re.sub(
        r"(?ms)^backchannel = \[.*?\]\n", 'backchannel = ["M4-02/a", "M4-02/b", "M4-02/c", "M4-02/d"]\n', tables
    )
    (configs / "data" / "user_side.toml").write_text(tables, encoding="utf-8")
    monkeypatch.setattr(user_side, "CONFIGS", configs)
    processed = "single=p1,dialogues=p2,bargein=p3,backchannel=M7-C8/p4"
    real = "single=r1,dialogues=r1-3b+r2-3b,bargein=" + "+".join(f"r{n}-4a" for n in range(6))
    user_side.manifest.info.raw_f(processed=processed, real=real, out=str(out))
    made = json.loads(out.read_text(encoding="utf-8"))
    assert list(made["pools"]) == ["single", "dialogues", "bargein", "backchannel"]  # the order of [sets]
    assert made["pools"]["single"]["real"] == {"folders": 1, "records": 20, "hours": 0.2}
    assert made["pools"]["single"]["processed"]["folders"] == 2 and made["pools"]["bargein"]["real"]["folders"] == 6
    assert "/data/user-side/records/r1" in made["stages"]["2"]["data"].split(",")
    # 4b reads as many records as 4b.toml's updates draw (12,000), at least `least_real` of them real: the
    # barge-in kind and the backchannel kind, which 4a does not read.
    four = {stage: set(made["stages"][stage]["data"].split(",")) for stage in ("4a", "4b")}
    assert {"M7-C8/p4/000", "M7-C8/p4/001"} < four["4b"] - four["4a"]
    read = made["stages"]["4b"]["read"]
    assert sum(one["records"] for one in read.values()) == pytest.approx(12_000, rel=0.05)
    assert read["real bargein"]["records"] >= 0.25 * sum(one["records"] for one in read.values())
    # A processed part beside the folder it was made from in one stage: the same compositions twice.
    three = made["stages"]["3b"]["data"].split(",")
    sources.update({part: next(f for f in three if f.startswith("M")) for part in three if "/p2/" in part})
    with pytest.raises(ValueError, match="stage 3b would read the compositions of"):
        user_side.manifest.info.raw_f(processed=processed, real=real, out=str(out))
    sources.clear()
    spoken = "dialogues=r1-3b+r2-3b"  # the real sets of the one kind that 3b reads
    # A stage written alone from the inputs of the whole call: the file as it was, byte for byte.
    before = out.read_bytes()
    user_side.manifest.info.raw_f(processed="dialogues=p2", real=spoken, out=str(out), stages="3b")
    assert out.read_bytes() == before
    # A stage written alone, from parts named one by one and from two runs: the other stages stay as they were.
    before = json.loads(before)
    alone = "dialogues=M7-A3/p2/000+M7-A3/p2/001+M7-C8/p4"
    user_side.manifest.info.raw_f(processed=alone, real=spoken, out=str(out), stages="3b")
    after = json.loads(out.read_text(encoding="utf-8"))
    assert {stage: after["stages"][stage] for stage in ("2", "3a", "4a", "4b")} == {
        stage: before["stages"][stage] for stage in ("2", "3a", "4a", "4b")
    }
    assert (
        after["pools"]["dialogues"]["processed"]["folders"] == 4
        and after["pools"]["bargein"] == before["pools"]["bargein"]
    )
    # A plain set and a part of another set, composed from the same dialogues of one text run at one draw.
    three = after["stages"]["3b"]["data"].split(",")
    numbered = [f for f in three if f.rsplit("/", 1)[-1].isdigit()]
    plain, part = next(f for f in three if f.startswith("M") and f not in numbered), numbered[0]
    texts.update({folder: {"text": "T1", "draw": 0} for folder in (plain, f"M7-A2/{part}")})
    with pytest.raises(ValueError, match="stage 3b would read 20 compositions of a draw twice"):
        user_side.manifest.info.raw_f(processed=alone, real=spoken, out=str(out), stages="3b")
    texts.clear()
    # A part named alone is that part, and its compositions are its own records of its source's dialogues.
    texts["M7-A2/M7-A3/p2/000"] = {"run": "R1"}  # its source is known by its synthesis run
    user_side.manifest.info.raw_f(processed="dialogues=M7-A3/p2/000", real=spoken, out=str(out), stages="3b")
    three = json.loads(out.read_text(encoding="utf-8"))["stages"]["3b"]["data"].split(",")
    assert "M7-A3/p2/000" in three and "M7-A3/p2/001" not in three
    plain = next(f for f in three if f.startswith("M") and "/p2/" not in f)
    known = {plain, "/data/user-side/records/r1-3b"}  # no `text`, `said` or `run` yet
    printed = set(capsys.readouterr().out.splitlines()[-1].split(": ", 1)[1].split(", "))
    assert known < printed and "M7-A2/M7-A3/p2/000" not in printed

    def held(first, last) -> dict:  # training records d3b-<first> to d3b-<last - 1> of the text run T1 at draw 0
        rows = [[f"d3b-{n:06d}", "train", "u001"] for n in range(first, last)]
        return {"manifest": rows, "frames": [450] * len(rows), "text": "T1", "draw": 0}

    texts.update({plain: held(100, 120), "M7-A2/M7-A3/p2/000": held(0, 120)})  # the part holds 0 to 19 of these
    # Two real sets of the replies of one fetch: two windows of it hold other dialogues, one window twice the same.
    for name, first in (("r1-3b", 0), ("r2-3b", 1500)):
        texts[f"user-side/records/{name}"] = {"said": {"clips": "C1", "first": first}, "draw": 0}
    user_side.manifest.info.raw_f(processed="dialogues=M7-A3/p2/000", real=spoken, out=str(out), stages="3b")
    assert "known by the folder alone" not in capsys.readouterr().out  # 3b reads no such folder now
    texts["user-side/records/r2-3b"]["said"]["first"] = 0
    with pytest.raises(ValueError, match="stage 3b would read 20 compositions of a draw twice"):
        user_side.manifest.info.raw_f(processed="dialogues=M7-A3/p2/000", real=spoken, out=str(out), stages="3b")
    texts.clear()
    # Refused: a kind that no stage written reads (a wrong one too), a run with no part, 2 or 3a alone, another seed.
    with pytest.raises(ValueError, match="--processed names dialogue, which the stages 2,3a,3b,4a,4b do not read"):
        user_side.manifest.info.raw_f(processed=processed.replace("dialogues", "dialogue"), real=real, out=str(out))
    with pytest.raises(ValueError, match="--real names single, which the stages 3b do not read"):
        user_side.manifest.info.raw_f(processed="dialogues=p2", real=real, out=str(out), stages="3b")
    with pytest.raises(ValueError, match="--processed names bargein, which the stages 3b do not read"):
        user_side.manifest.info.raw_f(processed="dialogues=p2,bargein=p3", real=spoken, out=str(out), stages="3b")
    with pytest.raises(ValueError, match="M7-A3/p9 is no run of `process` nor one of its parts"):
        user_side.manifest.info.raw_f(processed="dialogues=p9", real=spoken, out=str(out), stages="3b")
    with pytest.raises(ValueError, match="stages 2 and 3a are one mix"):
        user_side.manifest.info.raw_f(processed="single=p1", real="single=r1", out=str(out), stages="2")
    with pytest.raises(ValueError, match="stages 2 and 3a are one mix"):
        user_side.manifest.info.raw_f(processed="single=p1", real="single=r1", out=str(out), stages="3a")
    with pytest.raises(ValueError, match="keeps stages drawn with the seed 0"):
        user_side.manifest.info.raw_f(processed="dialogues=p2", real=spoken, out=str(out), stages="3b", seed=1)
    # Refused: a kind read with no processed name (none at all too), and a part named twice, in one kind or two.
    with pytest.raises(ValueError, match=r"--processed names no run for \['dialogues'\], which the stages 3b read"):
        user_side.manifest.info.raw_f(processed="", real=spoken, out=str(out), stages="3b")
    late = real.split(",")[2]  # the real sets of the barge-in kind
    with pytest.raises(ValueError, match=r"--processed names no run for \['backchannel'\], which the stages 4a,4b"):
        user_side.manifest.info.raw_f(processed="bargein=p3", real=late, out=str(out), stages="4a,4b")
    with pytest.raises(ValueError, match="--processed names M7-A3/p2/000 twice"):
        user_side.manifest.info.raw_f(processed="dialogues=p2+M7-A3/p2/000", real=spoken, out=str(out), stages="3b")
    twice = "bargein=p3,backchannel=M7-A3/p3/005"  # a run whole under one kind, and one of its parts under another
    with pytest.raises(ValueError, match="--processed names M7-A3/p3/005 twice"):
        user_side.manifest.info.raw_f(processed=twice, real=late, out=str(out), stages="4a,4b")
    # Refused: a real set named twice, in one kind or two.
    with pytest.raises(ValueError, match="--real names r1-3b twice"):
        user_side.manifest.info.raw_f(processed="dialogues=p2", real=f"{spoken}+r1-3b", out=str(out), stages="3b")
    with pytest.raises(ValueError, match="--real names r0-4a twice"):
        both = "bargein=p3,backchannel=M7-C8/p4"
        user_side.manifest.info.raw_f(processed=both, real=f"{late},backchannel=r0-4a", out=str(out), stages="4a,4b")
    user_side.manifest.info.raw_f(processed=processed, real=real, out=str(out), seed=1)  # a full call: any seed
    assert json.loads(out.read_text(encoding="utf-8"))["seed"] == 1


def test_survey_counts_the_pauses_and_the_silences_by_stage_and_pool_and_the_onsets_by_sound(
    tmp_path, monkeypatch, capsys
):
    one = {"records": 2, "turns": 5, "pauses": [[7, True], [30, False]], "quiet": [0, 6, 20, 13, 40]}
    one["onsets"] = {"audio": [["user_turn", 0], ["barge_in", 1]], "wave": [["user_turn", 0]], "codes": []}
    over = {"answers": 10, "planned": 1, "drawn": 3, "pairs": 1, "stops": 0, "keeps": 1, "long": 4, "asides": 1}
    one["over"] = {"designed": over | {"gaps": 50, "long gaps": 1, "starts": [0.4, 0.6], "overlaps": [5, 9]}}
    one["over"]["designed"] |= {"records": 2, "echo": 1}
    folders = ["M2-04/a", "M7-C8/p/000", "/data/user-side/records/r-3b"]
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
    over = {name: 3 * over[name] for name in ("answers", "planned", "drawn", "pairs", "stops", "keeps")}  # 3 folders
    over |= {
        "drawn share": 0.3,
        "asides": 3,
        "of long answers": 12,
        "aside share": 0.25,
        "long gaps": 3,
        "of gaps": 150,
        "echo": 3,
        "of records": 6,
    }
    over |= {"starts": [0.4, 0.4, 0.5, 0.6, 0.6], "overlaps": [5.0, 5.0, 7.0, 9.0, 9.0]}
    assert lines[6] == "3b designed " + json.dumps(over) and lines[7].startswith('4a designed {"answers": 40')
    assert lines[8] == "audio [(('barge_in', 1), 3), (('user_turn', 0), 3)]" and lines[-1].startswith("run 2026")


def test_natural_and_words_give_their_jobs_the_split_the_clips_and_the_parts_and_print_the_cost(monkeypatch, capsys):
    job = Job({"run": "r", "split": "dev", "turns": 50, "counts": {}, "lengths": {}, "seconds": {"job": 600.0}})
    monkeypatch.setattr(user_side, "TASK", "M7-C1")
    monkeypatch.setattr(user_side, "natural_job", job)
    user_side.natural.info.raw_f(split="dev", clips="", parts=2, most=60, gpu="L4", minutes=30)
    options, (run, deadline, split, clips, parts, most, part_range, stored_as) = job.asked
    assert options["gpu"] == "L4" and options["timeout"] == 1800 and deadline > time.time()
    assert (split, clips, parts, most, part_range, stored_as) == ("dev", [], 2, 60, "", "e1-jchat-dev")
    user_side.natural.info.raw_f("train", "f1,f2", 0, 60, "L4", 30, part_range="22:44")
    assert job.asked[-1][3:] == (["f1", "f2"], 0, 60, "22:44", "e1-jchat-dev")
    user_side.natural.info.raw_f(split="dev", stored_as="e1-jchat-dev-v2")
    assert job.asked[-1][-1] == "e1-jchat-dev-v2"
    assert '"usd"' in capsys.readouterr().out
    job = Job({"run": "w", "split": "train", "parts": [], "windows": 0, "seconds": {"job": 60.0}})
    monkeypatch.setattr(user_side, "words_job", job)
    user_side.words.info.raw_f(split="train", part_range="0:22", gpu="L4", minutes=200)
    options, (run, deadline, split, part_range) = job.asked
    assert options["timeout"] == 12000 and (split, part_range) == ("train", "0:22")
    with pytest.raises(ValueError, match="training parts"):
        user_side.words.info.raw_f(split="dev", part_range="0:1", gpu="L4", minutes=30)


class Within:
    """A context manager that gives nothing: the streaming codec of a job."""

    def __enter__(self):
        return None

    def __exit__(self, *failed):
        return False


def real_world(tmp_path, monkeypatch):
    """A fetch of 9 clips of 3 voices, the set `old-3b` of `real` with its copy by `clean`, and `real_job` with
    nothing heavy: what `rules.dialogues` was asked and `builds.real` given, the folders of the parts written, the
    folders, the part writer and the arguments of a job of `real --again` of M7-A3 but the run."""
    root, records = tmp_path / "user-side", tmp_path / "user-side" / "records"
    (root / "fetch").mkdir(parents=True)
    stored = [{"voice": f"v{n // 3}", "file": f"clips/{n:06d}.wav", "source": "common-voice"} for n in range(9)]
    (root / "fetch" / "clips.json").write_text(json.dumps(stored), encoding="utf-8")
    manifest = [["d3b-000000", "train", "v0"], ["d3b-000001", "train", "v1"], ["d3b-000002", "train", "v2"]]
    for name, rows in (("old-3b", manifest), ("old-3b-train", [manifest[0], manifest[2]])):  # clean left out v1
        (records / name).mkdir(parents=True)
        (records / name / "records.json").write_text(json.dumps({"manifest": rows}), encoding="utf-8")
    asked, made, folders = [], {}, []

    def part(shard, done, make, test):
        folders.append(shard.parent.parent.name)
        shard.parent.mkdir(parents=True, exist_ok=True)
        numbers = {}
        list(make(numbers))
        return numbers | {"back": 0}

    def real(*given):
        made.update(gen=dict(given[13]), stage=given[15], bank=given[17], draw=given[18], groups=given[0])
        meta = SimpleNamespace(id=f"d{given[15][0]}-000000", split="train", user_voice="v2", frames=10, rights_id="")
        meta.gen, meta.events = {"user_side": "[]"}, [{"type": "user_aizuchi"}] * (given[17] is not None)
        return [{"meta": meta}], {}, [], {meta.id: ["question"]}

    for name, value in (("ROOT", str(root)), ("RECORDS", str(records)), ("part", part)):
        monkeypatch.setattr(user_side.builds, name, value)
    monkeypatch.setattr(user_side.builds, "left_out", lambda folder: {"d3b-000000"} if "old-3b" in folder else set())
    monkeypatch.setattr(user_side.builds, "real", real)
    sizes = []
    monkeypatch.setattr(
        user_side.rules,
        "dialogues",
        lambda by_voice, seed, size, times: asked.append(by_voice) or sizes.append(size) or [["0000"]],
    )
    for name, value in (("RUNS_MOUNT", str(tmp_path / "runs")), ("claim", lambda *a: None)):
        monkeypatch.setattr(user_side.volume, name, value)
    monkeypatch.setattr(user_side.volume, "check_deadline", lambda deadline: None)
    monkeypatch.setattr(user_side.volume, "snapshot", lambda repo: tmp_path)
    monkeypatch.setattr(user_side.encode, "streaming", lambda *a: Within())
    monkeypatch.setattr(user_side.encode, "encode", lambda *a: None)
    monkeypatch.setattr(user_side.encode, "tone", lambda: ())
    monkeypatch.setattr(user_side.Spec, "from_first_id", staticmethod(lambda: None))
    monkeypatch.setattr(user_side.japanese, "vocabulary", lambda: None)
    monkeypatch.setattr(user_side, "data", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(user_side, "table", lambda name: {"real": {}})
    monkeypatch.setattr(user_side, "device", lambda: "cpu")
    monkeypatch.setattr(user_side, "TASK", "M7-C1")
    rows = [{"id": f"{n:04d}-{k:02d}", "role": role} for n in range(9) for k, role in ((0, "user"), (1, "agent"))]
    given = ({"clips": "fetch", "first": 0}, rows, "a", {f"{n:04d}-01": {} for n in range(9)}, {}, {}, 1, 0, "M7-A3")
    return SimpleNamespace(
        asked=asked, made=made, sizes=sizes, folders=folders, root=root, records=records, part=part, given=given
    )


def test_real_again_composes_without_the_speakers_its_source_set_keeps_out_and_names_where_the_replies_are(
    tmp_path, monkeypatch
):
    world = real_world(tmp_path, monkeypatch)
    asked, made, sizes, root, records, part, given = (
        world.asked,
        world.made,
        world.sizes,
        world.root,
        world.records,
        world.part,
        world.given,
    )
    with pytest.raises(OSError):  # without the source set, what it kept out is not known: nothing is made
        user_side.real_job.local("new", "1", 0.0, *given, "gone")
    user_side.real_job.local("new", "1", 0.0, *given, "old")
    assert list(asked[-1]) == ["v2"]  # v0 is in left_out.json for old-3b, v1 not in clean's copy of it
    assert made["gen"]["audio"] == "M7-A3/old"  # the folder that holds the replies, not the new run's
    found = json.loads((records / "new-3b" / "records.json").read_text(encoding="utf-8"))
    assert (found["said"], found["kinds"]) == (given[0], {"d3b-000000": ["question"]}) and made["bank"] is None
    assert (found["asides"], found["owners"]) == (0, [0, 1])  # no backchannels.json: no voice has clips, said so
    # The second composition, for 4a and 4b: a set of its own, with the backchannels of the voices' own clips.
    bank = {"v2": [["うん", "clips/bc/000000.wav"]]}
    (root / "fetch" / "backchannels.json").write_text(json.dumps(bank), encoding="utf-8")
    user_side.real_job.local("new", "2", 0.0, *given, "old", ("3b",))
    assert made["bank"] is None  # none for 3b
    user_side.real_job.local("new", "3", 0.0, *given, "old", ["4a", "4b"], 1)
    assert (made["stage"], made["bank"], made["draw"]) == (["4a", "4b"], bank, 1)
    found = json.loads((records / "new-4a" / "records.json").read_text(encoding="utf-8"))
    assert found["kinds"] == {"d4a-000000": ["question"]} and found["said"] == {"clips": "fetch", "first": 0}
    assert found["draw"] == 1 and (found["asides"], found["owners"]) == (1, [1, 1])
    user_side.real_job.local("newer", "1", 0.0, *given, "old", ("3b",), 0, 2)
    assert sizes == [(3, 6)] * 3 + [(2, 6)]  # a run of `floor`: dialogues of 2 to 6 exchanges
    # The clips of `floor` (with `end`): a voice's exchanges are one dialogue in the order of its clips, uncut.
    turns = [{"voice": f"f{n // 4}", "file": f"clips/{n:06d}.wav", "end": "floor"} for n in range(9)]
    (root / "floor").mkdir()
    (root / "floor" / "clips.json").write_text(json.dumps(turns), encoding="utf-8")
    user_side.real_job.local("f", "1", 0.0, {"clips": "floor", "first": 0}, *given[1:8], "", "", ("3b",), 0, 2)
    assert made["groups"] == [[f"{n:04d}" for n in range(4)], [f"{n:04d}" for n in range(4, 8)]]  # f2: one
    assert len(sizes) == 4  # `rules.dialogues` (drawn order, drawn cuts) is not asked

    def saved(*args):  # a part that an earlier start saved before M7-C8: it has no count of `asides`
        return {key: value for key, value in part(*args).items() if key != "asides"}

    monkeypatch.setattr(user_side.builds, "part", saved)
    user_side.real_job.local("new", "4", 0.0, *given, "old", ["4a", "4b"], 1)
    assert json.loads((records / "new-4a" / "records.json").read_text(encoding="utf-8"))["asides"] == 0


def test_real_with_only_composes_that_set_alone_and_again_leaves_out_what_its_finished_sets_keep_out(
    tmp_path, monkeypatch
):
    world = real_world(tmp_path, monkeypatch)
    records, folders, made, (*given, task) = world.records, world.folders, world.made, world.given
    user_side.real_job.local("new", "1", 0.0, *given, "", "", ("3b",), 0, 3, "dialogues")
    assert set(folders) == {"new-3b"} and not (records / "new").exists()
    folders.clear()
    user_side.real_job.local("pre", "1", 0.0, *given, "", "", ("3b",), 0, 3, "singles")
    assert set(folders) == {"pre"} and not (records / "pre-3b").exists()
    # `clean` left clip 8 (v2) out of the copy of the singles `pre`: composed again, v2 stays out of them too,
    # and a run without dialogues is composed again
    rows = [[f"d1b-{n:06d}", "train", f"v{n // 3}"] for n in range(9)]
    for name, kept in (("pre", rows), ("pre-train", rows[:8])):
        (records / name).mkdir(exist_ok=True)
        (records / name / "records.json").write_text(json.dumps({"manifest": kept}), encoding="utf-8")
    user_side.real_job.local("re", "1", 0.0, *given, task, "pre", ("3b",), 0, 3, "singles")
    assert made["groups"] == [[f"{n:04d}"] for n in range(6)]
    # with dialogues of 4a too, of whose copy `clean` left v0 out: what both sets keep out stays out
    rows = [[f"d4a-{n:06d}", "train", f"v{n}"] for n in range(3)]
    for name, kept in (("pre-4a", rows), ("pre-4a-train", rows[1:])):
        (records / name).mkdir()
        (records / name / "records.json").write_text(json.dumps({"manifest": kept}), encoding="utf-8")
    assert user_side.builds.kept_apart("pre") == {"v0", "v2"}
    user_side.real_job.local("re2", "1", 0.0, *given, task, "pre", ("3b",), 0, 3, "singles")
    assert made["groups"] == [[f"{n:04d}"] for n in range(3, 6)]
    # a set of no group still has its records.json, so that `--again` knows what it kept out
    monkeypatch.setattr(user_side.rules, "dialogues", lambda by_voice, seed, size, times: [])
    user_side.real_job.local("none", "1", 0.0, *given, "", "", ("3b",), 0, 3, "dialogues")
    found = json.loads((records / "none-3b" / "records.json").read_text(encoding="utf-8"))
    assert (found["manifest"], found["groups"], found["owners"]) == ([], 0, [0, 0])
    assert user_side.builds.kept_apart("none") == set()
    with pytest.raises(FileNotFoundError):  # neither set finished: what it kept out is not known
        user_side.builds.kept_apart("gone")


def jchat_part(tmp_path, monkeypatch):
    """A stored J-CHAT part of two windows of 5 s, a turn with a pause of 1 s behind えっと in each; in the second
    the other speaker says something in the pause that the recognizer did not write down. Returns the aligner's
    words of a window, its audio at 24 kHz and the part."""
    import numpy as np

    from saplex.cloud import jchat

    def wave(loud, seconds):
        made = np.random.default_rng(0).normal(0, 1e-4, round(seconds * 24000)).astype(np.float32)
        for start, end in loud:
            made[round(start * 24000) : round(end * 24000)] += 0.3
        return made

    text = "前。えっと、駅まで行きました。次。"
    said = [("前", 0.0, 0.4), ("えっと", 0.9, 1.3), ("駅", 2.3, 2.5), ("まで", 2.5, 2.7), ("行き", 2.7, 3.0)]
    said += [("まし", 3.0, 3.2), ("た", 3.2, 3.4), ("次", 4.2, 4.6)]
    window = wave([(0.0, 0.4), (0.9, 1.3), (2.3, 3.4), (4.2, 4.6)], 5.0)
    part = tmp_path / "jchat" / "windows" / "podcast-00002"
    part.mkdir(parents=True)
    meta = {"shows": ["show-1", "show-1"], "cuts": ["c1", "c2"], "starts": [10.0, 0.0]}
    (part / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(jchat, "parts", lambda root: [part])
    monkeypatch.setattr(jchat, "held", lambda show: None)
    monkeypatch.setattr(jchat, "talks", lambda one: ([text, text], ["podcast-00002/0", "podcast-00002/1"]))
    monkeypatch.setattr(jchat, "stored", lambda one: [(0, 80000), (80000, 160000)])  # 5 s each at 16 kHz
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: np.tile(window, 2).tobytes())
    monkeypatch.setattr(user_side, "WORDS", str(tmp_path / "words"))
    for name, value in (("verify", lambda *a: None), ("load_ears", lambda: (None, None, {}))):
        monkeypatch.setattr(user_side.tts_bakeoff, name, value)
    for name, value in (("RUNS_MOUNT", str(tmp_path / "runs")), ("claim", lambda *a: None)):
        monkeypatch.setattr(user_side.volume, name, value)
    monkeypatch.setattr(user_side.volume, "check_deadline", lambda deadline: None)
    monkeypatch.setattr(user_side, "data", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(user_side, "TASK", "M7-C1")
    return said, wave, part


def test_words_aligns_every_window_of_a_part_once_and_stores_its_words(tmp_path, monkeypatch):
    from saplex.align import aligner

    said, _, part = jchat_part(tmp_path, monkeypatch)
    asked = []
    monkeypatch.setattr(aligner, "align", lambda model, audio, texts: asked.append(texts) or [said for _ in texts])
    result = user_side.words_job.local("w", 1e12, "train", "")
    stored = json.loads((tmp_path / "words" / "train" / "podcast-00002.json").read_text(encoding="utf-8"))
    assert stored["aligner"] == user_side.tts_bakeoff.ALIGNER and len(stored["windows"]) == 2
    assert stored["windows"][0] == [list(word) for word in said] and result["parts"] == ["podcast-00002"]
    assert user_side.words_job.local("w2", 1e12, "train", "0:1")["parts"] == [] and len(asked) == 1  # stored


def test_natural_keeps_a_jchat_turn_of_one_speaker_with_a_proven_end_and_no_clip_a_b4_build_holds(
    tmp_path, monkeypatch
):
    from saplex.align import aligner
    from saplex.cloud import jchat

    said, wave, part = jchat_part(tmp_path, monkeypatch)
    (tmp_path / "words" / "train").mkdir(parents=True)
    stored = {"aligner": "a", "windows": [[list(word) for word in said]] * 2}
    (tmp_path / "words" / "train" / "podcast-00002.json").write_text(json.dumps(stored), encoding="utf-8")
    speakers = {"c1": ([(10.0, 20.0, "A")], []), "c2": ([(0.0, 1.4, "A"), (1.6, 2.0, "B"), (2.2, 5.0, "A")], [])}
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: speakers)
    monkeypatch.setenv("HF_TOKEN", "token")
    cutter = user_side.cut_job
    monkeypatch.setattr(user_side, "cut_job", SimpleNamespace(starmap=lambda calls: [cutter.local(*c) for c in calls]))
    # Three fetches of Common Voice: a build of B4 holds clip 0 of f1 (cv-1's other clip stays), another one a
    # recording of f2's sentence that it fetched before under another file (timed 0.05 s longer there).
    root = tmp_path / "user-side"
    clips = {"f1": [("cv-1", "あの、雨です。"), ("cv-1", "あの、晴れです。")], "f2": [("cv-2", "あの、雪です。")]}
    clips["f3"] = [("cv-3", "あの、曇りです。")]
    for name, rows in clips.items():
        (root / name / "clips").mkdir(parents=True)
        listed = [
            {"file": f"clips/{k:06d}.wav", "source": "common-voice", "voice": v, "text": t, "speech": [0.2, 2.1]}
            for k, (v, t) in enumerate(rows)
        ]
        (root / name / "clips.json").write_text(json.dumps(listed, ensure_ascii=False), encoding="utf-8")
        for row in listed:
            user_side.replay.write_wav(root / name / row["file"], wave([(0.2, 0.5), (1.5, 2.1)], 2.4))
    held = {
        "20261209T054946Z": ("cv-1", "あの、雨です。", [0.2, 2.1]),
        "20261209T083652Z": ("cv-2", "あの、雪です。", [0, 1.95]),
    }
    for build, (voice, sentence, speech) in held.items():
        uses = [{"kind": "real", "split": "dev", "voice": voice, "text": sentence, "speech": speech}]
        uses.append({"kind": "real", "split": "train", "voice": "cv-3", "text": "あの、曇りです。", "speech": [0, 1.9]})
        (tmp_path / "runs" / "M7-B4" / build).mkdir(parents=True)
        (tmp_path / "runs" / "M7-B4" / build / "uses.json").write_text(json.dumps(uses, ensure_ascii=False))

    def align(model, audio, texts):  # J-CHAT's words are stored: the aligner sees the clips of `fetch` alone
        assert "前。えっと、駅まで行きました。次。" not in texts
        return [[("あの", 0.2, 0.5), (one[3:5], 1.5, 1.8), ("です", 1.8, 2.1)] for one in texts]

    def recognize(out, deadline, asr, model, asked, batch, read):
        shift = said[1][1] - user_side.builds.EDGE  # the cut piece begins EDGE s before its first word
        return [{"heard": one["text"], "words": [[w, a - shift, b - shift] for w, a, b in said[1:7]]} for one in asked]

    monkeypatch.setattr(aligner, "align", align)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", recognize)
    monkeypatch.setattr(user_side.builds, "ROOT", str(root))
    with pytest.raises(ValueError, match="for `--split train` alone"):  # no training clip in the dev set of E1
        user_side.natural_job.local("dev", 1e12, "dev", ["f3"], 0, 60)
    result = user_side.natural_job.local("new", 1e12, "train", ["f1", "f2", "f3"], 0, 60)
    made = json.loads((root / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [(row["source"], row["voice"], row["text"], row["proof"]) for row in made] == [
        ("jchat", user_side.rules.talker("c1", "A"), "えっと駅まで行きました。", "quiet"),  # A of c1, the 。 behind
        ("common-voice", "cv-1", "あの、晴れです。", "clip"),
        ("common-voice", "cv-3", "あの、曇りです。", "clip"),
    ]
    assert made[0]["place"] == "filler" and result["counts"]["jchat, not one speaker"] == 1
    assert result["counts"]["common-voice, held by M7-B4"] == 2
    assert result["jchat"] == {"voices": {1: 1}, "dialogues": {1: 1}, "shows": 1, "largest show shares": [1.0]}
    assert result["manifest check"] == {"short silences": 0, "passed": 0.0, "used": True}
    assert result["counts"]["manifest check, quiet ends"] == 2 and result["proofs"] == {"quiet": 1, "clip": 2}
    monkeypatch.setattr(user_side, "EPISODE_MOST", 0)  # no turn of a dialogue of the corpus: the cap drops it
    result = user_side.natural_job.local("capped", 1e12, "train", ["f3"], 0, 60)
    made = json.loads((root / "capped" / "clips.json").read_text(encoding="utf-8"))
    assert [row["source"] for row in made] == ["common-voice"] and result["counts"]["jchat, episode cap"] == 1
    monkeypatch.setattr(user_side, "EPISODE_MOST", 4)
    with pytest.raises(ValueError, match="part range"):  # the range is of the training parts
        user_side.natural_job.local("dev", 1e12, "dev", [], 0, 60, "0:1")
    result = user_side.natural_job.local("past", 1e12, "train", ["f3"], 0, 60, "1:2")  # no part in the range
    made = json.loads((root / "past" / "clips.json").read_text(encoding="utf-8"))
    assert [row["source"] for row in made] == ["common-voice"] and result["jchat"]["voices"] == {}
    (tmp_path / "words" / "train" / "podcast-00002.json").unlink()
    with pytest.raises(FileNotFoundError):  # nothing is aligned twice: a part without stored words is refused
        user_side.natural_job.local("none", 1e12, "train", [], 0, 60)


def test_natural_proves_an_end_at_a_windows_last_word_by_the_manifest_only_where_its_check_holds(tmp_path, monkeypatch):
    import numpy as np

    from saplex.cloud import commonvoice, jchat

    said, wave, part = jchat_part(tmp_path, monkeypatch)
    # Three windows of 5 s: the turn of the dialogue c1 at 10.0 s ends at た, the window's last word (13.4 s of
    # c1), quiet behind it; the same turn of c2 at 0.0 s, whose next stored window starts 0.1 s behind its stop;
    # that window, in which the recognizer's word 次 starts late. Of the short silences behind 前 the manifest
    # passes that one alone: in c1 A's diarizer turn runs on (its word えっと starts late too), in c2 えっと starts.
    meta = {"shows": ["show-1"] * 3, "cuts": ["c1", "c2", "c2"], "starts": [10.0, 0.0, 5.1]}
    turn, short = [("前", 0.0, 0.55), *said[1:7]], [("前", 0.0, 0.4), ("次", 0.6, 1.0)]
    texts = ["前。えっと、駅まで行きました。"] * 2 + ["前。次。"]
    monkeypatch.setattr(jchat, "talks", lambda one: (texts, ["a", "b", "c"]))
    monkeypatch.setattr(jchat, "stored", lambda one: [(0, 80000), (80000, 160000), (160000, 240000)])
    audio = [wave([(0.0, 0.4), (0.9, 1.3), (2.3, 3.4)], 5.0)] * 2 + [wave([(0.0, 0.4), (0.6, 1.0)], 5.0)]
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: np.concatenate(audio).tobytes())
    speakers = {  # c1: before the window, B starts 0.1 s after 3.4 s (the end's second in the window, not in c1)
        "c1": ([(3.5, 4.0, "B"), (10.0, 13.4, "A")], [3.5, 10.0, 11.2, 12.3, 14.5]),
        "c2": ([(0.0, 3.4, "A"), (5.1, 5.5, "A"), (6.2, 7.0, "A")], [0.0, 0.9, 2.3, 2.5, 2.7, 3.0, 3.2, 5.1, 6.2]),
    }
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: speakers)
    monkeypatch.setenv("HF_TOKEN", "token")
    cutter = user_side.cut_job
    monkeypatch.setattr(user_side, "cut_job", SimpleNamespace(starmap=lambda calls: [cutter.local(*c) for c in calls]))
    shift = said[1][1] - user_side.builds.EDGE  # the cut piece begins EDGE s before its first word

    def recognize(out, deadline, asr, model, asked, batch, read):
        return [{"heard": one["text"], "words": [[w, a - shift, b - shift] for w, a, b in said[1:7]]} for one in asked]

    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", recognize)
    monkeypatch.setattr(user_side.builds, "ROOT", str(tmp_path / "user-side"))
    monkeypatch.setattr(commonvoice, "MOUNT", str(tmp_path / "cv"))
    stored = json.dumps({"aligner": "a", "windows": [[list(word) for word in one] for one in (turn, turn, short)]})
    for split, where in (("train", part), ("dev", tmp_path / "jchat" / "heldout" / "dev" / part.name)):
        where.mkdir(parents=True, exist_ok=True)
        (where / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (tmp_path / "words" / split).mkdir(parents=True)
        (tmp_path / "words" / split / f"{part.name}.json").write_text(stored, encoding="utf-8")
    result = user_side.natural_job.local("failed", 1e12, "train", [], 0, 60)
    assert result["counts"]["jchat, cut, manifest"] == 1  # c1 alone: c2's next window is too close
    assert result["manifest check"] == {"short silences": 3, "passed": 0.333, "used": False}
    assert result["counts"]["jchat, manifest dropped"] == 1 and result["turns"] == 0
    monkeypatch.setattr(user_side, "MANIFEST_MOST", 1.0)  # a check that holds: the end proved by the manifest stays
    user_side.natural_job.local("held", 1e12, "train", [], 0, 60)
    made = json.loads((tmp_path / "user-side" / "held" / "clips.json").read_text(encoding="utf-8"))
    assert [(row["voice"], row["proof"]) for row in made] == [(user_side.rules.talker("c1", "A"), "manifest")]
    monkeypatch.setattr(user_side, "MANIFEST_MOST", 0.05)  # dev needs no end: a failed check unproves, never drops
    result = user_side.natural_job.local("dev", 1e12, "dev", [], 0, 60)
    index = json.loads((tmp_path / "cv" / "sets" / user_side.E1_SET / "index.json").read_text(encoding="utf-8"))
    with pytest.raises(FileExistsError, match="written once"):  # never over a set that runs are read with
        user_side.natural_job.local("again", 1e12, "dev", [], 0, 60)
    user_side.natural_job.local("larger", 1e12, "dev", [], 0, 60, "", "e1-jchat-dev-v2")  # under a new name
    larger = json.loads((tmp_path / "cv" / "sets" / "e1-jchat-dev-v2" / "index.json").read_text(encoding="utf-8"))
    assert larger["name"] == "e1-jchat-dev-v2" and larger["items"] == index["items"]
    voices = {user_side.rules.talker(name, "A"): name for name in ("c1", "c2")}
    assert sorted((voices[item["dialogue"]], item["clips"][0]["proof"]) for item in index["items"]) == [
        ("c1", None),
        ("c2", None),
    ]
    assert result["counts"]["jchat, manifest unproved"] == 1 and "jchat, manifest dropped" not in result["counts"]
