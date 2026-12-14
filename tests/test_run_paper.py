"""Tests of `scripts/run_paper.py` that need no provider: what the entry points start and print."""

import json
import time

import pytest

run_paper = pytest.importorskip("run_paper")  # needs the extra `cloud`, which make setup does not install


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


def test_pack_prints_the_files_of_the_profile(monkeypatch, capsys):
    job = Job({"/runs/M2-07/x/data/a.npy": "0f"})
    monkeypatch.setattr(run_paper, "pack_job", job)
    run_paper.pack.info.raw_f(thinker="M2-06/a", talker="M1-14/b", voices="M1-14/c/train", minutes=5)
    head, files = capsys.readouterr().out.split("\n", 1)
    ((run_id, deadline, *runs),) = job.spawned
    assert head == f"run {run_id}" and json.loads(files) == job.result and job.timeout == 300
    assert runs == ["M2-06/a", "M1-14/b", "M1-14/c/train"] and time.time() + 290 < deadline <= time.time() + 300


def test_main_prints_the_steps_of_every_conversation_and_the_list_price(monkeypatch, capsys):
    row = {"record": "s-1", "step_ms": {"p95": 70.0}, "text": "はい。", "frames": 600}
    job = Job({"rows": [row], "open_seconds": 150.0, "device_mib": 107141, "seconds": 360.0})
    monkeypatch.setattr(run_paper, "answer_job", job)
    run_paper.main.info.raw_f(data="M1-10/a,M1-10/b", count=1, seconds=48.0, minutes=30)
    head, first, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, *rest),) = job.spawned
    # at most 30 minutes of an H200 with 24 cores and 192 GiB; billed about as one with 8 cores and 128 GiB
    assert head == f"run {run_id}: at most $3.83 at list price" and job.timeout == 2100
    assert rest == [["M1-10/a", "M1-10/b"], 1, 48.0] and time.time() + 1790 < deadline <= time.time() + 1800
    assert json.loads(first) == {"record": "s-1", "step_ms": {"p95": 70.0}, "text": "はい。"}
    assert last == "{'open_seconds': 150.0, 'device_mib': 107141, 'seconds': 360.0}, $0.64"


def test_an_evaluation_that_fails_keeps_what_it_wrote(monkeypatch):
    done = []

    def evaluate(out, *given):
        done.append(str(out))
        raise RuntimeError("evaluate failed: the deadline")

    monkeypatch.setattr(run_paper.paper, "evaluate", evaluate)
    monkeypatch.setattr(run_paper.runs, "commit", lambda: done.append("commit"))
    monkeypatch.setattr(run_paper.volume, "claim", lambda marker, commit: done.append(str(marker)))
    with pytest.raises(RuntimeError, match="the deadline"):
        run_paper.evaluate_job.local("run", 9.0, [""], 0, 0, 0, "", 0, 0, None, [{"set": "facts"}])
    out = f"/runs/{run_paper.TASK}/run"
    assert done == [f"{out}/attempt", out, "commit", "commit"]  # attempted once; the runs before the failure kept


def test_a_job_at_a_gate_commits_the_lines_of_its_sealed_sets_before_the_plan_and_names_its_pack_and_head(
    monkeypatch, tmp_path, capsys
):
    done, plan = [], [{"set": "e11-sealed-voices", "how": {"head": True}, "count": 40}]

    def evaluate(out, *given):
        done.append(("evaluate", given[-3:-1]))
        (out / "result.json").write_text(json.dumps({"engine": "saplex-ja", "runs": []}), encoding="utf-8")
        return {"runs": []}

    monkeypatch.setattr(run_paper.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(
        run_paper.volume, "claim", lambda marker, commit: done.append("claim") or marker.parent.mkdir(parents=True)
    )
    monkeypatch.setattr(run_paper.runs, "reload", lambda: done.append("reload"))
    monkeypatch.setattr(run_paper.runs, "commit", lambda: done.append("commit"))
    monkeypatch.setattr(run_paper.paper, "record", lambda *given: done.append(("record", given[:5])) or ["e11-x"])
    monkeypatch.setattr(run_paper.paper, "evaluate", evaluate)
    run_paper.evaluate_job.local("run", 9.0, [""], 0, 0, 0, "", 0, 0, None, plan, 4, "M7-D3/h", "M7-C2/p")
    run = f"{run_paper.TASK}/run"
    assert done == [
        "claim",
        "reload",
        ("record", (plan, 4, run, "M7-C2/p", "M7-D3/h")),
        "commit",
        ("evaluate", ("M7-D3/h", "M7-C2/p")),
        "commit",
        "commit",
    ]
    assert "noted 1 sealed sets: e11-x" in capsys.readouterr().out  # the next gate job starts behind this line
    written = json.loads((tmp_path / run_paper.TASK / "run" / "result.json").read_text(encoding="utf-8"))
    assert written == {"engine": "saplex-ja", "runs": [], "pack": "M7-C2/p", "head": "M7-D3/h"}
    done.clear()
    run_paper.evaluate_job.local("other", 9.0, [""], 0, 0, 0, "", 0, 0, None, plan, None, "M7-D3/h", "M7-C2/p")
    assert "record" not in str(done)  # no gate: no sealed set, nothing to note before the plan


def test_hear_prints_what_the_recognizer_heard(monkeypatch, capsys):
    job = Job({"rows": [{"record": "s-1", "heard": "はい"}], "kana": [0, 2]})
    monkeypatch.setattr(run_paper, "hear_job", job)
    run_paper.hear.info.raw_f(run="20261206T022623Z", minutes=10)
    assert json.loads(capsys.readouterr().out) == job.result and job.spawned == [("20261206T022623Z",)]


def test_evaluate_prints_the_scores_and_the_price(monkeypatch, capsys):
    job = Job({"engine": "saplex-ja", "E3": {"items": 2, "tor": 1.0}, "seconds": 360.0})
    monkeypatch.setattr(run_paper, "evaluate_job", job)
    run_paper.evaluate.info.raw_f(data="M1-10/a,M1-10/b", count=2, paused=1, barged=3, plain="M3-04/x", minutes=30)
    head, *scores, last = capsys.readouterr().out.splitlines()
    ((run_id, deadline, *rest),) = job.spawned
    assert head == f"run {run_id}: at most $3.83 at list price" and job.timeout == 2100
    assert rest == [["M1-10/a", "M1-10/b"], 2, 1, 3, "M3-04/x", 0, 0, None]
    assert time.time() + 1790 < deadline <= time.time() + 1800
    assert json.loads("".join(scores)) == job.result and last == "$0.64"
    job.spawned.clear()
    run_paper.evaluate.info.raw_f(data="M4-02/a", backs=60, plain="M4-03/x", monologues=40)
    assert job.spawned[0][2:] == (["M4-02/a"], 1000, 0, 0, "M4-03/x", 60, 40, None)
    job.spawned.clear()
    run_paper.evaluate.info.raw_f(data="M1-10/a", chains=20)  # E11 as it is served: the closed loop
    run_paper.evaluate.info.raw_f(data="M1-10/a", chains=5, turns=1, how='[{"floor": false}, {"gap": 6}]')
    assert job.spawned[0][2:] == (["M1-10/a"], 1000, 0, 0, "", 0, 0, [20, 5, [{}]])
    assert job.spawned[1][9] == [5, 1, [{"floor": False}, {"gap": 6}]]


def test_evaluate_runs_the_plan_of_a_file_and_prints_its_scores_without_the_rows(monkeypatch, capsys, tmp_path):
    plan = [{"set": "e11-ojt-m6", "how": {"nudge": 0}, "count": 5}, {"mode": "E3", "count": 5}]
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    runs = [{"name": "e11-ojt-m6", "kind": "e11", "E11": {"conversations": 5}, "rows": [{"id": "c-0", "turn": 0}]}]
    job = Job({"engine": "saplex-ja", "runs": runs, "seconds": 360.0})
    monkeypatch.setattr(run_paper, "evaluate_job", job)
    run_paper.evaluate.info.raw_f(data="M1-10/a", plan=str(tmp_path / "plan.json"), minutes=30)
    assert job.spawned[0][2:] == (["M1-10/a"], 1000, 0, 0, "", 0, 0, None, plan, None)
    _, given, *scores, last = capsys.readouterr().out.splitlines()
    assert json.loads(given) == {"pack": "", "head": "", "gate": None, "how": [{"nudge": 0}, {}]}  # before any set
    printed = json.loads("".join(scores))
    assert printed["runs"] == [{"name": "e11-ojt-m6", "kind": "e11", "E11": {"conversations": 5}}] and last == "$0.64"
    sealed = Job({"engine": "saplex-ja", "runs": [], "seconds": 360.0})
    monkeypatch.setattr(run_paper, "evaluate_job", sealed)
    with pytest.raises(ValueError, match="--gate needs --pack"):  # a sealed set is read for a pack that is named
        run_paper.evaluate.info.raw_f(data="", plan=str(tmp_path / "plan.json"), gate=4)
    (tmp_path / "head.json").write_text(json.dumps([{"set": "e4-x", "how": {"head": True}}]), encoding="utf-8")
    with pytest.raises(ValueError, match="sets the head: --head names it"):  # before the job starts
        run_paper.evaluate.info.raw_f(plan=str(tmp_path / "head.json"), gate=4, pack="M7-C2/p")
    assert not sealed.spawned
    capsys.readouterr()
    run_paper.evaluate.info.raw_f(plan=str(tmp_path / "plan.json"), gate=4, pack="M7-C2/p")  # at gate 4
    assert sealed.spawned[0][2:] == ([""], 1000, 0, 0, "", 0, 0, None, plan, 4, "", "M7-C2/p")
    assert json.loads(capsys.readouterr().out.splitlines()[1])["gate"] == 4
    # With the head LoRA of a run, on the engine with its head; on the thinker of another pack.
    headed = Job({"engine": "saplex-ja", "runs": [], "seconds": 360.0})
    monkeypatch.setattr(run_paper, "evaluate_job", headed)
    run_paper.evaluate.info.raw_f(plan=str(tmp_path / "plan.json"), head="M7-D3/20261210T000000Z", minutes=60)
    run_paper.evaluate.info.raw_f(plan=str(tmp_path / "plan.json"), pack="M7-C1/20261210T000000Z")
    assert headed.spawned[0][2:] == ([""], 1000, 0, 0, "", 0, 0, None, plan, None, "M7-D3/20261210T000000Z", "")
    assert headed.spawned[1][11:] == (None, "", "M7-C1/20261210T000000Z") and headed.timeout == 7500
    with pytest.raises(ValueError, match="--head and --pack are for a plan"):
        run_paper.evaluate.info.raw_f(data="M1-10/a", head="M7-D3/20261210T000000Z")
