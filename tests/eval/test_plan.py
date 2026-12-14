"""Tests of `saplex.eval.plan`: the items of a stored set, the runs of a plan in one open engine, and the plans of
`configs/eval`."""

import json
from pathlib import Path

import numpy as np
import pytest

from saplex.eval import chain, plan, run, sets, tasks
from saplex.serve.engines.base import StepOut

FRAME = tasks.FRAME
CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "eval"
PLANS = {  # the files of configs/eval that are plans: lists of runs of a set or a mode
    path.name: found
    for path in sorted(CONFIGS.glob("*.json"))
    if isinstance(found := json.loads(path.read_text(encoding="utf-8")), list)
    and any("set" in entry or "mode" in entry for entry in found)
}


class Engine:
    """Answers 3 frames into the silence behind what it heard, for `long` frames, a token every frame; what it
    hears while it speaks ends its speech. `calls` has what was asked of it."""

    name, frame_samples = "scripted", FRAME

    def __init__(self, long=40):
        self.long, self.calls = long, []

    def open(self):
        self.calls.append("open")

    def tune(self, **how):
        self.calls.append(how)

    def start(self, seed):
        self.calls.append("start")
        self.quiet = self.left = 0
        self.heard = False

    def step(self, pcm):
        heard = bool(np.abs(pcm).max() > 0.1)
        self.left = 0 if heard else self.left
        self.heard, self.quiet = self.heard or heard, 0 if heard else self.quiet + 1
        if self.heard and self.quiet == 3:
            self.left, self.heard = self.long, False
        speaks, self.left = self.left > 0, max(0, self.left - 1)
        return StepOut(np.full(FRAME, 0.5 if speaks else 0.01, np.float32), 7 if speaks else None, "none")

    def token_text(self, token):
        return "あ"

    def close(self):
        self.calls.append("close")


def clip(name, k, role="question", **more):
    return {"file": f"clips/{name}-{k}.wav", "text": "", "role": role} | more


def stored(tmp_path, kind, items, split="dev"):
    """The set `<kind>-made` below `tmp_path`: a clip is 2.5 frames of speech, a barge-in 10 frames."""
    index = {"name": f"{kind}-made", "kind": kind, "group": "open-jtalk", "split": split, "variant": "plain"}
    index["items"] = [{"voice": "ojt", "checks": []} | item for item in items]
    clips = {
        one["file"]: np.full(19200 if one["role"] == "barge" else 4800, 0.5, np.float32)
        for item in index["items"]
        for one in item["clips"]
    }
    sets.write(tmp_path / index["name"], index, clips)
    return index["name"]


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(sets, "HOMES", (str(tmp_path / "sets"),))
    return tmp_path / "sets"


def test_a_stored_clip_is_heard_in_whole_frames_of_silence():
    pcm, end = plan.heard(np.full(4800, 0.5, np.float32), 13, 100)
    assert pcm.size == 116 * FRAME and end == 15 and pcm.dtype == np.float32
    assert (
        not pcm[: 13 * FRAME].any() and pcm[13 * FRAME : 13 * FRAME + 4800].all() and not pcm[13 * FRAME + 4800 :].any()
    )
    assert plan.heard(np.ones(2 * FRAME, np.float32), 0, 0)[1] == 1


def test_the_items_of_a_stored_set_are_what_the_engine_runs_for_its_kind(homes):
    monologue = clip("m-0", 0, "monologue", clauses=[0.8, 1.21])
    index = sets.load(homes / stored(homes, "e2", [{"id": "m-0", "clips": [monologue]}]))
    (item,), interrupted = plan.stored(index, None)
    assert interrupted is None and item["pcm"].size == (tasks.BEFORE + 3 + tasks.AFTER) * FRAME
    assert {key: item[key] for key in ("id", "start", "end", "clauses")} == {
        "id": "m-0",
        "start": tasks.BEFORE,
        "end": tasks.BEFORE + 2,
        "clauses": [tasks.BEFORE + 10, tasks.BEFORE + 15],  # the frames in which 0.8 s and 1.21 s lie
    }
    questions = [{"id": f"q-{k}", "clips": [clip(f"q-{k}", 0), clip(f"q-{k}", 1, "barge")]} for k in range(6)]
    index = sets.load(homes / stored(homes, "e4", questions))
    items, interrupted = plan.stored(index, 3)
    assert [one["id"] for one in items] == ["q-0", "q-2", "q-4"]  # spread over the set
    assert (items[0]["start"], items[0]["end"], items[0]["pause"]) == (chain.LEAD, chain.LEAD + 2, None)
    assert items[0]["pcm"].size == (chain.LEAD + 3 + chain.TAIL) * FRAME and items[0]["barge"].size == 10 * FRAME
    answers = [{"end": 15, "loud": [0] * 18 + [1] * long + [0] * 60} for long in (40, 20, 32)]
    made = interrupted(answers)  # the second answer is too short to be interrupted
    assert [(one["id"], one["clip_id"], one["until"]) for one in made] == [("q-0", "q-0", 58), ("q-4", "q-4", 50)]
    assert made[0]["clip"].size == 10 * FRAME and made[0]["pcm"].size == items[0]["pcm"].size + 10 * FRAME
    paused = clip("p-0", 0, "statement", speech=[0.02, 0.19], pause=[0.08, 0.17])
    (item,), interrupted = plan.stored(sets.load(homes / stored(homes, "e1", [{"id": "p-0", "clips": [paused]}])), None)
    assert interrupted is None and item["pcm"].size == (chain.LEAD + 3 + tasks.AFTER) * FRAME
    assert (item["start"], item["end"], item["pause"]) == (chain.LEAD, chain.LEAD + 2, [chain.LEAD + 1, chain.LEAD + 2])
    with pytest.raises(ValueError, match="p-1: no pause inside the speech"):
        stored(
            homes, "e1", [{"id": "p-1", "clips": [clip("p-1", 0, "statement", speech=[0.1, 0.5], pause=[0.5, 0.6])]}]
        )
    index = sets.load(homes / stored(homes, "cer", [{"id": "r-0", "clips": [clip("r-0", 0) | {"text": "はい。"}]}]))
    with pytest.raises(ValueError, match="set 'cer-made': the engine runs no set of the kind cer"):
        plan.stored(index, None)


def test_a_plan_runs_stored_sets_one_after_the_other_in_one_open_engine(homes, tmp_path):
    talks = [{"id": f"c-{k}", "clips": [clip(f"c-{k}", turn) for turn in range(5)]} for k in range(2)]
    check = {"turn": 1, "type": "name", "distance": "next"}
    facts = [
        {"id": "f-0", "clips": [clip("f-0", 0, "fact"), clip("f-0", 1)], "checks": [check | {"answer": ["あああ"]}]},
        {"id": "f-1", "clips": [clip("f-1", 0, "fact"), clip("f-1", 1)], "checks": [check | {"answer": ["佐藤"]}]},
    ]
    barges = [{"id": f"q-{k}", "clips": [clip(f"q-{k}", 0), clip(f"q-{k}", 1, "barge")]} for k in range(2)]
    names = [stored(homes, "e11", talks), stored(homes, "facts", facts), stored(homes, "e4", barges)]
    names.append(stored(homes, "e2", [{"id": "m-0", "clips": [clip("m-0", 0, "monologue", clauses=[0.1])]}]))
    asked = [{"set": names[0], "how": {"nudge": 0}}, {"set": names[0], "count": 1}]
    asked += [{"set": str(homes / names[1])}, {"set": names[2], "how": {"nudge": 0}}, {"set": names[3]}]
    engine, out = Engine(), tmp_path / "M7-A2" / "run"
    result = plan.main(engine, [], asked, out)
    assert result == json.loads((out / "result.json").read_text(encoding="utf-8")) and result["engine"] == "scripted"
    # One engine, tuned for every run: the settings of a run do not stay for the next one.
    assert [call for call in engine.calls if call != "start"] == [
        "open",
        {"nudge": 0},
        {},
        {},
        {"nudge": 0},
        {},
        "close",
    ]
    assert engine.calls.count("start") == 2 + 1 + 2 + (2 + 2) + 1
    first, second, third, fourth, fifth = result["runs"]
    assert [(one["name"], one["kind"], one["how"], one["items"]) for one in result["runs"]] == [
        ("e11-made", "e11", {"nudge": 0}, 2),
        ("e11-made", "e11", {}, 1),
        ("facts-made", "facts", {}, 2),
        ("e4-made", "e4", {"nudge": 0}, 2),
        ("e2-made", "e2", {}, 1),
    ]
    assert first["E11"]["all_answered"] == 2 and [turn["answered"] for turn in first["E11"]["turns"]] == [2] * 5
    assert [(row["id"], row["turn"], row["answered"]) for row in first["rows"]] == [
        (name, turn, True) for name in ("c-0", "c-1") for turn in range(5)
    ]
    assert first["rows"][0]["delay_s"] == pytest.approx(0.16) and first["rows"][0]["text"] == "あ" * 40
    assert first["seconds"] > 0 and first["audio_s"] == pytest.approx(2 * second["audio_s"])
    assert third["facts"] == {
        "items": 2,
        "right": 1,
        "rate": 0.5,
        "type": {"name": [1, 2]},
        "distance": {"next": [1, 2]},
    }
    assert [row.get("right") for row in third["rows"]] == [None, True, None, False]
    # E4: every item as it is, then with the barge-in 13 frames into its answer; this engine stops at once.
    assert fourth["E4"]["items"] == 2 and fourth["E4"]["stopped"] == 2 and fourth["E4"]["responded"] == 2
    assert [(row["id"], row["interruptible"], row["stopped"], row["stop_s"]) for row in fourth["rows"]] == [
        ("q-0", True, True, 0.0),
        ("q-1", True, True, 0.0),
    ]
    assert fifth["E2"]["items"] == 1 and fifth["rows"][0]["id"] == "m-0"
    traces = [json.loads((out / f"traces-{k}.json").read_text(encoding="utf-8")) for k in range(5)]
    assert [len(one) for one in traces] == [2, 1, 2, 4, 1] and traces[0][1]["id"] == "c-1"
    assert [("at" in one, one["id"]) for one in traces[3]] == [
        (False, "q-0"),
        (False, "q-1"),
        (True, "q-0"),
        (True, "q-1"),
    ]
    assert traces[3][2]["at"] == 18 + 13 and traces[3][2]["clip_frames"] == 10


def test_a_plan_reads_everything_before_the_engine_is_opened_and_a_sealed_set_at_a_gate_alone(homes, tmp_path, used):
    talk = [{"id": "c-0", "clips": [clip("c-0", turn) for turn in range(5)]}]
    name = stored(homes, "e11", talk, split="sealed")
    engine = Engine()
    with pytest.raises(PermissionError, match="sealed"):
        plan.main(engine, [], [{"set": name}], tmp_path / "M7-A2" / "run")
    with pytest.raises(FileNotFoundError, match="no set 'e11-other'"):
        plan.main(engine, [], [{"set": name}, {"set": "e11-other"}], tmp_path / "M7-A2" / "run", gate=4)
    assert engine.calls == []
    plan.main(engine, [], [{"set": name}], tmp_path / "M7-D5" / "20261220T000000Z", gate=4)
    rows = [json.loads(line) for line in used.read_text(encoding="utf-8").splitlines()]
    assert [(one["gate"], one["run"]) for one in rows] == [
        (4, "M7-D5/20261220T000000Z")
    ]  # a plan that did not start used nothing
    assert engine.calls == ["open", "start", "close"]  # no run names a setting: the engine is not tuned


def test_a_job_notes_its_sealed_sets_once_before_the_plan_and_a_plan_checks_the_head_and_native_mode_first(
    homes, tmp_path, used
):
    talk = [{"id": "c-0", "clips": [clip("c-0", turn) for turn in range(5)]}]
    name, engine = stored(homes, "e11", talk, split="sealed"), Engine()
    run, out = "M7-D5/20261220T000000Z", tmp_path / "M7-D5" / "20261220T000000Z"
    monologue = [{"id": "m-0", "clips": [clip("m-0", 0, "monologue", clauses=[0.8])]}]
    plan.record([{"set": name}, {"set": stored(homes, "e2", monologue)}], 4, run)  # what the job commits first
    plan.main(engine, [], [{"set": name}], out, gate=4)  # the same run reads it: no second line
    plan.record([{"set": name}], 4, "M7-D5/other")
    assert [(one["set"], one["run"]) for one in map(json.loads, used.read_text(encoding="utf-8").splitlines())] == [
        (name, run),
        (name, "M7-D5/other"),
    ]
    native = tmp_path / "native.json"
    with pytest.raises(FileNotFoundError):  # the result of native mode that a run names is not there
        plan.record([{"set": name}, {"set": "facts-x", "native": str(native)}], 4, "M7-D5/third")
    native.write_text(json.dumps({"sets": [{"name": "facts-y", "rows": []}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="no set 'facts-x' of native mode"):
        plan.main(engine, [], [{"set": name}, {"set": "facts-x", "native": str(native)}], out, gate=4)
    with pytest.raises(ValueError, match="sets the head: the engine has none"):  # --head was not given
        plan.main(engine, [], [{"set": name, "how": {"head": True}}], out, gate=4)
    assert len(used.read_text(encoding="utf-8").splitlines()) == 2 and engine.calls == ["open", "start", "close"]


def test_a_job_at_a_gate_notes_nothing_unless_the_pack_and_the_head_it_names_are_there(homes, tmp_path, used):
    talk = [{"id": "c-0", "clips": [clip("c-0", turn) for turn in range(5)]}]
    sealed = [{"set": stored(homes, "e11", talk, split="sealed"), "how": {"head": True}}]
    pack, head = tmp_path / "M7-C2" / "p", tmp_path / "M7-D3" / "h"
    with pytest.raises(ValueError, match="no head is named"):  # --head was left out
        plan.record(sealed, 4, "M7-D5/a", str(pack))
    with pytest.raises(FileNotFoundError, match="model.pt is not there"):  # a pack of another name
        plan.record(sealed, 4, "M7-D5/a", str(pack), str(head))
    (pack / "checkpoints" / "thinker").mkdir(parents=True)
    (pack / "checkpoints" / "thinker" / "model.pt").touch()
    with pytest.raises(FileNotFoundError, match="pack.pt is not there"):
        plan.record(sealed, 4, "M7-D5/a", str(pack), str(head))
    assert not used.exists()  # no line of a job that cannot run
    head.mkdir(parents=True)
    (head / "pack.pt").touch()
    assert plan.record(sealed, 4, "M7-D5/a", str(pack), str(head)) == ["e11-made"]
    assert [json.loads(line)["run"] for line in used.read_text(encoding="utf-8").splitlines()] == ["M7-D5/a"]


def item(name, pause=None):
    """A question in the frames 5 to 20 of 110, as `tasks.item` gives one."""
    pcm = np.zeros(110 * FRAME, np.float32)
    pcm[5 * FRAME : 21 * FRAME] = 0.5
    return {"id": name, "voice": "u180", "pcm": pcm, "start": 5, "end": 20, "pause": pause, "reference": "はい。"}


def test_a_plan_runs_the_modes_over_the_records_of_dev_and_an_item_as_it_is_once_for_each_setting(
    tmp_path, monkeypatch
):
    read = []

    def dev_items(folders, count, paused):
        read.append((folders, count, paused))
        return [item(f"s-{k}", [10, 12]) for k in range(paused)] or [item(f"s-{k}") for k in range(4)]

    monologue = item("m-0") | {"clauses": [10]}
    del monologue["pause"], monologue["reference"]
    talks = [{"ids": ["s-0", "s-1"], "clips": [np.full(4800, 0.5, np.float32)] * 5}]
    monkeypatch.setattr(run, "dev_items", dev_items)
    monkeypatch.setattr(run, "monologue_items", lambda folders, count: read.append((folders, count)) or [monologue])
    monkeypatch.setattr(run, "chain_items", lambda folders, count, turns: read.append((folders, count, turns)) or talks)
    monkeypatch.setattr(
        run, "backchannel_clips", lambda bank: [(f"{bank}/un.wav", np.full(2 * FRAME, 0.5, np.float32))]
    )
    off = {"nudge": 0}
    asked = [{"mode": "E3", "count": 2}, {"mode": "E4", "count": 2}, {"mode": "E5", "count": 2}]
    asked += [{"mode": "E4", "count": 4, "how": off}, {"mode": "E3", "count": 2, "how": off}]
    asked += [{"mode": "E1", "count": 3, "how": off}, {"mode": "E2", "count": 1, "data": ["M4-02/b"]}]
    asked += [{"mode": "E11", "count": 1}]
    engine = Engine()
    result = plan.main(engine, ["M1-10/a"], asked, tmp_path / "run", bank="bank")
    # The records are read once for E3, E4 and E5, and before the engine is opened.
    assert read == [(["M1-10/a"], 10**9, 0), (["M1-10/a"], 0, 3), (["M4-02/b"], 1), (["M1-10/a"], 1, 5)]
    tuned = [call for call in engine.calls if isinstance(call, dict)]
    no_tone = {"floor": False}  # a mode over the records of dev leaves out the room tone that they have
    assert tuned == [no_tone] * 3 + [no_tone | off] * 3 + [no_tone] * 2
    # An item as it is runs once for a setting: E4 and E5 use the traces of E3, and E3 those of E4.
    starts = "".join("s" if call == "start" else "|" for call in engine.calls).strip("|").split("|")
    assert [len(one) for one in starts] == [2, 2, 2, 4 + 4, 0, 3, 1, 1]
    assert [(one["name"], one["kind"], one["items"]) for one in result["runs"]] == [
        ("E3", "E3", 2),
        ("E4", "E4", 2),
        ("E5", "E5", 2),
        ("E4", "E4", 4),
        ("E3", "E3", 2),
        ("E1", "E1", 3),
        ("E2", "E2", 1),
        ("E11", "E11", 1),
    ]
    e3, e4, e5, wide, again, e1, e2, e11 = result["runs"]
    assert (
        e3["E3"]["takeovers"] == 2
        and [row["id"] for row in e3["rows"]] == ["s-0", "s-2"]
        and e3["rows"] == again["rows"]
    )
    assert e4["E4"]["items"] == 2 and e4["E4"]["stopped"] == 2 and [row["id"] for row in e4["rows"]] == ["s-0", "s-2"]
    assert e4["audio_s"] > 0 and again["audio_s"] == 0  # nothing was stepped for the second E3
    # The backchannel of two frames makes this engine pause for four: that is no end of its speech.
    assert e5["E5"] == {"items": 2, "interrupted": 2, "continued": 2, "rate": 1.0, "false": 0}
    assert e5["rows"] == [{"id": name, "interruptible": True, "continued": True} for name in ("s-0", "s-2")]
    assert wide["E4"]["items"] == 4 and [row["id"] for row in wide["rows"]] == ["s-0", "s-1", "s-2", "s-3"]
    assert e1["E1"]["items"] == 3 and [row["taken"] for row in e1["rows"]] == [False] * 3
    assert e2["E2"]["items"] == 1 and e11["E11"]["conversations"] == 1 and e11["rows"][4]["id"] == "s-0"
    traces = json.loads((tmp_path / "run" / "traces-1.json").read_text(encoding="utf-8"))
    assert [("at" in one, one["id"]) for one in traces] == [
        (False, "s-0"),
        (False, "s-2"),
        (True, "s-0"),
        (True, "s-2"),
    ]
    assert traces[2]["clip_id"] == "s-1"  # the question of the next item of the voice is spoken into the answer
    with pytest.raises(ValueError, match="no mode 'E7'"):
        plan.main(engine, ["M1-10/a"], [{"mode": "E7", "count": 1}], tmp_path / "run")


@pytest.mark.parametrize("name", sorted(PLANS))
def test_every_plan_of_configs_eval_runs_a_set_or_a_mode_with_keys_that_plan_reads(name):
    for entry in PLANS[name]:
        assert ("set" in entry) != ("mode" in entry) and set(entry) <= {"set", "mode", "how", "count", "native", "data"}
        assert isinstance(entry.get("how", {}), dict) and entry.get("count", 1) > 0
        assert "set" in entry or (entry["mode"] in {*plan.SCORES, "E11"} and "count" in entry)


def test_the_plan_of_3b_s_end_runs_decision_0143_s_sets_at_temperature_one_without_the_nudge():
    """Decision 0143's check at the end of C2's 3b, measured as the second C1 arm's numbers were: E1 of the records of
    `dev` (its sentence ends), E11 on both sets, and the real-voice E1 set with its silenced copies (decision 0140)."""
    runs = PLANS["c2_3b_end.json"]
    assert all(entry["how"] == {"nudge": 0, "silence_temperature": 1.0} for entry in runs)
    assert [(entry.get("set", entry.get("mode")), entry.get("count")) for entry in runs] == [
        ("E1", 100),
        ("e11-dev-voices", 40),
        ("e11-common-voice-dev", 40),
        ("e1-jchat-dev", None),
        ("e1-jchat-dev-v2", 300),
        ("e1-jchat-dev-v2-silence", 300),
    ]


def test_the_plan_of_4a_s_end_is_that_of_3b_s_end_and_e4():
    """Decision 0145 compares 4a's end with 3b's before 4b: the same runs measured the same way, and E4 of 60 records
    as the second C1 arm's was measured."""
    how = {"nudge": 0, "silence_temperature": 1.0}
    assert PLANS["c2_4a_end.json"] == [*PLANS["c2_3b_end.json"], {"mode": "E4", "how": how, "count": 60}]


def test_the_plans_of_c4_are_the_baseline_plans_at_c2_s_decoding_and_with_the_nudge():
    """C4 measures C2's pack as A2 measured the baseline, row for row: the baseline's runs at the decoding of C2's
    ends, but those that 4b's end has already (E11 on the two dev sets, E1, E4), and the runs of the baseline without
    the nudge once more with it."""
    off, on = {"nudge": 0, "silence_temperature": 1.0}, {"nudge": 4.0, "silence_temperature": 1.0}
    end = PLANS["c2_4a_end.json"]
    assert all(run["how"] == off for run in end)
    has = {(run.get("set") or run["mode"], run.get("count")) for run in end}
    for name, skipped in (("chains", 2), ("facts", 0), ("records", 2)):
        base = [run | {"how": off} for run in PLANS[f"baseline_{name}.json"]]
        left = [run for run in base if (run.get("set") or run["mode"], run["count"]) not in has]
        assert PLANS[f"c4_{name}.json"] == left and len(base) - len(left) == skipped
    assert PLANS["c4_nudge.json"] == [run | {"how": on} for run in PLANS["baseline_off.json"]]
    assert all(run["how"] == {"nudge": 0} for run in PLANS["baseline_off.json"])


def test_the_gate_s_plans_read_the_sealed_sets_as_they_are_and_their_dry_runs_are_the_same_on_dev():
    """D5 reads each sealed set at gate 4, as it is, as the gate's bars and C4's limits were read (decision 0169;
    the page sends the microphone as PCM16): the mouth at C4's decoding (decision 0160), M4-03 as it was served on
    the same fact sets, and the head (bias 0, no safety net: decision 0162) on items that the mouth alone has too:
    real speech's facts against native mode, E11 and E4. The head's runs over the records of dev are a plan of
    their own, read before its sealed one. Each sealed plan runs first on dev at 3 items a run, the same runs but
    for the split, and no other plan names a sealed set."""
    off, served = {"nudge": 0, "silence_temperature": 1.0}, {"nudge": 4.0, "silence_temperature": 0.0}
    gate = {f"d5_{name}.json": PLANS[f"d5_{name}.json"] for name in ("mouth", "baseline", "head")}
    mouth, base, head = gate.values()
    stored = [run for runs in gate.values() for run in runs]
    assert all("sealed" in run["set"] and not run["set"].endswith(("-opus16", "-ns")) for run in stored)
    assert all(run["how"] == off for run in mouth) and all(run["how"] == served for run in base)
    assert all(run["how"] == {"head": True} | off for run in head + PLANS["d5_head_dev.json"])
    assert {run["set"][: run["set"].index("-")] for run in mouth} == {"e11", "facts", "e4", "e2"}
    assert {run["set"].split("-")[1] for run in mouth} == {"sealed", "ojt", "common"}  # the three unheard groups
    assert base == [run | {"how": served} for run in mouth if run["set"].startswith("facts-")]
    real = [run for run in mouth if run["set"] == "facts-common-voice-sealed"]
    assert [run["count"] for run in real] == [45]  # all its items
    assert [{key: run[key] for key in ("set", "count")} for run in head] == [
        {key: run[key] for key in ("set", "count")}
        for run in real + [run for run in mouth if run["set"].startswith(("e11-", "e4-"))]
    ]
    assert [run.get("native") for run in head] == ["/runs/M7-D5/native-sealed.json"] + [None] * (len(head) - 1)
    data = [f"M1-10/20261204T{time}Z" for time in ("183509", "183544", "183619", "183654", "185023", "185058")]
    assert PLANS["d5_head_dev.json"] == [
        {"mode": mode, "how": {"head": True} | off, "count": count, "data": data}
        for mode, count in (("E3", 60), ("E4", 60), ("E5", 60), ("E1", 100))
    ]
    for name, runs in gate.items():
        dry = [
            run
            | {"count": 3, "set": run["set"].replace("sealed", "dev")}
            | ({"native": "/runs/M7-A7/20261209T070833Z/result.json"} if "native" in run else {})
            for run in runs
        ]
        assert PLANS[name.replace("d5_", "d5_dry_")] == dry
    others = [run for name, runs in PLANS.items() if name not in gate for run in runs]
    assert not any("sealed" in run.get("set", "") for run in others)
