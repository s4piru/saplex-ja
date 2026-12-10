"""Stage C of plan v2 on tiny thinkers (docs/spec/04-thinker-training.md, "Stage C of plan v2"): the tables of the
stage files, a short run, the updates of stage 1b among those of a stage, the KL that holds their answers to the
pack of 1b, the long gaps of stage 3b and the switch of the real conversations; and what stays as it was."""

import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ("model", "cloud")]
import test_student_script  # noqa: E402
from test_duplex_loss import W, state_of  # noqa: E402
from test_fresh_1b import folder_of, row  # noqa: E402
from test_record_waves import FLAC, sounds, voiced  # noqa: E402, F401
from test_student_script import digits, windows  # noqa: E402
from test_thinker import VOCAB  # noqa: E402
from test_thinker_ear import student  # noqa: E402
from test_thinker_train import END, PAD, SETTINGS, SPEC, Tok, example, model, turn, windows_folder  # noqa: E402

from saplex.datagen.user_side import stage_data  # noqa: E402
from saplex.model import thinker  # noqa: E402
from saplex.train import duplex_data, loop, thinker_data, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
script = test_student_script.script  # the script with the ids of the tiny thinker, and audio files that are arrays
ROOT = Path(__file__).parents[2]
STEP = thinker_data.STEP
RECORDS = ("2", "3a", "3b", "4a", "4b")  # the stages of stage C
RATES = {"lora": 1e-2, "rows": 3e-2, "proj": 1e-3, "adapter": 1e-3}


def test_the_stage_files_load_with_the_keys_of_plan_v2_and_the_manifest_names_the_data_of_every_stage():
    read = {stage: tomllib.loads((ROOT / f"configs/stages/{stage}.toml").read_text("utf-8")) for stage in RECORDS}
    tables = {stage: settings.get("v2", {}) for stage, settings in read.items()}
    assert {stage: sorted(table) for stage, table in tables.items()} == {
        "2": ["ear", "hold", "steps"],
        "3a": ["ear", "hold"],
        "3b": ["ear", "gap_s", "gaps", "hold", "steps"],
        "4a": [],
        "4b": ["basis"],
    }
    assert all(0.10 <= tables[stage]["ear"] <= 0.20 and tables[stage]["hold"] > 0 for stage in ("2", "3a", "3b"))
    assert (tables["3b"]["gaps"], tables["3b"]["gap_s"]) == (0.1, [2.0, 10.0]) and 0.10 <= tables["4b"]["basis"] <= 0.20
    # The updates of a whole run are those of M4-03 (docs/reports/M4-03-stage4.md).
    assert [(read[s] | tables[s])["steps"] for s in RECORDS] == [3000, 3375, 1500, 1000, 1000]
    # The data: whatever the manifest of the user side names for the stage, with the barge-ins of M7-A4 from 4a on.
    named = {stage: stage_data(f"{ROOT}/configs/data/user_side_mix.json:{stage}").split(",") for stage in RECORDS}
    sets = tomllib.loads((ROOT / "configs/data/user_side.toml").read_text("utf-8"))["sets"]
    assert all(named.values()) and named["2"] == named["3a"]
    assert set(named["3b"]) < set(named["4a"]) < set(named["4b"])
    assert set(named["4a"]) & set(sets["bargein"]) and not set(named["3b"]) & set(sets["bargein"])
    assert all(folder.startswith("M7-A4/") for folder in sets["bargein"])


def test_the_entry_reads_the_table_with_its_flag_alone_and_a_fraction_scales_a_short_run(monkeypatch):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    job = Job({"reached": 1, "steps": 1, "seconds": {"load": 1.0}, "log": None, "allocated": 0})
    monkeypatch.setattr(script, "train_job", job)

    def asked(**named):
        job.asked.clear()
        script.train.info.raw_f(data="M2-04/a", start="M4-03/x", **named)
        return job.asked[1][3]

    # Without the flag the settings of a stage are what they were: nothing of the table reaches the job.
    file = tomllib.loads((ROOT / "configs/stages/3b.toml").read_text("utf-8"))
    table, own = file.pop("v2"), file.pop("student")
    assert asked(stage="3b") == file | {"student": own | {"steps": 1000}}
    assert asked(stage="2") == {"steps": 1125, "batch": 8, "accumulate": 1, "rates": {"lora": 1e-4, "rows": 1e-3}}
    # With it, the table lies over them, with the pack of 1b, its questions and the settings of its updates.
    ears = {"anchor": "M4-03/b", "asked": "M7-B4/q/train-000", "heard": "w", "dev": "M7-B4/q/dev-000"}
    found = asked(stage="3b", v2=True, fraction=0.25, **ears)
    lines = tomllib.loads((ROOT / "configs/stages/1b.toml").read_text("utf-8"))
    assert found == file | table | {
        "v2": True,
        "steps": 375,  # a quarter of the 1,500 of M4-03, with a checkpoint and a pack every 62 updates
        "every": 62,
        "anchor": "M4-03/b",
        "asked": "M7-B4/q/train-000",
        "unseen": "M7-B4/q/dev-000",  # the dev questions, whose recordings the read-out leaves out
        "ears": lines,
        "student": own | {"steps": 375, "every": 62},
    }
    assert (
        job.asked[1][-1] == "w" and found["warm"] == 0.03
    )  # no dev measure: the job is not given `dev`  # the warm-up and the cosine are shares of the run
    assert [asked(stage=s, v2=True, fraction=0.25, **ears)["steps"] for s in RECORDS] == [750, 844, 375, 250, 250]
    whole = asked(stage="2", v2=True, **ears)
    assert whole["steps"] == 3000 and "every" not in whole  # a whole run: the checkpoints of the loop
    assert asked(stage="2", v2=True, steps=10, **ears)["steps"] == 10
    late = asked(stage="4a", v2=True, fraction=0.25)  # no table: the barge-ins are in its data
    assert late["v2"] and late["every"] == 62 and not {"ear", "hold", "anchor", "ears", "basis"} & set(late)
    # Without the pull to stage 1b: the long gaps of 3b alone, and no pack of 1b is asked for.
    loose = asked(stage="3b", v2=True, fraction=0.25, unheld=True)
    assert loose == {
        key: value for key, value in found.items() if key not in ("ear", "hold", "anchor", "asked", "unseen", "ears")
    }
    assert loose["gaps"] == 0.1 and loose["steps"] == 375
    # The pauses inside the user's turns: the share and the run of the places, in a stage of dialogues.
    paused = asked(stage="4a", v2=True, fraction=0.25, pauses="M7-C1/20261210T060000Z:0.5")
    assert paused["pauses"] == [0.5, "M7-C1/20261210T060000Z"] and paused["pause_s"] == [0.4, 1.5]
    assert "pauses" not in late and "pause_s" not in late
    # The real conversations are read only when their folders are named.
    assert "basis" not in asked(stage="4b", v2=True) and "basis" not in asked(stage="4b")
    assert asked(stage="4b", v2=True, basis="/data/basis/records/r")["basis"] == [0.15, "/data/basis/records/r"]
    for named, message in (
        ({"stage": "2", "v2": True, "anchor": "M4-03/b", "asked": "q"}, "needs --anchor, --asked and --heard"),
        ({"stage": "2", "anchor": "M4-03/b"}, "are for --v2"),
        ({"stage": "3b", "unheld": True}, "are for --v2"),
        ({"stage": "3b", "pauses": "M7-C1/r:0.5"}, "are for --v2"),
        ({"stage": "2", "v2": True, "pauses": "M7-C1/r:0.5", **ears}, "--pauses is for the stages of dialogues"),
        ({"stage": "4b", "basis": "/data/basis/records/r"}, "are for --v2"),
    ):
        with pytest.raises(ValueError, match=message):
            asked(**named)


def test_the_steps_set_aside_are_their_share_and_the_micro_batches_of_a_step_are_drawn_as_before():
    found = [thinker_train.turn(3, 150, step) for step in range(2000)]
    assert [at for at in found if at is not None] == list(range(300))  # numbered in their order
    assert sum(at is not None for at in found[:1000]) == 150
    assert found == [thinker_train.turn(3, 150, step) for step in range(2000)]  # of the seed and the step alone
    assert found[:1000] != [thinker_train.turn(4, 150, step) for step in range(1000)]
    assert [thinker_train.turn(0, 1000, step) for step in (0, 5, 1001)] == [0, 5, 1001]
    # The micro-batches of a step: the picks of the step in their order, every second one of streams.
    seen = []

    def made(index, **how):
        seen.append((index, how))
        return example(index)

    settings, chosen = {"batch": 3, "accumulate": 4, "streams": 60}, thinker_train.picks(32, 12, 5, 7)
    window = thinker_train.drawn(32, made, settings, 5, PAD, 7)
    assert seen == [(index, {"stream": True} if k // 3 % 2 else {}) for k, index in enumerate(chosen)]
    for k, batch in enumerate(window):
        old = thinker_data.batch([example(index) for index in chosen[3 * k : 3 * k + 3]], PAD)
        assert set(batch) == set(old) and all(np.array_equal(batch[name], old[name]) for name in old)
    seen.clear()
    thinker_train.drawn(32, made, settings, 5, PAD, 7, 1)  # in turn from one update to the next
    assert [how for _, how in seen[::3]] == [{"stream": True}, {}, {"stream": True}, {}]
    seen.clear()
    thinker_train.drawn(32, made, {"batch": 3, "accumulate": 4}, 5, PAD, 7, 1)
    assert [how for _, how in seen] == [{}] * 12


def test_a_window_of_stage_1b_that_the_memory_fails_is_not_tried_again_as_single_examples(script, tmp_path):
    seen = []

    def failing(model, window):
        seen.append([len(batch["ids"]) for batch in window])
        raise torch.OutOfMemoryError("out of memory")

    net, ids = torch.nn.Linear(1, 1), torch.zeros(2, 3)
    tmp_path.joinpath("run").mkdir()
    spared = script.spared(failing, tmp_path / "run")
    assert spared(net, [{"ids": ids}]) is None and seen == [[2], [1, 1]]  # a window of the stage: whole, then split
    assert spared(net, [{"ids": ids, "prompt": ids}]) is None and seen[2:] == [[2]]  # one of stage 1b: left out
    assert (tmp_path / "run/skipped.txt").read_text(encoding="utf-8") == "out of memory\n" * 2


def test_a_run_without_steps_set_aside_is_bit_for_bit_the_run_of_before(tmp_path):
    settings, late = SETTINGS | {"steps": 12, "batch": 4, "accumulate": 2}, time.time() + 600
    tiny, old = model(), model()
    assert thinker_train.run(tmp_path / "a", tiny, "2", settings, 32, example, PAD, 0, "m", late) == 12
    # The loop as `run` had it before `drawn` and `aside`.
    named, adam = thinker_train.optimizer(old, "2", settings["rates"])
    update = thinker_train.one_stream()

    def batches(step):
        torch.manual_seed(step)
        chosen = thinker_train.picks(32, 8, 0, step)
        return [thinker_data.batch([example(i) for i in chosen[4 * k : 4 * k + 4]], PAD) for k in range(2)]

    learn = lambda window: update(old, window)  # noqa: E731
    loop.train(tmp_path / "b", named, adam, 12, batches, learn, 0, "m", late, warm=None, clip=thinker_train.CLIP)
    ours, theirs = thinker.trainable_state(tiny), thinker.trainable_state(old)
    assert all(torch.equal(ours[key], theirs[key]) for key in ours)
    assert not torch.equal(ours["pin"], thinker.trainable_state(model())["pin"])


def talk(index, more=9):
    """A record of `voiced` with a second turn of the user: 4 frames behind the SS of the agent, to the end."""
    one = voiced(index)
    ss, rng = one["label"].index(SPEC.ss), np.random.default_rng(index)
    one["fed"], one["label"] = one["fed"] + [SPEC.pad] * more, one["label"] + [SPEC.pad] * more
    one["user_codes"] = np.concatenate([one["user_codes"], rng.integers(thinker.CARD, size=(more, 8))])
    one["meta"].frames = frames = len(one["fed"])
    FLAC[one["audio"]] = (rng.standard_normal((1920 * frames, 2)).astype(np.float32), 24000)
    one["meta"].events[1]["ss_f"] = ss
    one["meta"].events.append({"type": "user_turn", "start_f": ss + 5, "end_f": frames - 2})
    return one


def test_a_long_gap_repeats_the_users_channel_behind_the_agents_turn_and_keeps_wave_and_codes_aligned(sounds):  # noqa: F811
    one = talk(3)
    one["wave"] = duplex_data.user_wave(one)
    frames, (first, agent, second) = len(one["fed"]), one["meta"].events
    ss = agent["ss_f"]
    first["end_f"] = ss - 16  # the user's question ends 16 frames before the SS: its tail is 13 frames at most
    quiet = first["end_f"] + 13
    made = duplex_data.long_gaps(one, SPEC, 1.0, (2.0, 2.0), np.random.default_rng(0))
    at, more = ss + 3, 25 - 4  # the middle of the gap of 4 frames, which becomes 2 s long
    again = np.resize(np.arange(max(quiet, at - more), at), more)
    assert again.min() == ss - 3 and len(set(again)) == 6  # the six quiet frames before, as often as needed
    assert {name: len(value) for name, value in made.items()} == {
        "fed": frames + more,
        "label": frames + more,
        "user_codes": frames + more,
        "wave": STEP * (frames + more),  # 1,280 samples a frame
    }
    whole = slice(at, at + more)
    assert (made["fed"][whole] == SPEC.pad).all() and (made["label"][whole] == SPEC.pad).all()
    assert np.array_equal(made["user_codes"][whole], one["user_codes"][again])
    assert np.array_equal(made["wave"].reshape(-1, STEP)[whole], one["wave"].reshape(-1, STEP)[again])
    for name, step in (("fed", 1), ("label", 1), ("user_codes", 1), ("wave", STEP)):  # around it: as it was
        before = np.asarray(one[name])
        assert np.array_equal(made[name][: step * at], before[: step * at])
        assert np.array_equal(made[name][step * (at + more) :], before[step * at :])
    assert made["wave"].dtype == np.float32 and len(one["fed"]) == frames  # the record is not changed
    # No gap is made longer: with a share of 0, where it is as long already, and where the user speaks over the turn.
    for share, seconds, start in ((0.0, (2.0, 2.0), ss + 5), (1.0, (0.2, 0.3), ss + 5), (1.0, (2.0, 2.0), ss - 1)):
        second["start_f"] = start
        same = duplex_data.long_gaps(one, SPEC, share, seconds, np.random.default_rng(0))
        assert all(np.array_equal(same[name], np.asarray(one[name])) for name in same)
    # A sound of the user in the turn (4b) is not repeated, nor the 13 frames behind it, which may hold its tail:
    # the frames behind those are, and with none of them before the middle of the gap the record is left alone.
    second["start_f"] = ss + 5
    one["meta"].events.append({"type": "user_aizuchi", "start_f": ss - 17, "end_f": ss - 12})
    late = duplex_data.long_gaps(one, SPEC, 1.0, (2.0, 2.0), np.random.default_rng(0))
    assert np.array_equal(late["user_codes"][whole], one["user_codes"][np.resize([ss + 1, ss + 2], more)])
    one["meta"].events[-1]["end_f"] = ss - 8
    same = duplex_data.long_gaps(one, SPEC, 1.0, (2.0, 2.0), np.random.default_rng(0))
    assert all(np.array_equal(same[name], np.asarray(one[name])) for name in same)
    # The length is drawn: 2 to 10 s from the SS to the user's speech, and without a wave the codes alone.
    one["meta"].events.pop()
    plain = {name: value for name, value in one.items() if name != "wave"}
    sizes = [
        len(duplex_data.long_gaps(plain, SPEC, 1.0, (2.0, 10.0), np.random.default_rng(seed))["fed"]) - frames + 4
        for seed in range(40)
    ]
    assert min(sizes) >= 25 and max(sizes) <= 125 and len(set(sizes)) > 20
    assert set(duplex_data.long_gaps(plain, SPEC, 1.0, (2.0, 2.0), np.random.default_rng(0))) == set(made) - {"wave"}


def test_a_turn_that_the_user_spoke_over_from_before_its_se_gets_no_gap_in_the_agents_next_turn():
    """The user starts before the SE of the turn spoken over (a barge-in record): the user's next turn behind that
    SE is the one after the agent's next turn, and frames put before it would land inside that turn."""
    rng = np.random.default_rng(0)
    events = [
        {"type": "user_turn", "start_f": 2, "end_f": 20},
        {"type": "agent_turn", "se_f": 40, "ss_f": 44, "yielded": True},  # cut short: the user speaks over it
        {"type": "user_turn", "start_f": 39, "end_f": 60},
        {"type": "agent_turn", "se_f": 80, "ss_f": 100, "yielded": False},
        {"type": "user_turn", "start_f": 120, "end_f": 140},
    ]
    one = {"meta": SimpleNamespace(id="b", events=events), "fed": [SPEC.pad] * 150, "label": [SPEC.pad] * 150}
    one["user_codes"] = rng.integers(thinker.CARD, size=(150, 8))
    made = duplex_data.long_gaps(one, SPEC, 1.0, (10.0, 10.0), np.random.default_rng(0))
    more = 125 - 19  # the gap of 19 frames behind the second turn alone, to 10 s: not the 75 behind the first
    assert len(made["fed"]) == 150 + more
    assert np.array_equal(made["user_codes"][:101], one["user_codes"][:101])  # nothing before the second SS
    assert np.array_equal(made["user_codes"][-30:], one["user_codes"][-30:])
    events[2]["start_f"] = 42  # the same with the user from behind the SE on, as the records of M7-A4 have it
    again = duplex_data.long_gaps(one, SPEC, 1.0, (10.0, 10.0), np.random.default_rng(0))
    assert all(np.array_equal(again[name], made[name]) for name in made)


def test_a_pause_inside_a_turn_of_the_user_is_the_room_of_the_record_and_the_agent_holds_through_it(
    script, tmp_path, monkeypatch
):
    rng = np.random.default_rng(0)
    events = [
        {"type": "user_turn", "start_f": 5, "end_f": 30, "pause": []},
        {"type": "agent_turn", "se_f": 33, "ss_f": 90},
        {"type": "user_turn", "start_f": 95, "end_f": 130, "pause": []},
        {"type": "agent_turn", "se_f": 133, "ss_f": 145},
    ]
    fed = [SPEC.pad] * 150
    one = {"meta": SimpleNamespace(id="p", events=events), "fed": fed, "label": list(fed), "places": [12, 110]}
    one |= {"user_codes": rng.integers(thinker.CARD, size=(150, 8)), "wave": rng.standard_normal(150 * STEP)}
    cuts = duplex_data.pause_cuts(one, 1.0, (1.0, 1.0), np.random.default_rng(0))
    # The room: the longest stretch without the user, from 13 frames behind a sound to 2 before the next (43 to 92).
    assert [at for at, _ in cuts] == [12, 110] and all(np.array_equal(again, np.arange(43, 55)) for _, again in cuts)
    made = duplex_data.spliced(one, SPEC, cuts)  # 1 s is 12 frames, put in before the frames 12 and 110
    assert len(made["fed"]) == 174 and len(made["wave"]) == 174 * STEP
    for first, at in ((12, 12), (122, 110)):
        assert (made["label"][first : first + 12] == SPEC.pad).all() and (
            made["fed"][first : first + 12] == SPEC.pad
        ).all()
        assert np.array_equal(made["user_codes"][first : first + 12], one["user_codes"][43:55])
        assert np.array_equal(made["wave"].reshape(-1, STEP)[first : first + 12], one["wave"].reshape(-1, STEP)[43:55])
        assert np.array_equal(made["user_codes"][first + 12 : first + 14], one["user_codes"][at : at + 2])
    assert np.array_equal(made["user_codes"][24:122], one["user_codes"][12:110])  # between them: as it was
    # The share and the length are drawn: no pause with a share of 0, 0.4 to 1.5 s with those seconds.
    assert duplex_data.pause_cuts(one, 0.0, (1.0, 1.0), np.random.default_rng(0)) == []
    sizes = {
        len(again)
        for seed in range(40)
        for _, again in duplex_data.pause_cuts(one, 1.0, (0.4, 1.5), np.random.default_rng(seed))
    }
    assert min(sizes) >= 5 and max(sizes) <= 19 and len(sizes) > 8
    # The trainer draws the pauses and the long gaps of a record with its id, the same whenever it is read.
    settings = {"gaps": 1.0, "gap_s": [4.0, 4.0], "pauses": [1.0, "M7-C1/places"], "pause_s": [1.0, 1.0]}
    both = script.gapped(one, settings)
    alone = script.gapped(one, {key: settings[key] for key in ("pauses", "pause_s")})
    assert len(alone["fed"]) == 174 and len(both["fed"]) == 174 + 50 - 4  # and the gap behind the first turn, to 4 s
    assert np.array_equal(both["fed"], script.gapped(one, settings)["fed"]) and both["meta"] is one["meta"]
    assert script.frames_of("3b", one, settings | {"frames": 2048}) == 220
    assert script.frames_of("3b", one, settings | {"frames": 200}) == 200
    # The records of a stage get their places from the run that found them, by folder and by id.
    places = {"M2-04/a": {"p": [12, 110]}, "M2-04/b": {"p": []}}
    tmp_path.joinpath("M7-C1/places").mkdir(parents=True)
    tmp_path.joinpath("M7-C1/places/places.json").write_text(json.dumps(places), encoding="utf-8")
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "dialogues", lambda folders, split: [{"meta": one["meta"], "folder": folders[0]}])
    found = script.placed(["M2-04/a", "M2-04/b"], "M7-C1/places")
    assert [(row["folder"], row["places"]) for row in found] == [("M2-04/a", [12, 110]), ("M2-04/b", [])]
    with pytest.raises(KeyError):
        script.placed(["M2-04/c"], "M7-C1/places")


def test_the_longest_examples_of_a_stage_with_long_gaps_are_ranked_by_their_frames_with_the_gaps(script, sounds):  # noqa: F811
    records = [voiced(0), talk(1), voiced(2), talk(3)]
    for one in records[::2]:  # no gap to make longer, and 10 frames more than the records that have one
        more = records[1]["meta"].frames + 10 - one["meta"].frames
        one["fed"], one["label"] = one["fed"] + [SPEC.pad] * more, one["label"] + [SPEC.pad] * more
        one["user_codes"] = np.concatenate([one["user_codes"], np.zeros((more, 8), int)])
        one["meta"].frames += more
        one["meta"].events[1]["ss_f"] = one["label"].index(SPEC.ss)
    for one in records[1::2]:
        one["meta"].events[0]["end_f"] = one["meta"].events[1]["ss_f"] - 16
    sizes = [one["meta"].frames for one in records]
    settings = {"gaps": 1.0, "gap_s": [2.0, 2.0], "frames": 2048}
    assert set(script.longest("3b", records)[:2]) == {0, 2}  # by the frames of the records
    assert set(script.longest("3b", records, settings=settings)[:2]) == {1, 3}  # with 21 frames more each
    assert [script.frames_of("3b", one, settings) for one in records] == [
        sizes[0],
        sizes[1] + 21,
        sizes[2],
        sizes[3] + 21,
    ]
    assert script.frames_of("3b", records[1], settings | {"frames": 30}) == 30  # the stage cuts there
    assert script.frames_of("3b", records[1], {"frames": 30}) == sizes[1]  # as before without the setting
    assert script.frames_of("4a", records[1], {"frames": 20}) == 20 < sizes[1]  # a stage without long gaps cuts too
    assert len(script.gapped(records[1], settings)["fed"]) == sizes[1] + 21 and len(records[1]["fed"]) == sizes[1]
    assert script.frames_of("2", records[1], settings) == records[1]["label"].index(SPEC.ss)


@pytest.mark.parametrize("heard", [False, True])
def test_stage_3b_draws_the_long_gaps_with_the_record_for_both_ears(script, sounds, monkeypatch, heard):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records, tiny = [talk(index) for index in range(3)], student() if heard else model()
    settings = {"weights": list(W), "beta": 0.4, "frames": 60}
    asked = ("3b", records, None, Tok(), "p")
    _, plain, _ = script.staged(*asked, dict(settings), state_of(tiny), student=heard)
    _, made, update = script.staged(
        *asked, settings | {"gaps": 1.0, "gap_s": [2.0, 2.0]}, state_of(tiny), student=heard
    )
    assert [len(made(i)["ids"]) - len(plain(i)["ids"]) for i in range(3)] == [21, 21, 21]
    again = made(1)
    assert all(np.array_equal(again[name], made(1)[name]) for name in ("ids", "codes", "targets"))  # of the record
    assert again["reference"]["ids"] is again["ids"] and (again["cls"][-30:-10] == 1).all()  # PAD in the gap
    if heard:
        assert len(again["wave"]) == STEP * again["audio"].sum() == STEP * (records[1]["meta"].frames + 21)
    thinker.set_stage(tiny, "3b")
    assert np.isfinite(update(tiny, [thinker_data.batch([made(0), made(2)], PAD)]))
    # Cut behind `frames` frames as before, and with a share of 0.1 most gaps stay.
    _, short, _ = script.staged(*asked, settings | {"frames": 12, "gaps": 1.0, "gap_s": [2.0, 2.0]}, student=heard)
    assert len(short(0)["ids"]) == 2 + 12
    many = [talk(index) for index in range(3, 63)]
    for kept in many:
        kept.pop("audio")  # the Mimi ear reads no audio
    _, some, _ = script.staged("3b", many, None, Tok(), "p", settings | {"gaps": 0.1, "gap_s": [2.0, 10.0]})
    longer = sum(len(some(i)["ids"]) > 2 + many[i]["meta"].frames for i in range(60))
    assert 1 <= longer <= 15


def questions(script, folder, tiny, monkeypatch):
    """The fresh questions and the windows of the read-out for the ear of `tiny`, and a teacher without an opinion."""
    teacher = lambda lm, prompts, written: torch.zeros(sum(map(len, written)), VOCAB)  # noqa: E731
    monkeypatch.setattr(script.japanese, "written_logits", teacher)
    answers = [[22, 20, END], [22, END], [21, END]]
    if tiny.ear is None:
        windows_folder(folder / "q", ["6", "7", "8"], [4, 5, 3])
        (folder / "q" / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
        windows_folder(folder / "w", ["6\n7", "8", "9"], [3, 6, 4])
    else:
        folder_of(script, folder / "q", [row("6"), row("7"), row("8")], [4, 5, 3], answers)
        windows(script, folder / "w", ["6", "7", "8"], [3, 9, 6], seed=1)
    return [folder / "w"], [folder / "q"]


@pytest.mark.parametrize("heard", [False, True])
def test_the_answers_of_a_1b_update_are_held_to_the_pack_of_1b_with_a_kl_for_both_ears(
    script, tmp_path, monkeypatch, heard
):
    tiny = student() if heard else model()
    read, asked = questions(script, tmp_path, tiny, monkeypatch)
    first, tok = state_of(tiny), digits if heard else Tok()
    own = {"batch": 2, "accumulate": 1, "hold": 2.0} | ({"streams": 16} if heard else {})
    ears = script.staged("1b", [], read, tok, "p", own, first, asked, student=heard)
    alone = {"batch": 2}
    _, _, plain = script.staged("1b", [], read, tok, "p", alone, first, asked, student=heard)
    # The longest micro-batch of the kind is named for both ears: the longest questions with the longest windows.
    assert [index for index, _ in own["worst"]] == [0, 1] and ("worst_stream" in own) == heard
    assert ("worst" in alone) == heard  # stage 1b of the audio adapter by itself is what it was: no check (`fits`)
    zero = {"batch": 2, "hold": 0.0}  # as the job gives it without a weight of the KL: the checks of plan v2 stay
    script.staged("1b", [], read, tok, "p", zero, first, asked, student=heard)
    assert zero["worst"] == own["worst"]
    assert script.spans(read, "train") == [3, 9, 6] if heard else [3, 6, 4]
    assert script.strayed(tiny, ears, own["worst"], first) == pytest.approx(0.0, abs=1e-6)  # the model is the pack
    for name, parameter in tiny.named_parameters():
        if name.startswith("lm.") and ".B." in name:
            torch.nn.init.normal_(parameter, std=0.5)  # what a later stage did to the LoRA
    now = state_of(tiny)
    away = script.strayed(tiny, ears, own["worst"], first)
    assert away > 1e-3 and tiny.training
    assert all(torch.equal(value, now[key]) for key, value in state_of(tiny).items())  # the pack is taken out again
    # The loss of the update: that of stage 1b, and twice the KL an id of the answers.
    tiny.eval()  # no dropout: the two updates see one model
    batch = thinker_data.batch([ears[1](index) for index in own["worst"]], PAD)
    with torch.no_grad():
        apart = script.drift(tiny, batch, first).item()
    assert apart / 5 == pytest.approx(away, rel=1e-5)  # 5 ids in the two answers
    assert ears[2](tiny, [batch]) - plain(tiny, [batch]) == pytest.approx(2.0 * apart / 5, rel=1e-4)
    # What such an update trains is what the stage trains: in 2 the LoRA, in 3b the audio adapter too, never the
    # streaming ear, and never `proj`, which one stream does not read. Of the rows of the control tokens those of
    # the output that the stage trains, as the loss is over the whole vocabulary; none of the input, which is not read.
    tiny.train()
    for stage in ("2", "3b"):
        named, adam = thinker_train.optimizer(
            tiny, stage, {group: RATES[group] for group in thinker.stages(tiny)[stage]}
        )
        adam.zero_grad()
        ears[2](tiny, [batch])
        thinker_train.check_frozen(tiny, adam, stage)
        moved = {name for name, parameter in named.items() if parameter.grad is not None and parameter.grad.any()}
        assert any(thinker.is_lora(name) for name in moved) and "proj.weight" not in moved
        assert ("user_in_proj.weight" in moved) == (stage == "3b" and not heard)
        assert not any(name.startswith("ear.") for name in named)
        assert int(named["pout"].grad.any(dim=1).sum()) == (15 if stage == "2" else 17) and "pin" not in moved


def test_a_stage_makes_its_share_of_updates_of_stage_1b_and_a_run_that_resumes_is_the_same(
    script, tmp_path, monkeypatch
):
    tiny = model()
    read, asked = questions(script, tmp_path, tiny, monkeypatch)
    first, seen = state_of(tiny), []
    own = {"batch": 2, "accumulate": 1, "hold": 1.0}
    lines, both, taught = script.staged("1b", [], read, Tok(), "p", own, first, asked)

    def noted(index, **how):
        seen.append(index)
        return both(index, **how)

    records = [turn(index) for index in range(16)]
    settings = SETTINGS | {"steps": 20, "batch": 4}
    aside = [at for at in (thinker_train.turn(0, 300, step) for step in range(20)) if at is not None]

    def trained(folder, clock):
        monkeypatch.setattr(loop, "time", SimpleNamespace(time=lambda: float(next(clock))))
        made, count = script.beside(script.staged("2", records, None, Tok(), "p"), (lines, noted, taught), 300, own, 0)
        assert len(made) == 4 and made[0][0] == f"t0 {records[0]['meta'].frames}"
        new = model()
        result = script.run(folder, new, "2", settings, made, 0, 0, 100.0, lambda: None)
        return result, count, thinker.trainable_state(new)

    result, count, whole = trained(tmp_path / "a", itertools.repeat(0))
    assert result["reached"] == 20 and 3 <= len(aside) <= 9
    assert (count["stage"][0], count["ear"][0]) == (20 - len(aside), len(aside)) and count["ear"][1] >= 0
    # The questions are read in passes of their own, whatever the stage reads; the first batch is of the check.
    passes = [index for at in aside for index in thinker_train.picks(3, 2, 0, at)]
    assert seen[-len(passes) :] == passes and len(seen) - len(passes) in (0, 2)
    # Stage 2 trains the LoRA and its rows with these updates too, not the audio adapter.
    moved = [key for key in whole if not torch.equal(whole[key], first[key])]
    assert moved and all(key.startswith("lora.") or key in ("pin", "pout") for key in moved)
    stopped = trained(tmp_path / "b", itertools.count(90))  # the deadline passes on the way
    again = trained(tmp_path / "b", itertools.repeat(0))
    assert 0 < stopped[0]["reached"] < 20 and again[0]["reached"] == 20
    # The counts are of a start: those of the run that is taken up are of the updates it still had to make.
    made = [count["stage"][0] + count["ear"][0] for _, count, _ in (stopped, again)]
    assert made == [stopped[0]["reached"], 20 - stopped[0]["reached"]]
    assert all(torch.equal(whole[key], again[2][key]) for key in whole)
    # For the streaming ear the stream batches come in turn from one such update to the next.
    heard = student()
    read, asked = questions(script, tmp_path / "s", heard, monkeypatch)
    own = {"batch": 2, "accumulate": 1, "streams": 16}
    lines, both, taught = script.staged("1b", [], read, digits, "p", own, state_of(heard), asked, student=True)
    kinds = []
    ears = (lines, lambda index, **how: kinds.append(how) or both(index, **how), taught)
    (*_, drawn), _ = script.beside(("lines", None, None), ears, 500, own, 0)
    steps = [step for step in range(40) if thinker_train.turn(0, 500, step) is not None][:4]
    assert [len(drawn(step)) for step in steps] == [1] * 4 and drawn(
        steps[0] + 1 if steps[0] + 1 not in steps else 99
    ) is None
    assert kinds[::2] == [{}, {"stream": True}, {}, {"stream": True}]


def job(script, tmp_path, monkeypatch, tiny):
    """What a training job needs of the cloud, for the tiny thinker `tiny`: the volume below `tmp_path`."""
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "TASK", "M7-C1")
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script, "loaded", lambda stand_in, start: (tiny, Tok(), None))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "tiny")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 140 * 2**30))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)


def test_the_job_of_a_stage_of_plan_v2_tries_every_kind_of_batch_and_checks_the_pack_it_holds_to(
    script, tmp_path, monkeypatch
):
    tiny, checks = model(), []
    job(script, tmp_path, monkeypatch, tiny)
    questions(script, tmp_path / "M7-B4", tiny, monkeypatch)
    monkeypatch.setattr(script, "single_turns", lambda folders, split: [turn(index) for index in range(16)])
    monkeypatch.setattr(script, "checked", lambda folders: checks.append([folder.name for folder in folders]) or [])
    for name, pack in (("M4-03/b", tiny), ("M4-03/later", model(1)), ("M7-B4/heard", student())):
        (tmp_path / name).mkdir(parents=True)
        thinker.save_trainable(pack, tmp_path / name / "model.pt")

    def asked(run, start="M4-03/b", anchor="M4-03/b", hold=1.0, unseen="", v2=True):
        settings = SETTINGS | {"steps": 6, "batch": 4}
        if v2:
            settings |= {
                "v2": True,
                "ear": 0.3,
                "hold": hold,
                "anchor": anchor,
                "asked": "M7-B4/q",
                "unseen": unseen,
                "ears": {"batch": 2, "accumulate": 4, "student": {"streams": 9}},
            }
        return script.train_job.local(run, time.time() + 600, "2", settings, "M1-10/a", start, "p", 0, 0, "M7-B4/w")

    result = asked("a")
    ears = sum(thinker_train.turn(0, 300, step) is not None for step in range(6))
    assert result["reached"] == 6 and (tmp_path / "M7-C1/a/model.pt").exists() and checks == [["q"]]
    assert result["drawn"]["ear"][0] == ears and result["drawn"]["stage"][0] == 6 - ears
    # The longest micro-batch of the records and of the updates of 1b went through the backward pass first, and
    # the model is the pack it holds to.
    assert result["worst"] == result["ear_worst"] and result["worst"] > 2**30 and "ear_worst_stream" not in result
    assert result["strayed"] == pytest.approx(0.0, abs=1e-6) and result["unheard"] == 0
    kept = json.loads((tmp_path / "M7-C1/a/call.json").read_text(encoding="utf-8"))
    assert kept["settings"]["ears"]["batch"] == 2 and kept["data"] == "M1-10/a" and kept["heard"] == "M7-B4/w"
    assert json.loads((tmp_path / "M7-C1/a/parts.json").read_text(encoding="utf-8")) == {}  # no part to record
    with pytest.raises(ValueError, match="was started as"):  # taken up with another weight of the KL
        asked("a", hold=2.0)
    # Nor is it taken up as a plain run, which would make no update of 1b with the same key of the checkpoint, nor
    # a plain run as one of plan v2.
    with pytest.raises(ValueError, match="was started as"):
        asked("a", v2=False)
    assert asked("plain", v2=False)["reached"] == 6 and not (tmp_path / "M7-C1/plain/call.json").exists()
    with pytest.raises(ValueError, match="was started as a plain run"):
        asked("plain")
    assert not (tmp_path / "M7-C1/plain/call.json").exists() and asked("plain", v2=False)["reached"] == 6
    # A later stage holds to the pack of 1b, not to the model it starts from: here the model that run a trained.
    assert asked("b", start="M4-03/later")["strayed"] > 1e-3
    with pytest.raises(RuntimeError, match="the model differs from the pack it was loaded from"):
        asked("d")  # the model of the start is not the pack that `--anchor` and `--start` both name
    with pytest.raises(ValueError, match="M7-B4/heard of --anchor is not of the ear of M4-03/later"):
        asked("e", start="M4-03/later", anchor="M7-B4/heard")


def test_the_updates_of_stage_1b_leave_out_the_windows_with_a_recording_of_a_dev_question(
    script, tmp_path, monkeypatch
):
    heard, given = student(), []
    job(script, tmp_path, monkeypatch, heard)
    (tmp_path / "M7-B4").mkdir()
    thinker.save_trainable(heard, tmp_path / "M7-B4/model.pt")
    dev = [row("四杯です。", kind="real", voice="rs-1", split="dev")]
    monkeypatch.setattr(script, "single_turns", lambda folders, split: [turn(index) for index in range(4)])
    monkeypatch.setattr(script, "checked", lambda folders: [])
    monkeypatch.setattr(script, "metas", lambda folders: {"d": dev}[folders[0].name])
    monkeypatch.setattr(script, "recordings", lambda folders: {(str(folders[0]), at): {f"rs-{at}"} for at in (0, 1)})
    monkeypatch.setattr(script, "fits", lambda model, stage, made, worst, stream: 2**30)
    monkeypatch.setattr(script, "strayed", lambda model, made, worst, state: 0.0)
    monkeypatch.setattr(script, "beside", lambda made, ears, share, settings, seed: (made, {}))
    monkeypatch.setattr(script, "run", lambda out, model, stage, settings, *rest: {"reached": 0})

    def staged(*asked):
        asked[5].setdefault("worst", [0])
        given.append((asked[0], asked[9]))
        return "made"

    monkeypatch.setattr(script, "staged", staged)

    def asked(run, unseen="M7-B4/d"):
        settings = SETTINGS | {"steps": 6, "batch": 4, "v2": True, "ear": 0.3, "hold": 1.0, "ears": {"batch": 2}}
        settings |= {"anchor": "M7-B4", "asked": "M7-B4/q", "unseen": unseen}
        return script.train_job.local(run, 9.0, "2", settings, "M1-10/a", "M7-B4", "p", 0, 0, "M7-B4/w")

    assert asked("a")["unheard"] == 1  # as in stage 1b: the second window has the recording of the dev question
    assert given == [("2", set()), ("1b", {(str(tmp_path / "M7-B4/w"), 1)})]
    with pytest.raises(ValueError, match="--v2 of a pack of the streaming ear needs --dev"):  # it reads that audio
        asked("b", unseen="")
    dev[0]["split"] = "train"
    with pytest.raises(ValueError, match="1 utterances of the dev folders are not of the split dev"):
        asked("c")
    # Windows of codes cannot leave a recording out: with one of a dev question among them the job stops.
    dev[0]["split"] = "dev"
    monkeypatch.setattr(script, "loaded", lambda stand_in, start: (model(), Tok(), None))
    thinker.save_trainable(model(), tmp_path / "M7-B4/model.pt")
    with pytest.raises(ValueError, match="1 recordings of the dev folders are in the windows of the read-out"):
        asked("d")


def test_the_real_conversations_are_a_share_of_the_draws_only_when_their_folders_are_named(
    script, tmp_path, monkeypatch
):
    job(script, tmp_path, monkeypatch, model())
    seen = []
    monkeypatch.setattr(
        script, "dialogues", lambda folders, split: [turn(i) for i in range(3 if folders == ["a"] else 2)]
    )
    monkeypatch.setattr(script, "staged", lambda stage, records, *rest: seen.append(len(records)) or "made")
    monkeypatch.setattr(script, "fits", lambda model, stage, made, worst, stream: len(worst))
    monkeypatch.setattr(script, "run", lambda out, model, stage, settings, *rest: {"reached": 0})

    def asked(run, **more):
        settings = {"steps": 5, "batch": 2, "v2": True} | more
        result = script.train_job.local(run, 9.0, "4b", settings, "a", "M7-C1/x", "p", 0, 0, "")
        return settings, result

    settings, result = asked("off")
    assert "pools" not in settings and "pools" not in result and seen == [3] and result["worst"] == 2
    settings, result = asked("on", basis=[0.25, "/data/basis/records/r"])
    assert seen == [3, 5] and result["pools"] == settings["pools"] == [[0, 3, 750], [3, 2, 250]]
    drawn = [thinker_train.picks(5, 8, 0, step, settings["pools"]) for step in range(125)]
    assert sum(index >= 3 for step in drawn for index in step) == 250  # a quarter of the 1,000 draws


def test_the_fact_probe_is_answered_turn_by_turn_through_the_ear_of_the_pack(script, tmp_path, monkeypatch):
    records = [turn(index) for index in range(10)]
    for k, one in enumerate(records):
        one["meta"].id = f"d3b-{471 + k:06d}"  # as `records --each 3` numbers the scripts of the probe
    probe = {"facts": [{"answer": [str(k % 3)]} for k in range(10)]}
    (tmp_path / "facts.json").write_text(json.dumps(probe), encoding="utf-8")
    monkeypatch.setattr(script, "PROBE", tmp_path / "facts.json")
    asked, checked = [], []
    monkeypatch.setattr(script, "question", lambda one, head, tail, answer, student: (one["meta"].id, answer, student))
    monkeypatch.setattr(duplex_data, "audio_checked", lambda one: checked.append(one["meta"].id))
    write = lambda model, prompts, limit, end, pad: asked.append(prompts) or [[1, 2]] * len(prompts)  # noqa: E731
    monkeypatch.setattr(thinker_train, "write", write)
    found = script.probed(model(), Tok(), {1: b"1", 2: b" kg"}, "p", records, time.time() + 60)
    assert [len(part) for part in asked] == [8, 2] and asked[1][1] == ("d3b-000480", False, False) and not checked
    assert found["right"] == 3 and [row["id"][-3:] for row in found["rows"] if row["right"]] == ["472", "475", "478"]
    assert found["rows"][0] == {"id": "d3b-000471", "right": False, "reply": "1 kg"}
    script.probed(student(), Tok(), {}, "p", records[:2], time.time() + 60)  # the streaming ear reads the audio
    assert asked[2] == [("d3b-000471", False, True), ("d3b-000472", False, True)] and len(checked) == 2
    with pytest.raises(TimeoutError):
        script.probed(model(), Tok(), {}, "p", records, time.time() - 1)


def test_the_facts_of_several_packs_are_measured_with_one_thinker_and_paired_with_the_first(
    script, tmp_path, monkeypatch
):
    tiny, loads = model(), []
    job(script, tmp_path, monkeypatch, tiny)
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: {})
    monkeypatch.setattr(script, "single_turns", lambda folders, split: folders + [split])
    for name, pack in (("M4-03/b", tiny), ("M7-C1/two", model(1)), ("M7-C1/heard", student())):
        (tmp_path / name).mkdir(parents=True)
        thinker.save_trainable(pack, tmp_path / name / "model.pt")

    def loaded(stand_in, start):
        loads.append(start)
        thinker.load_trainable(tiny, tmp_path / start / "model.pt")
        return tiny, Tok(), None

    monkeypatch.setattr(script, "loaded", loaded)

    def right(count, size):  # the facts of a set: the first `count` of `size` items right
        rows = [{"id": f"i{at}", "right": at < count, "reply": "r"} for at in range(size)]
        return {"right": count, "rows": rows}

    def pack():  # 0 for the pack the thinker was loaded with, 1 for the pack that was put into it
        return int(not torch.equal(thinker.trainable_state(tiny)["pin"], thinker.trainable_state(model())["pin"]))

    monkeypatch.setattr(script, "facts_of", lambda model, tok, tokens, persona, name, deadline: right(3 - pack(), 6))
    monkeypatch.setattr(script, "probed", lambda model, tok, tokens, persona, records, deadline: right(2 + pack(), 4))
    monkeypatch.setattr(script, "FACTS", ["facts-a"])
    result = script.facts_job.local("f", 9.0, "M4-03/b,M7-C1/two", "p", "", "M3-03/probe")
    assert loads == ["M4-03/b"] and result["facts"]["facts-a"]["right"] == 3 and result["facts"]["probe"]["right"] == 2
    later = result["later"]["M7-C1/two"]
    assert (later["facts"]["facts-a"]["right"], later["facts"]["probe"]["right"]) == (2, 3)
    whole = {name: next(row for row in rows if row["outcome"] == "right") for name, rows in later["paired"].items()}
    assert {name: (row["first"], row["second"]) for name, row in whole.items()} == {
        "facts-a": (0.5, 2 / 6),  # the later pack less the first, item by item
        "probe": (0.5, 0.75),
        "all": (0.5, 0.5),
    }
    assert json.loads((tmp_path / "M7-C1/f/facts.json").read_text(encoding="utf-8"))["later"].keys() == {"M7-C1/two"}
    # One pack and no probe: as before, with the dev measure of a pack of 1b it is paired with.
    (tmp_path / "M7-B4").mkdir()
    (tmp_path / "M7-B4/dev.json").write_text(json.dumps({"facts": {"facts-a": right(5, 6)}}), encoding="utf-8")
    alone = script.facts_job.local("g", 9.0, "M4-03/b", "p", "M7-B4/dev.json")
    assert set(alone) == {"run", "start", "against", "facts", "paired", "seconds"} and set(alone["facts"]) == {
        "facts-a"
    }
    assert next(row for row in alone["paired"]["all"] if row["outcome"] == "right")["diff"] == pytest.approx(2 / 6)
    with pytest.raises(ValueError, match="does not hold the trained parts of this thinker"):
        script.facts_job.local("h", 9.0, "M4-03/b,M7-C1/heard", "p", "")  # a pack of the other ear


def test_the_survey_of_a_folder_has_the_pauses_the_places_and_the_onsets_of_its_training_records(
    sounds,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    survey = pytest.importorskip("user_side")  # needs the extra `cloud`
    one, other = voiced(0), voiced(1)
    frames = len(one["fed"])
    end = one["meta"].events[0]["end_f"] = frames - 3
    one["fed"], one["label"] = (np.full(frames, survey.Spec.from_first_id().pad) for _ in range(2))  # the real ids
    audio = np.full((frames, 1920), 1e-4, np.float32)
    audio[2 : end + 1] = 0.1  # the user is heard a frame behind the start that the record names,
    audio[5:8] = 1e-4  # with three quiet frames between two words
    FLAC[one["audio"]] = (np.repeat(audio.reshape(-1, 1), 2, axis=1), 24000)
    one["meta"].split, other["meta"].split = "train", "dev"  # the second is not a training record: not read
    (tmp_path / "M2-04/a/shards").mkdir(parents=True)
    (tmp_path / "M2-04/a/shards/000000.tar").touch()
    monkeypatch.setattr(survey.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(survey.shards, "read_shard", lambda shard: iter([one, other]))
    found = survey.scanned(("M2-04/a", 1, 0))
    assert found == {
        "records": 1,
        "turns": 1,
        "pauses": [],  # none that the builder made
        "quiet": [3],
        "places": {one["meta"].id: [6]},
        "onsets": {"audio": [("user_turn", 1)], "wave": [("user_turn", 1)], "codes": []},
    }
