"""Tests of the composer of head records: where the runtime's rule feeds a script, what a reading needs of it, and
the timeline of every kind of turn, on stand-ins for the clips."""

import dataclasses

import numpy as np
import pytest
from test_head_record import record

from saplex.datagen.head import compose, feeds, loud, needs, pause, plan, turns, with_scripts
from saplex.datagen.streams import Rejection
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.serve.engines.script import DELEGATE, END, LIKELY
from saplex.stream import Spec, replay

SPEC = Spec.from_first_id()
WRITTEN = list(range(1000, 1020))  # the script of every turn: 20 tokens
SELF = [(0, SPEC.se, SPEC.se), (1, -100, SPEC.epad), (2, 50, 50), (3, 51, 51), (4, SPEC.ss, SPEC.ss)]


def speech(frames, quiet=()):
    wave = np.full((frames, SAMPLES), 0.1, np.float32)
    wave[list(quiet)] = 0
    return wave


def silence(frames):
    return np.zeros((frames, SAMPLES), np.float32)


def clip(seconds):
    wave = np.zeros(round(seconds * RATE), np.float32)
    wave[2400:-2400] = 0.2
    return wave


def said(count):
    """A reading of `count` tokens, one every 0.25 s, each of which needs the script two tokens further."""
    made = {"ids": list(range(100, 100 + count)), "onsets": [0.1 + 0.25 * k for k in range(count)], "pauses": []}
    made |= {"cand": {str(k): 1 for k in range(3, count, 3)}, "pcm": clip(0.3 + 0.25 * count)}
    return made | {"end": 0.2 + 0.25 * count, "need": [min(20, k + 2) for k in range(count)]}


def step(kind, count=12, **more):
    return {"kind": kind, "filler": ([60, 61], clip(0.5), None), "said": said(count)} | more


def part(frames, quiet=()):
    made = {"user": speech(frames, quiet), "tail": silence(3), "kind": "question", "offset": 3}
    return made | {"rows": SELF, "pcm": clip(0.8)}


def composed(steps, parts=None):
    made = compose(parts or [part(40), part(30)], silence, steps, [WRITTEN] * 4, np.random.default_rng(1), SPEC)
    assert not isinstance(made, Rejection), made
    assert not replay(made["label"], made["fed"], SPEC)
    assert len(made["user"]) == len(made["agent"]) == SAMPLES * len(made["label"])
    codes = np.zeros((len(made["label"]), 8), np.int16)
    streams = {name: made[name] for name in ("label", "fed", "cls")} | {"user_codes": codes, "agent_codes": codes}
    meta = dataclasses.replace(record()["meta"], frames=len(codes))
    whole = with_scripts(record() | streams | {"meta": meta}, made["scripts"])  # the runtime could feed these
    return made, [event for event in whole["meta"].events if event["type"] == "script"]


def test_a_turn_of_the_rule_ends_with_eight_quiet_frames():
    wave = np.concatenate([silence(2), speech(5, quiet=(2,)), silence(END - 1), speech(3), silence(END), speech(1)])
    assert loud(wave.reshape(-1)).tolist() == loud(wave).tolist() and loud(wave)[:5].tolist() == [0, 0, 1, 1, 0]
    assert turns(loud(wave)) == [(2, 16), (25, 25)]


def test_the_script_stands_where_the_runtime_feeds_it():
    user = np.array([0] * 5 + [1] * 20 + [0] * 80, bool)  # the last loud frame is 24
    fed = feeds(user, {27}, [WRITTEN], pace=1.5)
    assert len(fed) == 1 and fed[0]["turn"] == 0 and fed[0]["tokens"] == WRITTEN
    frames = fed[0]["frames"]
    assert frames[0] == 24 + END + 1  # SCRIPT, before the first frame behind the eight quiet ones
    assert frames[1] == frames[0] + 1 and len(frames) == len(WRITTEN) + 2  # a position between two frames
    gaps = np.diff(frames[1:-1])
    assert set(gaps) == {1, 2} and gaps.mean() == pytest.approx(1.5, abs=0.06) and frames[-1] == frames[-2] + 1
    late = feeds(user, {40}, [WRITTEN], pace=1.75, late=4)[0]["frames"]
    assert late[0] == 42 and late[1] == late[0] + 5  # the head learns of DELEGATE a frame later; a slow first token
    assert feeds(user, set(), [WRITTEN]) == [] and feeds(user, {27}, [None]) == []  # not asked; the head failed
    assert feeds(user, {27}, [WRITTEN], dead=0) == [] and feeds(user, {2}, [WRITTEN]) == []  # asked before a turn


def test_a_script_is_cut_when_the_user_speaks_and_the_delegation_goes_over():
    user = np.array([1] * 10 + [0] * 20 + [1] * 10 + [0] * 80, bool)
    first, second = feeds(user, {12}, [WRITTEN, WRITTEN[:5]], pace=1.5)
    assert first["frames"][0] == 9 + END + 1 and first["frames"][-1] <= 30 and 0 < len(first["tokens"]) < 20
    assert len(first["frames"]) == len(first["tokens"]) + 1  # no CONFIRMED
    assert second["turn"] == 1 and second["frames"][0] == 39 + END + 1 and second["tokens"] == WRITTEN[:5]
    going = np.array([1] * 10 + [0] * 4 + [1] * 10 + [0] * 60, bool)  # a pause: the turn goes on
    assert [one["frames"][0] for one in feeds(going, {11}, [WRITTEN])] == [23 + END + 1]


def test_a_reading_needs_the_script_as_far_as_it_copies_it():
    written, reading = "走るなら5分から10分がおすすめです。", "走るなら五分から十分くらいがおすすめですよ。"
    found = needs(written, [2, 3, 4, 5, 7, 8, 9, 10, 14, 16, 17], reading, [2, 3, 4, 5, 7, 8, 9, 12, 16, 19, 21, 22])
    assert found == [2, 3, 4, 5, 6, 7, 9, 10, 10, 11, 11, 11]  # a token more than the one it copies; 5 is 五
    assert needs("あいう", [1, 2, 3], "かきく", [1, 2, 3]) == [3, 3, 3]  # nothing copied: the whole script


def test_the_mouth_delegates_fills_and_reads_behind_the_script():
    made, scripts = composed([{"kind": "self"}, step("read")])
    kinds = [event.get("head", event["type"]) for event in made["events"]]
    assert kinds == ["user_turn", "self", "user_turn", "read"]
    first, turn = made["events"][1], made["events"][3]
    assert (first["filler"], first["tokens"], turn["filler"], turn["tokens"]) == (0, 2, 2, 14)
    label, last = made["label"], made["events"][2]["end_f"]
    assert [frame for frame, token in enumerate(label) if token == DELEGATE] == [turn["se_f"] + 2]
    assert label[turn["se_f"] + 3 : turn["se_f"] + 5] == [60, 61] and turn["se_f"] == last + 3
    (frames, tokens), (told,) = made["scripts"][0], scripts
    assert tokens == WRITTEN and frames[0] == last + END + 1 and told["confirmed"] and len(made["scripts"]) == 1
    read = [frame for frame, token in enumerate(label) if 100 <= token < 112]
    assert len(read) == 12 and all(at >= frames[k + 2] for k, at in enumerate(read))  # never ahead of the script
    assert loud(made["user"])[last + 1 : last + 4].tolist() == [False] * 3  # the tail that the head heard


def test_behind_its_own_answer_the_user_waits_until_the_served_head_has_written_its_script():
    written = list(range(1000, 1040))  # 40 tokens: the first 5 frames after writing starts, then two a frame
    for frames, more in ((40, 0), (120, 1)):  # a turn longer than a window of the ear (100 frames): a frame more
        first = part(frames) | {"pcm": clip(0.3)}  # a short answer: the user could come back 12 to 26 frames later
        steps = [{"kind": "self"}, step("read")]
        made = compose([first, part(30)], silence, steps, [written] * 4, np.random.default_rng(1), SPEC)
        assert not isinstance(made, Rejection), made
        one, two = (event for event in made["events"] if event["type"] == "user_turn")
        assert two["start_f"] == one["end_f"] + LIKELY + 5 + 20 + more


def test_an_early_delegate_and_one_in_a_pause_of_the_user():
    made, _ = composed([step("read"), step("early", 10, early=3)])
    turn, last = made["events"][3], made["events"][2]["end_f"]
    assert turn["head"] == "early" and turn["se_f"] == last - 3 and made["label"][last - 1] == DELEGATE
    assert made["scripts"][1][0][0] == last + END + 1
    said = loud(part(40, quiet=range(20, 25))["user"])
    assert pause(said, np.random.default_rng(0)) == 19 and pause(loud(speech(40)), np.random.default_rng(0)) is None
    made, _ = composed([step("early", early=19)], [part(40, quiet=range(20, 25))])
    turn, last = made["events"][1], made["events"][0]["end_f"]
    assert turn["se_f"] == last - 19 and made["scripts"][0][0][0] == last + END + 1
    assert min(frame for frame, token in enumerate(made["label"]) if 100 <= token < 112) > last + END


def test_a_script_that_the_user_cuts_is_not_confirmed_and_the_next_one_starts_again():
    made, scripts = composed([step("cut", 14, fed=12), step("read", 8)])
    kinds = [event.get("head", event["type"]) for event in made["events"]]
    assert kinds == ["user_turn", "cut", "barge_in", "user_turn", "read"]
    (frames, tokens), (later, whole) = made["scripts"][0], made["scripts"][1]
    assert tokens == WRITTEN[:12] and len(frames) == 13 and whole == WRITTEN
    assert [one["confirmed"] for one in scripts] == [False, True]
    over, turn = made["events"][2], made["events"][1]
    assert over["user_f"] == frames[12] == made["events"][3]["start_f"] and turn["yielded"]
    assert over["user_f"] + 4 <= over["cut_f"] == turn["ss_f"] and later[0] > over["cut_f"]
    fed, heard = made["heard"]["1"]
    assert 0 < heard <= fed < 2 + 14  # the filler and a part of the reading
    # the delegation went over to the next turn: the mouth cannot delegate there (`Mask.asks`) and fills at once
    se, label = made["events"][4]["se_f"], made["label"]
    assert [frame for frame, token in enumerate(label) if token == DELEGATE] == [turn["se_f"] + 2]
    assert label[se : se + 4] == [SPEC.se, -100, 60, 61] and label[se + 4] in SPEC.pause
    assert made["agent"][(se + 5) * SAMPLES] > 0 and not made["agent"][(se + 5) * SAMPLES - 1]  # 3 frames behind 60
    made, scripts = composed([step("cut", 14, fed=12), step("none", 6, need=[])])  # nor before a holding answer
    assert made["label"].count(DELEGATE) == 1 and [one["confirmed"] for one in scripts] == [False]
    made, scripts = composed([step("cut", 30, fed=None), {"kind": "self"}])  # the user speaks behind CONFIRMED
    assert [one["confirmed"] for one in scripts] == [True] and made["events"][1]["yielded"]
    assert made["events"][2]["user_f"] > made["scripts"][0][0][-1]
    made, scripts = composed([step("cut", 30, fed=None), step("read", 8)])  # a new turn, delegated again
    delegates = [frame for frame, token in enumerate(made["label"]) if token == DELEGATE]
    assert delegates == [made["events"][at]["se_f"] + 2 for at in (1, 4)]
    assert [one["confirmed"] for one in scripts] == [True, True]


def test_a_second_filler_stands_before_its_own_sound_behind_a_pause():
    both = np.concatenate([clip(0.5), np.zeros(round(0.15 * RATE), np.float32), clip(0.7)])
    sounds = round(0.65 * RATE) + 2400  # the sample of the clip at which its second filler sounds
    made, _ = composed([step("read") | {"filler": ([60, 9, 61, 62, 9], both, (2, sounds))}], [part(40)])
    turn, label, agent = made["events"][1], made["label"], made["agent"]
    se = turn["se_f"]
    assert label[se : se + 5] == [SPEC.se, -100, DELEGATE, 60, 9] and label[se + 5] in SPEC.pause
    assert label[se + 11 : se + 14] == [61, 62, 9] and label[se + 14] in SPEC.pause and turn["filler"] == 5
    assert agent[(se + 6) * SAMPLES] > 0 and not agent[(se + 6) * SAMPLES - 1]  # 60 sounds 3 frames behind it
    onset = (se + 6) * SAMPLES - 2400 + sounds
    assert agent[onset] > 0 and not agent[onset - 1] and round(onset / SAMPLES) == se + 11 + 3  # and so does 61
    read = [frame for frame, token in enumerate(label) if 100 <= token < 112]
    assert len(read) == 12 and read[0] > se + 14


def test_without_a_script_the_mouth_gives_a_holding_answer():
    made, scripts = composed([step("read"), step("none", 6, need=[])])
    turn, last = made["events"][3], made["events"][2]["end_f"]
    assert turn["head"] == "none" and len(scripts) == 1 and made["label"][turn["se_f"] + 2] == DELEGATE
    first = min(frame for frame, token in enumerate(made["label"]) if 100 <= token < 106 and frame > turn["se_f"])
    assert last + END + 3 < first <= last + END + 12  # it waits for a script that does not come


def test_a_reading_that_would_run_ahead_of_its_script_is_moved_or_refused():
    hasty = step("read") | {"said": said(12) | {"need": [20] * 12}}  # every token needs the whole script
    made, _ = composed([hasty], [part(40)])
    read = [frame for frame, token in enumerate(made["label"]) if 100 <= token < 112]
    assert read[0] >= made["scripts"][0][0][-2]
    scripts = [WRITTEN] * 4
    refused = compose(
        [part(40), part(30)], silence, [step("none"), step("read")], scripts, np.random.default_rng(1), SPEC
    )
    assert isinstance(refused, Rejection)  # the head is off behind a turn without a script


def test_the_plan_of_a_record():
    seen = set()
    for seed in range(300):
        kinds = ["question", "short", "statement", "question", "short"]
        shares = {"read": 0.6, "cut": 0.15, "early": 0.1, "none": 0.15}
        steps = plan(kinds, [50, 10, 60, 400, 10], np.random.default_rng(seed), shares)
        names = [one["kind"] for one in steps]
        seen |= set(names)
        assert 1 <= len(steps) <= 4 and "none" not in names[:-1]
        for k, one in enumerate(steps):
            after = k and names[k - 1] == "cut"
            assert (one["kind"] == "self") == (kinds[k] == "short" and not after)
            assert one["kind"] != "cut" or (k + 1 < len(steps) and names[k + 1] in ("read", "none"))
            assert (one["kind"] == "early") == ("early" in one) and one.get("early", 2) in (2, 3, 4)
            assert one["glue"] == 1 or (one["kind"] == "none" and k <= 3 and one["glue"] == 5 - k)
    assert seen == {"self", "read", "cut", "early", "none"}
