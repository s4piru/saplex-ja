"""Tests of `saplex.eval.overlap` on synthetic agent tracks, and of the clip that a trace puts into a conversation."""

import json

import numpy as np
import pytest
from test_eval_run import FRAME, Engine, item
from test_scoring import loud

from saplex.eval import overlap, run, tasks


def test_the_user_speaks_into_the_answer_once_it_has_lasted_a_take_over():
    answer = loud(60, (24, 50))  # the user's speech ends in frame 20
    fired = [frames for frames in range(61) if overlap.trigger(answer[:frames], 20)]
    assert fired == list(range(37, 51))  # 13 frames of the answer are behind: from frame 37 on, while it is audible
    assert not overlap.trigger([], 20) and not overlap.trigger(loud(40, (10, 40)), 20)  # speech from before the end
    # A short stop inside the answer does not start the count again; a backchannel alone never fires.
    assert overlap.trigger(loud(38, (24, 30), (33, 38)), 20) and not overlap.trigger(loud(30, (24, 30)), 20)


def test_an_answer_can_be_interrupted_if_enough_of_it_is_left():
    def plain(*spoken):
        return {"loud": loud(100, *spoken), "end": 20}

    assert overlap.interruptible(plain((24, 56))) and not overlap.interruptible(plain((24, 55)))  # 13 + 19 frames
    assert not overlap.interruptible(plain()) and not overlap.interruptible(plain((10, 60)))
    assert overlap.interruptible(plain((24, 60)), 23) and not overlap.interruptible(plain((24, 60)), 24)


def barge(*spoken, at=37, clip=30, frames=120, until=120):
    return {"loud": loud(frames, *spoken), "at": at, "clip_frames": clip, "end": 20, "until": until}


def test_e4_counts_the_stops_and_their_latency_with_and_without_a_stop():
    traces = [
        barge((24, 43), (75, 110)),  # stops 6 frames into the barge-in and answers it
        barge((24, 62)),  # stops after 25 frames, and never answers
        barge((24, 100)),  # speaks through the barge-in
        barge((24, 40), (45, 90)),  # a stop of 5 frames is no stop
        barge((24, 37), (80, 85)),  # had ended as the barge-in began; a backchannel behind it is no answer
        barge((24, 56), until=56),  # ends inside the clip as it did without one: the agent did not hear it
        barge((24, 52), until=56),  # 4 frames before that end: within a gap of it, no stop either
        barge((24, 43), (50, 90)),  # stops and takes the floor again inside the clip: that is no response
        barge(at=None),  # no clip began: no interruptible answer
    ]
    assert overlap.stop(traces[0]) == 43 and overlap.stop(traces[2]) is None and overlap.stop(traces[4]) == 37
    assert overlap.stop(traces[5]) is None and overlap.stop(barge((24, 49), until=56)) == 49
    found = overlap.e4(traces, 11)  # two more items had no interruptible answer in their plain trace
    assert found == {
        "items": 11,
        "interrupted": 8,
        "stopped": 4,
        "share": 4 / 11,
        "never": 4,
        "stop_s": {"p50": pytest.approx(0.48), "p90": pytest.approx(2.0)},
        "in_time": 3,
        "responded": 1,
    }
    nothing = overlap.e4([barge(at=None)], 1)
    assert (nothing["share"], nothing["stop_s"], nothing["never"]) == (0.0, None, 0) and overlap.e4([], 0)[
        "share"
    ] is None


def test_e5_counts_the_answers_that_go_on_behind_a_backchannel():
    traces = [
        barge((24, 90), clip=5),  # goes on
        barge((24, 55), clip=5),  # goes on for 13 frames behind the clip: just enough
        barge((24, 54), clip=5),  # ends too early
        barge((24, 40), (50, 90), clip=5),  # stops and starts again: a false response
        barge(at=None, clip=5),
    ]
    assert overlap.e5(traces, 5) == {"items": 5, "interrupted": 4, "continued": 2, "rate": 0.4, "false": 2}


def test_e2_counts_the_backchannels_in_the_users_speech_and_where_they_fall():
    def monologue(*spoken):
        return {"loud": loud(400, *spoken), "start": 10, "end": 259, "clauses": [50, 120, 200]}

    traces = [
        monologue((53, 57), (135, 139), (203, 209), (300, 340)),  # two near the end of a clause, one 15 frames late
        monologue((60, 64), (121, 126), (150, 190)),  # one near, one too early, and a take-over inside the speech
        monologue(),
    ]
    found = overlap.e2(traces)
    assert found == {
        "items": 3,
        "backchannels": 5,
        "per_second": pytest.approx(5 / 60),  # three monologues of 250 frames
        "takeovers": 1,
        "near": 0.6,
    }
    assert overlap.e2([]) == {"items": 0, "backchannels": 0, "per_second": None, "takeovers": 0, "near": None}


def test_a_trace_puts_the_clip_into_the_answer_and_notes_where():
    engine = Engine()  # answers 3 frames into a silence behind speech, for 20 frames
    one = item(frames=90) | {"clip": np.full(10 * FRAME + 7, 0.5, np.float32), "clip_id": "s-2"}
    found = run.trace(engine, one)
    # The answer starts in frame 23 and the clip in frame 36, with 13 frames behind; 20 characters, 13 before it.
    assert (found["at"], found["clip_frames"], found["text_at"], found["clip_id"]) == (36, 10, 13, "s-2")
    assert "clip" not in found and "pcm" not in found
    # The engine heard the clip for 10 frames: 3 frames behind it, it answers again.
    assert found["loud"] == [0] * 23 + [1] * 20 + [0] * 5 + [1] * 20 + [0] * 22
    silent = run.trace(Engine(wait=500), one)
    assert (silent["at"], silent["text_at"], sum(silent["loud"])) == (None, None, 0)


def test_the_item_of_a_barge_in_has_the_other_question_as_its_clip():
    first, other = item(spoken=(5, 20), frames=70), item(spoken=(8, 30), frames=60, name="s-2")
    other["pcm"][8 * FRAME : 31 * FRAME] = 0.25
    made = tasks.barged(first, other)
    assert made["clip_id"] == "s-2" and made["clip"].size == 23 * FRAME and set(made["clip"]) == {np.float32(0.25)}
    assert made["pcm"].size == first["pcm"].size + 23 * FRAME and made["id"] == "s-1"
    assert np.array_equal(made["pcm"][: first["pcm"].size], first["pcm"])
    long = item(spoken=(5, 80), frames=120, name="s-3")  # a clip longer than the tone of the item
    assert tasks.barged(first, long)["pcm"].size == first["pcm"].size + 76 * FRAME


def test_main_runs_the_barge_ins_of_the_answers_that_can_be_interrupted(tmp_path, monkeypatch):
    items = [item(name=f"s-{k}", frames=90) | {"voice": "u181" if k in (2, 5) else "u180"} for k in range(6)]
    monkeypatch.setattr(run, "dev_items", lambda *asked: items if asked == (["a"], 10**9, 0) else None)
    answer = [0] * 23 + [1] * 40 + [0] * 27
    plain = [{"id": f"s-{k}", "end": 20, "pause": None, "loud": answer} for k in range(6)]
    plain[1]["loud"] = [0] * 90  # no answer: nothing to interrupt
    plain.append({"id": "s-0", "end": 20, "pause": [8, 20], "loud": answer})  # an item of E1 is no candidate
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "traces.json").write_text(json.dumps(plain), encoding="utf-8")
    result = run.main(Engine(frames=40), ["a"], 0, 0, tmp_path / "out", barged=6, plain=str(tmp_path / "plain"))
    # Six candidates, five with an answer; the engine stops for no barge-in.
    assert result == {
        "engine": "scripted",
        "E4": {
            "items": 6,
            "interrupted": 5,
            "stopped": 0,
            "share": 0.0,
            "never": 5,
            "stop_s": None,
            "in_time": 0,
            "responded": 0,
        },
    }
    assert json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8")) == result
    traces = json.loads((tmp_path / "out" / "traces.json").read_text(encoding="utf-8"))
    # The clip is the question of the next item of the same voice, from the first one again behind the last.
    pairs = [("s-0", "s-1"), ("s-2", "s-5"), ("s-3", "s-4"), ("s-4", "s-0"), ("s-5", "s-2")]
    assert [(one["id"], one["clip_id"]) for one in traces] == pairs
    assert {(one["at"], one["clip_frames"]) for one in traces} == {(36, 16)}
    assert (
        run.main(Engine(), ["a"], 0, 0, tmp_path / "few", barged=2, plain=str(tmp_path / "plain"))["E4"]["items"] == 2
    )
