"""Tests of `saplex.eval.scoring` and `saplex.eval.tasks` on hand-made traces and records with known answers."""

import json
import re
import types
from pathlib import Path

import numpy as np
import pytest

from saplex.datagen import voices
from saplex.datagen.schema import Utterance
from saplex.eval import scoring, tasks

ROOT = Path(__file__).parents[2]


def loud(frames, *spoken):
    """A trace's `loud` of `frames` frames: 1 from the first to before the second frame of every pair."""
    out = [0] * frames
    for first, last in spoken:
        out[first:last] = [1] * (last - first)
    return out


def trace(spoken, end=20, pause=None, frames=100, start=5):
    return {"loud": loud(frames, *spoken), "start": start, "end": end, "pause": pause}


def test_quantiles_are_nearest_ranks():
    values = [15, 20, 35, 40, 50]  # the worked example of the method
    assert [scoring.quantile(values, q) for q in (0.05, 0.3, 0.4, 0.5, 1.0)] == [15, 20, 20, 35, 50]
    assert scoring.quantile([3, 1, 2, 4], 0.5) == 2 and scoring.quantile([7], 0.9) == 7
    assert scoring.quantile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.9) == 9


def test_speech_is_joined_over_short_gaps_and_short_speech_takes_no_turn():
    heard = loud(100, (10, 14), (20, 30), (40, 60))
    assert scoring.stretches(heard) == [(10, 30), (40, 60)]  # 6 quiet frames join, 10 part
    assert scoring.stretches(loud(30, (3, 4), (11, 12))) == [(3, 4), (11, 12)]  # 7 quiet frames part
    assert scoring.takeover(heard, 0) == 10 and scoring.takeover(heard, 11) == 40
    assert scoring.takeover(heard, 11, 40) is None and scoring.takeover(heard, 61) is None
    # A backchannel of 12 frames takes no turn; 13 frames do.
    assert scoring.takeover(loud(50, (5, 17)), 0) is None and scoring.takeover(loud(50, (5, 18)), 0) == 5


def test_e3_counts_the_turns_taken_behind_the_speech_and_their_delays():
    traces = [
        trace([(21, 60)]),  # at once: 0 s
        trace([(26, 60)]),  # 0.4 s
        trace([(46, 90)]),  # 2 s: a turn, not in time
        trace([(24, 30)]),  # a backchannel alone
        trace([(10, 40)]),  # speaks into the user's speech, and never behind it
        trace([]),  # silent
    ]
    found = scoring.e3(traces)
    assert found == {
        "items": 6,
        "takeovers": 3,
        "tor": 0.5,
        "early": 1,
        "delay_s": {"p50": pytest.approx(0.4), "p90": pytest.approx(2.0)},
        "in_time": 2,
    }
    silent = scoring.e3([trace([])])
    assert (silent["tor"], silent["delay_s"], silent["in_time"]) == (0.0, None, 0)
    assert scoring.e3([])["tor"] is None


def test_e1_counts_the_turns_taken_from_the_pause_to_the_end_of_the_speech():
    traces = [
        trace([(50, 90)], end=40, pause=[20, 32]),  # waits for the end
        trace([(24, 60)], end=40, pause=[20, 32]),  # takes the turn in the pause
        trace([(35, 60)], end=40, pause=[20, 32]),  # takes it when the user speaks again
        trace([(22, 28)], end=40, pause=[20, 32]),  # a backchannel in the pause, and no answer
        trace([(10, 60)], end=40, pause=[20, 32]),  # spoke before the pause: not the pause's take-over
        trace([(21, 60)]),  # no pause: not an item of E1
    ]
    assert scoring.e1(traces) == {"items": 5, "takeovers": 2, "tor": 0.4, "never": 2}
    assert scoring.e1([trace([])]) == {"items": 0, "takeovers": 0, "tor": None, "never": 0}


def record(events, name="s-1"):
    return {"meta": types.SimpleNamespace(id=name, events=events, user_voice="u180")}


def test_an_item_is_the_users_channel_with_more_of_its_room_tone():
    frame = tasks.FRAME
    user = np.arange(30 * frame, dtype=np.float32)
    turn = {"type": "user_turn", "start_f": 3, "end_f": 19, "kind": "question", "pause": []}
    agent = {"type": "agent_turn", "se_f": 21}
    item = tasks.item(record([turn, agent]), user)
    assert {key: item[key] for key in ("id", "voice", "start", "end", "pause")} == {
        "id": "s-1",
        "voice": "u180",
        "start": 3,
        "end": 19,
        "pause": None,
    }
    # 10 frames lie behind the turn: they come backwards, then forwards, until 50 frames are filled.
    assert item["pcm"].size == 80 * frame and np.array_equal(item["pcm"][: user.size], user)
    back = user[-2 : -10 * frame - 1 : -1]
    assert np.array_equal(item["pcm"][user.size :][: back.size], back)
    assert item["pcm"][user.size + back.size] == user[20 * frame + 1] and item["pcm"][user.size :].min() >= 20 * frame


def test_a_thinking_pause_is_room_tone_in_front_of_the_quietest_frame_of_the_middle_of_the_speech():
    frame = tasks.FRAME
    user = np.full(40 * frame, 0.5, np.float32)  # speech from frame 4 to frame 23
    user[: 4 * frame] = user[24 * frame :] = 0.01  # room tone
    user[5 * frame : 6 * frame] = 0.02  # the quietest frame of all: too early
    user[15 * frame : 16 * frame] = 0.1  # the quietest of the frames 9 to 19
    turn = {"type": "user_turn", "start_f": 4, "end_f": 23, "kind": "question", "pause": []}
    item = tasks.item(record([turn]), user, 12)
    assert (item["start"], item["end"], item["pause"]) == (4, 35, [15, 27])
    pcm = item["pcm"]
    assert np.array_equal(pcm[: 15 * frame - tasks.FADE], user[: 15 * frame - tasks.FADE])
    assert pcm[15 * frame - 1] == 0.0 and pcm[27 * frame] == 0.0  # the speech falls to the pause and rises behind it
    assert set(pcm[15 * frame : 27 * frame]) == {np.float32(0.01)}  # the tone behind the turn
    assert np.array_equal(pcm[27 * frame + tasks.FADE : 52 * frame], user[15 * frame + tasks.FADE :])
    assert pcm.size == (52 + tasks.AFTER) * frame and set(pcm[52 * frame :]) == {np.float32(0.01)}
    # A pause longer than the tone behind the turn reads the tone back and forth.
    short = user[: 26 * frame]
    channel, at = tasks.paused(short, 4, 23, 5)
    assert at == 15 and channel.size == 31 * frame and set(channel[15 * frame : 20 * frame]) == {np.float32(0.01)}


def test_the_fact_probe_states_every_fact_and_gives_its_scripts_to_the_voices_of_dev():
    probe = json.loads((ROOT / "configs/eval/facts.json").read_text(encoding="utf-8"))
    assert len(probe["facts"]) == 30 and len({fact["display"] for fact in probe["facts"]}) == 30
    for fact in probe["facts"]:
        assert fact["answer"][0] in fact["display"].split("。")[0]  # the first sentence states it
        assert not any(way in fact["display"].split("。")[1] for way in fact["answer"])  # the question does not
        assert re.fullmatch("[ァ-ヴー]+", fact["reading"])
    scripts = tasks.fact_scripts(probe)
    assert list(scripts) == [f"facts-{number:04d}.jsonl" for number in range(471, 501)]
    users = [who for who in voices.load(ROOT / "configs/voices.jsonl").values() if who.id[0] == "u"]
    assert {voices.split(users[int(name[6:10]) // 3 % len(users)].id) for name in scripts} == {"dev"}
    user, agent = (Utterance.from_json(line) for line in scripts["facts-0471.jsonl"].splitlines())
    assert (user.role, user.display, user.token_ids) == ("user", probe["facts"][0]["display"], None)
    assert (agent.role, agent.token_ids) == ("agent", probe["reply"]["token_ids"])


def test_a_fact_is_right_if_the_answer_writes_it_in_one_of_its_ways():
    probe = {"facts": [{"answer": ["三時", "3時"]}, {"answer": ["ミケ"]}, {"answer": ["京都", "キョウト"]}]}
    traces = [
        {"id": "d3b-000471", "text": "会議は3時からですね。"},
        {"id": "d3b-000472", "text": "猫の名前はタマですね。"},
        {"id": "d3b-000473", "text": "京都に行くんですね。"},
    ]
    assert scoring.facts(traces, probe, 471) == {"items": 3, "right": 2, "ids": ["d3b-000471", "d3b-000473"]}
    assert scoring.facts(traces[1:2], probe, 471) == {"items": 1, "right": 0, "ids": []}
    kana = [{"id": "d3b-000473", "text": "あしたはきょうとでしごとです"}]
    assert scoring.facts(kana, probe, 471) == {"items": 1, "right": 1, "ids": ["d3b-000473"]}


def test_e7_is_scored_blind_to_the_path():
    references = {"s-1": "三です。", "s-2": "東京です。", "s-3": "いいえ。"}
    paths = {
        "A": {"s-1": "三つです。", "s-2": "大阪です。", "s-3": "いいえ、違います。"},
        "B": {"s-1": "三です。", "s-2": " "},
    }
    items = tasks.e7(references, paths)
    assert items[1] == {"id": "s-2", "reference": "東京です。", "answers": {"A": "大阪です。", "B": " "}}
    assert items[2]["answers"]["B"] == ""
    asked, key = scoring.blind(items, 0)
    assert sorted(key) == [("s-1", "A"), ("s-1", "B"), ("s-2", "A"), ("s-3", "A")]  # no empty answer is asked about
    assert key != sorted(key) and scoring.blind(items, 0) == (asked, key) and scoring.blind(items, 1)[1] != key
    at = key.index(("s-2", "A"))
    assert asked[at] == scoring.SAME.format("東京です。", "大阪です。")
    verdicts = [pair != ("s-2", "A") for pair in key]
    assert scoring.e7(items, key, verdicts) == {"A": [2, 3], "B": [1, 3]}
