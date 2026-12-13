import importlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.cloud import basis as cloud
from saplex.datagen import basis
from saplex.datagen.schema import TokenTiming, Utterance
from saplex.datagen.streams import LEAD, build_stream
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.stream import Spec

SPEC = Spec.from_first_id()
TOKENS = {i: "あ".encode() for i in range(1000, 1100)}
# Speaker 0 is the agent and speaker 1 the user, 100 s each, 3 speaks in 40-45 s: a made-up conversation.
BY = {
    0: [(2.0, 4.0), (8.0, 8.3), (15.0, 18.0), (24.0, 26.0), (50.0, 52.0)],
    1: [(4.4, 7.5), (9.0, 14.0), (18.4, 23.0), (26.5, 33.0), (41.0, 44.0), (52.5, 60.0), (62.0, 70.0)],
    2: [(40.0, 45.0)],
}


def words(clips, texts):
    return [[(text, 0.2, len(clip) / RATE - 0.2)] for clip, text in zip(clips, texts, strict=True)]


def hear(clips):  # one token for each 0.4 s of a clip
    return [list(range(1000, 1000 + max(1, round(len(clip) / RATE / 0.4)))) for clip in clips]


def codes(user, agent):
    frames = len(user) // SAMPLES
    return (np.zeros((frames, 8), "int16"),) * 2


def pack(user, agent):  # the user's channel as raw float32, in place of FLAC
    return np.asarray(user, "float32").tobytes()


def spell(ids):
    return "あ" * len(ids)


def heard(tracks, by, timed=words):
    keys = cloud.asked(by, len(next(iter(tracks.values()))) / RATE, set(), set(), [])
    clips = [tracks[who][slice(*basis.clip_range(turn))] for who, turn in keys]
    turns = [turn for _, turn in keys]
    return dict(zip(keys, cloud.place(spell, timed, hear(clips), clips, turns, SPEC, TOKENS), strict=True))


def tracks(seconds=100):
    rng = np.random.default_rng(1)
    return {who: rng.normal(0, 0.1, seconds * RATE).astype("float32") for who in BY}


def test_a_held_out_speaker_is_never_the_agent_or_the_user(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    tracks_ = tracks()
    assert all(who != 1 for who, _ in cloud.asked(by, 100.0, {1}, set(), []))
    voices, held = [], []
    for banned in ({1}, set()):
        records, stats = cloud.convert(
            12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {}, banned, set(), []
        )
        voices.append({voice for one in records for voice in (one["meta"].agent_voice, one["meta"].user_voice)})
        held.append(stats["speakers held out"])
    assert held == [1, 0] and "bs-01" not in voices[0] and "bs-01" in voices[1]


def test_tracks_of_different_length_are_refused():
    tracks_ = tracks()
    tracks_[1] = tracks_[1][: 50 * RATE]
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    with pytest.raises(ValueError, match="length"):
        cloud.convert(12, tracks_, by, {}, codes, pack, SPEC, TOKENS, {}, set(), set(), [])


def test_a_conversation_gives_records_that_pass_the_grammar_checker(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)  # the made-up speakers talk for 10 s
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    tracks_ = tracks()
    records, stats = cloud.convert(
        12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {"source": "test"}, set(), set(), []
    )
    assert records and stats["agent turns heard"] > 0 and stats["seconds in records"] > 0
    names = {one["meta"].id for one in records}
    assert all(re.fullmatch(r"bs-012-\d\d-\d\d-\d{3}", name) for name in names) and len(names) == len(records)
    assert {voice for one in records for voice in (one["meta"].agent_voice, one["meta"].user_voice)} <= {
        "bs-00",
        "bs-01",
        "bs-02",
    }
    assert {one["meta"].rights_id for one in records} == {basis.RIGHTS}
    for one in records:  # the user's audio is kept, as long as the record, and is a stretch of the user's track
        user = np.frombuffer(one["audio"], "float32")
        assert len(user) == one["meta"].frames * SAMPLES
        assert np.abs(user).max() > 0
    assert {one["meta"].split for one in records} == {"train"}
    assert all(one["meta"].agent_voice != one["meta"].user_voice for one in records)
    events = [event for one in records for event in one["meta"].events]
    assert not [name for name in stats if name.startswith("records refused")]  # every record passed the checker
    assert any(event["type"] == "agent_backchannel" for event in events)
    assert all(0 < event["weight"] <= 1 for event in events if "weight" in event)
    # the stretch around the third speaker is not used, as the user's turn 41-44 s overlaps it
    assert stats["seconds: three speakers or an overlap"] > 0


# A placed agent turn whose tokens sound for 2.4 s from the start of its clip, built as `place` builds one.
SLOW = TokenTiming([0.16, 0.56, 0.72, 0.72, 1.2, 1.6, 2.4], [2, 5], [1, 4], [], 1.0)
PLACED = {
    "built": build_stream(
        Utterance("agent", "あ" * 7, "ア" * 7, list(range(1000, 1007)), "statement", "bs"), SLOW, SPEC, {}
    ),
    "onsets": SLOW.onset_s,
    "end": 2.6,
}


@pytest.mark.parametrize(
    ("by", "why"),
    [
        # a third speaker ends 0.35 s before the agent's first turn: its SE would fall before the stretch
        ({0: [(2.05, 4.6), (50.6, 53.0)], 1: [(6.5, 50.0)], 2: [(0.5, 1.7)]}, "dropped"),
        # the stretch ends at 60 s: the agent's second turn would be cut
        ({0: [(2.0, 4.6), (57.5, 61.0)], 1: [(6.5, 57.0)]}, "at an edge"),
        # the agent's second turn starts 1.0 s before the user's turn ends, and the user goes on under it
        ({0: [(2.0, 4.6), (9.0, 12.0)], 1: [(4.8, 10.0), (12.5, 20.0)]}, "over the user"),
    ],
)
def test_a_record_that_would_lose_a_long_agent_turn_or_talk_over_the_user_is_refused(monkeypatch, by, why):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    tracks_ = {who: np.full(70 * RATE, 0.1, "float32") for who in by}
    heard_ = {(0, turn): PLACED for turn in by[0]}
    records, stats = cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])
    assert records == [] and stats == stats | {f"records refused: long turn {why}": 1}


def run(by, heard_, seconds=90):
    tracks_ = {who: np.full(seconds * RATE, 0.1, "float32") for who in by}
    return cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])


@pytest.mark.parametrize(
    ("by", "lost", "refused"),
    [
        # the agent's long turn ends 0.5 s into the second stretch (cut at 60 s): it would not sound in full there
        ({0: [(2.0, 4.6), (50.5, 58.5), (71.0, 80.0)], 1: [(6.5, 50.0), (59.0, 70.0)]}, (), 1),
        # a long turn that was not placed ends in the first frame of the stretch behind it, whose label is IGNORE
        ({0: [(2.0, 5.5), (20.5, 23.0)], 1: [(6.1, 20.0), (23.5, 30.0)]}, [(2.0, 5.5)], 0),
        # a short turn too close to the turn before it is dropped alone
        ({0: [(2.0, 4.6), (5.3, 5.9), (20.5, 23.0)], 1: [(6.5, 20.0), (23.5, 30.0)]}, (), 0),
        # a short turn over the stretch's end
        ({0: [(2.0, 4.6), (59.2, 60.2)], 1: [(6.5, 58.5)]}, (), 0),
    ],
)
def test_only_a_long_agent_turn_that_sounds_in_a_stretch_but_not_in_full_refuses_it(monkeypatch, by, lost, refused):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    records, stats = run(by, {(0, turn): "alignment" if turn in lost else PLACED for turn in by[0]})
    assert len(records) == 1 and records[0]["meta"].id == "bs-003-00-01-000"
    assert {k: v for k, v in stats.items() if k.startswith("records refused")} == (
        {"records refused: long turn at an edge": refused} if refused else {}
    )
    assert stats["turns dropped: too close"] == (by[0][1] == (5.3, 5.9))


# The turn of PLACED whose first token sounds at the start of its clip: its SE is as early as a SE can be.
EARLY = TokenTiming([0.0, 0.4, 0.56, 0.56, 1.04, 1.44, 2.24], [2, 5], [1, 4], [], 1.0)
EARLIEST = {
    "built": build_stream(
        Utterance("agent", "あ" * 7, "ア" * 7, list(range(1000, 1007)), "statement", "bs"), EARLY, SPEC, {}
    ),
    "onsets": EARLY.onset_s,
    "end": 2.4,
}


@pytest.mark.parametrize(
    ("by", "lost"),
    [
        # the agent's reply starts 0.1 s behind the end of the stretch (the user's last turn, cut at 60 s)
        ({0: [(2.0, 4.6), (58.1, 62.0)], 1: [(6.5, 57.0)]}, ()),
        # and 1.2 s behind the user's last turn, whose stretch ends 1 s behind it
        ({0: [(2.0, 4.6), (59.2, 62.0)], 1: [(6.5, 58.0)]}, ()),
        # a long turn that was not placed ends the stretch where it starts, on a frame and between two
        ({0: [(2.0, 4.6), (20.0, 23.0)], 1: [(6.5, 19.5)]}, [(20.0, 23.0)]),
        ({0: [(2.0, 4.6), (20.03, 23.0)], 1: [(6.5, 19.5)]}, [(20.03, 23.0)]),
    ],
)
def test_a_record_ends_before_the_se_of_the_agent_turn_behind_it(monkeypatch, by, lost):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    heard_ = {(0, turn): "silent" if turn in lost else EARLIEST for turn in by[0]}
    records, stats = run(by, heard_)
    [(f0, f1)] = basis.windows(by, 0, 1, 90.0, cuts=lost)[0]
    se = basis.clip_range(by[0][1])[0] // SAMPLES - EARLIEST["built"][3]["clip"]  # the earliest it can be
    assert f0 < se < f1  # the stretch holds the SE of the turn behind it
    assert len(records) == 1 and f0 + records[0]["meta"].frames <= se  # the record does not
    assert not [name for name in stats if name.startswith("records refused")]


@pytest.mark.parametrize(
    ("by", "lost", "holders"),
    [
        # the reply crosses the end that the lost long turn behind it gives: the record ends before the reply's SE
        ({0: [(2.0, 4.6), (12.42, 13.15), (13.76, 18.0)], 1: [(5.0, 12.96), (18.5, 25.0)]}, [(13.76, 18.0)], 0),
        # the reply crosses the end of a stretch cut at 60 s: its SE is in the next record only
        ({0: [(2.0, 4.6), (59.3, 60.4), (70.5, 73.0)], 1: [(5.0, 50.0), (51.0, 59.0), (61.0, 70.0)]}, [], 1),
    ],
)
def test_a_short_reply_over_the_end_of_a_record_has_its_se_as_se_in_every_record_that_holds_it(
    monkeypatch, by, lost, holders
):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    records, _ = run(by, {(0, turn): "alignment" if turn in lost else EARLIEST for turn in by[0]})
    starts = [f0 for f0, _ in basis.windows(by, 0, 1, 90.0, cuts=lost)[0]]
    se = basis.clip_range(by[0][1])[0] // SAMPLES - EARLIEST["built"][3]["clip"]
    labels = []
    for one in records:  # the agent 0's
        f0 = starts[int(one["meta"].id.removeprefix("bs-003-00-01-"))]
        labels += [one["label"][se - f0]] if f0 <= se < f0 + one["meta"].frames else []
    assert labels == [SPEC.se] * holders


# A placed short reply: two tokens in its first 0.4 s; its SE is 3 frames before its clip, its SS 6 frames behind.
QUICK = TokenTiming([0.2, 0.4], [1], [], [], 1.0)
REPLY = {
    "built": build_stream(Utterance("agent", "ああ", "アア", [1000, 1001], "statement", "bs"), QUICK, SPEC, {}),
    "onsets": QUICK.onset_s,
    "end": 0.6,
}


@pytest.mark.parametrize(
    ("by", "cuts", "start", "holders"),
    [
        # the stretch split at 60 s starts 1 s before the user's turn at 59 s, at frame 725, in the reply's stream
        ({0: [(2.0, 4.6), (58.1, 58.7), (70.5, 73.0)], 1: [(5.0, 50.0), (51.0, 57.4), (59.0, 70.0)]}, [], 727, [1, 0]),
        # the reply's stream ends before frame 725: nothing changes
        ({0: [(2.0, 4.6), (57.8, 58.4), (70.5, 73.0)], 1: [(5.0, 50.0), (51.0, 57.4), (59.0, 70.0)]}, [], 725, [1, 0]),
        # the stretch behind a cut starts at its end, frame 250, in the stream of the reply behind it
        ({0: [(2.0, 4.6), (20.1, 20.7), (30.0, 32.0)], 1: [(5.0, 19.0), (21.5, 29.5)]}, [(19.5, 20.0)], 252, [0, 0]),
        # the reply's SE is in the stretch's third frame: it is laid there and nothing changes
        ({0: [(2.0, 4.6), (20.6, 21.2), (30.0, 32.0)], 1: [(5.0, 19.0), (21.5, 29.5)]}, [(19.5, 20.0)], 250, [0, 1]),
        # its SE on the stretch's first frame (250): the record starts behind its SS; on the second: it is laid there
        ({0: [(2.0, 4.6), (20.48, 21.08), (30.0, 32.0)], 1: [(5.0, 19.0), (21.5, 29.5)]}, [(19.5, 20.0)], 257, [0, 0]),
        ({0: [(2.0, 4.6), (20.55, 21.15), (30.0, 32.0)], 1: [(5.0, 19.0), (21.5, 29.5)]}, [(19.5, 20.0)], 250, [0, 1]),
    ],
)
def test_a_record_starts_behind_the_ss_of_a_short_reply_over_its_start(monkeypatch, by, cuts, start, holders):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    tracks_ = {0: np.full(90 * RATE, 0.1, "float32"), 1: np.arange(90 * RATE, dtype="float32")}  # tells the start
    agents = []

    def keep(user, agent):
        agents.append(agent)
        return user.tobytes()

    heard_ = {(0, turn): REPLY if turn == by[0][1] else EARLIEST for turn in by[0]}
    records, stats = cloud.convert(3, tracks_, by, heard_, codes, keep, SPEC, TOKENS, {}, set(), set(), cuts)
    starts = [int(np.frombuffer(one["audio"], "float32")[0]) // SAMPLES for one in records]
    assert len(records) == 2 and starts[1] == start and not [k for k in stats if k.startswith("records refused")]
    first, last = basis.clip_range(by[0][1])
    se = first // SAMPLES - REPLY["built"][3]["clip"]
    for f0, one, agent, holds in zip(starts, records, agents, holders, strict=True):  # its stream in full or not at all
        held = [one["label"][k - f0] for k in range(se, se + len(REPLY["built"][0])) if 0 <= k - f0 < len(one["label"])]
        assert held == list(REPLY["built"][0]) * holds
        speech = agent[max(0, first - f0 * SAMPLES) : max(0, last - f0 * SAMPLES)]
        assert (np.abs(speech).max(initial=0) > 0) == holds  # and its speech in the agent channel with it


def held(records, turn, one):
    """The labels in each record of the agent 0 and the user 1 of `records` (`convert_marked`) at the frames of the
    stream of the agent's placed `turn` (`one`)."""
    se, found = basis.clip_range(turn)[0] // SAMPLES - one["built"][3]["clip"], []
    for record in (r for r in records if r["meta"].id.startswith("bs-003-00-01-")):
        f0, frames = int(np.frombuffer(record["audio"], "float32")[0]) // SAMPLES, len(record["label"])
        found.append([record["label"][k - f0] for k in range(se, se + len(one["built"][0])) if 0 <= k - f0 < frames])
    return found


def convert_marked(by, heard_, cuts=(), seconds=90):
    """`convert` with every track `arange` (it tells where a record starts) and the agent channels kept."""
    tracks_ = {who: np.arange(seconds * RATE, dtype="float32") for who in by}
    agents = []

    def keep(user, agent):
        agents.append(agent)
        return user.tobytes()

    records, stats = cloud.convert(3, tracks_, by, heard_, codes, keep, SPEC, TOKENS, {}, set(), set(), list(cuts))
    return records, stats, agents


# A placed long turn whose first word sounds 0.5 s after the turn's start (0.24 s into its clip): its SE is behind
# its clip's start.
LATE_T = TokenTiming([0.74, 1.14, 1.3, 1.3, 1.78, 2.18, 2.98], [2, 5], [1, 4], [], 1.0)
LATE = {
    "built": build_stream(
        Utterance("agent", "あ" * 7, "ア" * 7, list(range(1000, 1007)), "statement", "bs"), LATE_T, SPEC, {}
    ),
    "onsets": LATE_T.onset_s,
    "end": 3.18,
}


def test_a_turn_whose_clip_starts_before_the_stretch_and_whose_se_is_in_it_is_laid_whole(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the third speaker's guard ends at 19.9 s: the stretch starts at frame 249, the clip of the turn at 20 s at 247
    by = {0: [(20.0, 23.0), (30.0, 33.0)], 1: [(23.5, 29.5), (33.5, 40.0)], 2: [(18.0, 19.6)]}
    turn = by[0][0]
    records, stats, agents = convert_marked(by, {(0, turn): LATE, (0, by[0][1]): PLACED}, seconds=60)
    assert basis.windows(by, 0, 1, 60.0)[0][0][0] == 249 and basis.clip_range(turn)[0] // SAMPLES == 247
    mine = [k for k, one in enumerate(records) if one["meta"].id == "bs-003-00-01-000"]
    assert len(mine) == 1 and not [name for name in stats if name.startswith("records refused")]
    assert held([records[mine[0]]], turn, LATE) == [list(LATE["built"][0])]
    last = basis.clip_range(turn)[1] - int(0.05 * RATE)  # its clip from the stretch's start, in place, but the fade
    assert (agents[mine[0]][: last - 249 * SAMPLES] == np.arange(249 * SAMPLES, last)).all()


@pytest.mark.parametrize(
    ("by", "frames"),
    [
        # behind the end of the user's turn: the first record ends at its earliest SE
        ({0: [(2.0, 4.6), (12.3, 13.0), (20.5, 23.0)], 1: [(5.0, 12.0), (14.0, 20.0), (23.5, 30.0)]}, [134, 213]),
        # over it: that user turn is left out too, as for a lost long turn
        ({0: [(2.0, 4.6), (11.8, 12.5), (20.5, 23.0)], 1: [(5.0, 12.0), (14.0, 20.0), (23.5, 30.0)]}, [214]),
        # behind a short user turn that follows the long one: still the answer to it
        ({0: [(2.0, 4.6), (13.2, 13.8), (16.0, 19.0)], 1: [(5.0, 12.0), (12.7, 12.95), (19.5, 25.0)]}, [139, 127]),
        # and the user goes on with a long turn, which no agent turn answers before the next one
        ({0: [(2.0, 4.6), (13.2, 13.8), (26.0, 29.0)], 1: [(5.0, 12.0), (12.7, 12.95), (14.6, 25.5)]}, [139, 202]),
    ],
)
@pytest.mark.parametrize("why", ["alignment", "unended", None])  # None: never heard
def test_a_short_answer_to_a_long_user_turn_that_is_not_placed_ends_the_stretch(monkeypatch, by, frames, why):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    answer = by[0][1]
    heard_ = {(0, turn): PLACED for turn in by[0] if turn != answer} | ({(0, answer): why} if why else {})
    records, stats = run(by, heard_ | {(1, turn): "alignment" for turn in by[1]})  # 1's turns: heard, not placed
    starts = [f0 for f0, _ in basis.windows(by, 0, 1, 90.0, cuts=[answer])[0]]
    se = basis.clip_range(answer)[0] // SAMPLES - LEAD - 2  # the earliest that its SE can be
    assert [one["meta"].frames for one in records] == frames  # no record of the agent 1: its turns are lost
    assert all(not f0 <= se < f0 + one["meta"].frames for f0, one in zip(starts, records, strict=True))
    assert stats["short turns lost in records"] == 0 and stats["turns not heard in stretches"] == (why is None)


def test_an_answer_is_the_first_agent_turn_behind_the_user_s_last_long_turn():
    users = [(0.2, 1.5), (5.0, 12.0), (12.7, 12.95)]  # the user's first turn is long (1.3 s), the last one short
    assert cloud.answers((13.2, 13.8), users, [(2.0, 4.6), (11.5, 12.5)])  # a turn over the user's end is no answer
    assert not cloud.answers((13.2, 13.8), users, [(2.0, 4.6), (12.0, 12.5)])  # one at the user's end is
    assert cloud.answers((12.3, 13.0), [(5.0, 12.0), (12.3, 14.0)], [])  # a user turn that starts with it is behind
    assert cloud.answers((11.22, 11.8), users[:2], []) and not cloud.answers((11.18, 11.8), users[:2], [])


@pytest.mark.parametrize(
    ("answer", "frames"),
    [
        ((11.22, 11.8), [(162, 214)]),  # starts 0.78 s before the user's end: an answer, cut with that user turn
        ((11.18, 11.8), [(0, 376)]),  # 0.82 s before: no answer, dropped alone (a backchannel)
    ],
)
def test_a_lost_short_turn_answers_from_talk_over_before_the_end_of_the_user_s_last_long_turn(
    monkeypatch, answer, frames
):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the user's first turn (0.2-1.0 s) is short: the answer follows the long one at 5-12 s
    by = {0: [(2.0, 4.6), answer, (20.5, 23.0)], 1: [(0.2, 1.0), (5.0, 12.0), (14.0, 20.0), (23.5, 30.0)]}
    heard_ = {(0, t): PLACED for t in by[0] if t != answer} | {(0, answer): "alignment"}
    records, _, _ = convert_marked(by, heard_)
    assert [(int(np.frombuffer(r["audio"], "float32")[0]) // SAMPLES, r["meta"].frames) for r in records] == frames


@pytest.mark.parametrize(("start", "refused"), [(9.18, True), (9.22, False)])  # 0.82 s, 0.78 s before the user's end
def test_a_long_turn_talks_over_the_user_from_talk_over_before_the_end_of_a_long_user_turn(monkeypatch, start, refused):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    by = {0: [(2.0, 4.6), (start, 12.0)], 1: [(0.3, 1.5), (4.8, 10.0), (12.5, 20.0)]}
    records, stats = run(by, {(0, t): PLACED for t in by[0]}, seconds=30)
    assert len(records) == (not refused) and stats.get("records refused: long turn over the user", 0) == refused


def test_a_long_turn_whose_row_ends_in_the_second_frame_of_a_stretch_refuses_it(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the stretch split at 60 s starts at frame 725 (58.0 s); the agent's long turn ends at 58.12 s, in frame 726
    by = {0: [(2.0, 4.6), (55.5, 58.12), (70.5, 73.0)], 1: [(5.0, 50.0), (51.0, 55.0), (59.0, 70.0)]}
    records, stats = run(by, {(0, t): PLACED for t in by[0]})
    assert stats["records refused: long turn at an edge"] == 1
    assert [one["meta"].id for one in records] == ["bs-003-00-01-000"]


@pytest.mark.parametrize(
    ("by", "word"),
    [
        # the reply's word of 4 tokens ends 0.05 s before its row: its SE is in the stretch (12-375), its SS behind it
        (
            {
                0: [(2.0, 4.6), (29.4, 30.0), (40.0, 43.0)],
                1: [(5.0, 30.0), (31.5, 39.5), (43.5, 50.0)],
                2: [(30.35, 31.0)],
            },
            (0.7, 0.95),
        ),
        # two speakers around it: the stretch ends 1 s behind the user's turn, which is left out as it meets 2's turn
        (
            {
                0: [(2.0, 4.6), (29.4, 30.0), (40.0, 43.0)],
                1: [(5.0, 29.45), (30.05, 36.0), (43.5, 50.0)],
                2: [(35.5, 36.5)],
            },
            (0.7, 0.8),
        ),
    ],
)
def test_a_short_reply_whose_stream_crosses_the_end_is_whole_or_out_of_the_record(monkeypatch, by, word):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    short = by[0][1]
    clip = np.full(90 * RATE, 0.1, "float32")[slice(*basis.clip_range(short))]

    def timed(clips, texts):
        return [[(texts[0], *word)]]

    [one] = cloud.place(spell, timed, [list(range(1000, 1004))], [clip], [short], SPEC, TOKENS)
    records, _, _ = convert_marked(by, {(0, t): one if t == short else EARLIEST for t in by[0]})
    assert held(records, short, one) == [[], []]


@pytest.mark.parametrize(
    ("end", "holders", "refused"),
    [
        (57.4, 2, 0),  # its row ends before the stretch's first frame (57.44 s): the record starts behind its SS
        (57.47, 2, 0),  # in the first frame, whose label is IGNORE: the same
        (57.53, 1, 1),  # in the second frame: it crosses the edge, and the record is refused
    ],
)
def test_a_long_turn_whose_stream_crosses_the_start_but_not_its_row_is_out_of_the_record(
    monkeypatch, end, holders, refused
):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the stretch split at 60 s starts at frame 718, 1 s before the user's next turn; the agent's long turn's last
    # word of 6 tokens sounds at 57.4 s: its SS is at frame 720
    by = {0: [(2.0, 4.6), (55.0, end), (62.5, 64.0), (75.5, 77.0)]}
    by[1] = [(5.0, 50.0), (51.0, 54.5), (58.45, 62.0), (64.5, 75.0), (77.5, 85.0)]
    timing = TokenTiming([0.3, 0.8, 1.3, 1.8] + [2.6] * 6, [2, 4], [1, 3], [], 1.0)
    ids = list(range(1000, 1010))
    built = build_stream(Utterance("agent", "あ" * 10, "ア" * 10, ids, "statement", "bs"), timing, SPEC, {})
    one = {"built": built, "onsets": timing.onset_s, "end": 2.75}
    records, stats, _ = convert_marked(by, {(0, t): one if t == by[0][1] else EARLIEST for t in by[0]}, seconds=100)
    assert held(records, by[0][1], one) == [list(built[0]), []][:holders]
    assert {k: v for k, v in stats.items() if k.startswith("records refused")} == (
        {"records refused: long turn at an edge": 1} if refused else {}
    )


@pytest.mark.parametrize(("first", "user", "seconds"), [(0.08, (0.4, 16.0), 14.96), (0.64, (0.3, 17.0), 15.5)])
def test_a_record_that_the_trims_leave_empty_is_refused(monkeypatch, first, user, seconds):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # short replies 0.62 s apart over a long user turn to the track's end: each one crosses the end that the one
    # behind it gives, down to the start
    by = {0: [(round(first + 1.6 * k, 2), round(first + 0.98 + 1.6 * k, 2)) for k in range(10)], 1: [user]}
    tracks_ = {who: np.full(round(seconds * RATE), 0.1, "float32") for who in by}
    heard_ = {(0, t): REPLY for t in by[0]}
    records, stats = cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])
    assert records == [] and stats["records refused: empty"] == 1


@pytest.mark.parametrize(
    ("turn", "untimed", "placed"),
    [
        ((0.0, 3.0), (1.15, 0.0), False),  # at the track's start: the clip has no PAD before the turn
        ((26.5, 29.9), (0.0, 1.05), False),  # at the track's end, which cuts the clip
        ((26.5, 29.6), (0.0, 0.95), True),
        ((5.07, 8.0), (0.95, 0.0), True),  # off the frame grid: the clip starts 0.27 s before the turn
    ],
)
def test_the_untimed_time_of_a_turn_is_measured_from_the_turn_not_from_its_clip(turn, untimed, placed):
    clip = np.full(30 * RATE, 0.1, "float32")[slice(*basis.clip_range(turn))]  # a track of 30 s
    first = basis.clip_range(turn)[0] / RATE
    span = (turn[0] - first + untimed[0], turn[1] - first - untimed[1])  # the timed words, in the clip
    ids = [list(range(1000, 1004))]
    [found] = cloud.place(spell, lambda clips, texts: [[(texts[0], *span)]], ids, [clip], [turn], SPEC, TOKENS)
    assert (found if isinstance(found, str) else "placed") == ("placed" if placed else "coverage")


@pytest.mark.parametrize("late", [0, 1])  # the word that ends last: not always the last word
@pytest.mark.parametrize(("past", "placed"), [(-0.2, True), (0.039, True), (0.05, False), (1.0, False)])
def test_a_turn_whose_words_are_timed_past_its_clip_is_not_placed(past, placed, late):
    # the aligner can time words past the end of a clip (seen: words to 0.96 s in a clip of 0.43 s); `lay` would feed
    # tokens with no sound, or drop the turn (past 1.0 s: 3 of 4 tokens) and a record keep its time with no tokens
    turn = (5.0, 5.6)  # its clip is 4.8-5.8 s of the track
    clip = np.full(30 * RATE, 0.1, "float32")[slice(*basis.clip_range(turn))]
    ends = [0.5, 0.5]
    ends[late] = len(clip) / RATE + past

    def timed(clips, texts):  # two words, in the clip
        return [[(texts[0][:2], 0.2, ends[0]), (texts[0][2:], 0.3, ends[1])]]

    [found] = cloud.place(spell, timed, [list(range(1000, 1004))], [clip], [turn], SPEC, TOKENS)
    assert (found if isinstance(found, str) else "placed") == ("placed" if placed else "alignment")
    if placed:  # and what is placed, `lay` lays
        spoken = [{"frame": 10, "pcm": clip, "stream": found["built"]} | {k: found[k] for k in ("onsets", "end")}]
        assert basis.lay(40, np.zeros(40 * SAMPLES, "float32"), spoken, [], SPEC)["dropped"] == []


SINE = np.sin(2 * np.pi * 1000 * np.arange(RATE) / RATE)  # 1 kHz, 1 s: its RMS is 3 dB under its peak


@pytest.mark.parametrize(
    ("level", "where", "kind"),
    [
        (None, "all", "alignment"),  # digital silence: the track lost the turn
        (-60.0, "all", "alignment"),
        (-50.1, "10 ms", "alignment"),  # its loudest 10 ms just under QUIET
        (-49.9, "10 ms", "placed"),  # and just over it
        (-45.0, "all", "placed"),  # quiet, and still a voice
        (-51.0, "sine", "alignment"),  # the level is the RMS: this sine's peak is at -48 dBFS
        (-49.0, "sine", "placed"),
    ],
)
def test_a_turn_whose_clip_holds_no_sound_is_lost_as_alignment(level, where, kind):
    turn = (5.0, 5.6)  # its clip is 4.8-5.8 s of the track
    first, last = basis.clip_range(turn)
    clip = np.zeros(last - first, "float32")
    if where == "sine":
        clip[:] = 10 ** (level / 20) * np.sqrt(2) * SINE[: len(clip)]
    elif level is not None:
        clip[slice(None) if where == "all" else slice(2400, 2640)] = 10 ** (level / 20)  # all of it, or one 10 ms
    if level is not None:
        assert cloud.loudest(clip) == pytest.approx(level, abs=1e-3)

    def timed(clips, texts):  # the words of each clip, in its turn
        return [[(text, 0.2, 0.8)] for text in texts]

    [found] = cloud.place(spell, timed, [list(range(1000, 1004))], [clip], [turn], SPEC, TOKENS)
    assert (found if isinstance(found, str) else "placed") == kind
    assert cloud.place(spell, timed, [[]], [clip], [turn], SPEC, TOKENS) == ["silent"]  # no text: still `silent`


@pytest.mark.parametrize(
    ("sound", "kind"),
    [
        ((0, 24000), "placed"),  # all of the clip
        ((7680, 7920), "placed"),  # the first 10 ms under its tokens: its SE, LEAD frames later, at 0.32 s
        ((7440, 7680), "alignment"),  # the 10 ms before
        ((22800, 23040), "placed"),  # the last 10 ms: its SS, LEAD frames later, ends at 0.96 s
        ((23040, 23280), "alignment"),  # the 10 ms behind
        ((0, 7680), "alignment"),  # sound, and none under its tokens
    ],
)
def test_a_turn_whose_tokens_lie_over_no_sound_is_lost_as_alignment(sound, kind):
    turn = (5.0, 5.6)  # its clip is 4.8-5.8 s of the track
    first, last = basis.clip_range(turn)
    clip = np.zeros(last - first, "float32")
    clip[slice(*sound)] = 0.1

    def timed(clips, texts):  # 4 tokens at 0.5-0.8 s of the clip
        return [[(text, 0.5, 0.9)] for text in texts]

    [found] = cloud.place(spell, timed, [list(range(1000, 1004))], [clip], [turn], SPEC, TOKENS)
    assert (found if isinstance(found, str) else "placed") == kind


def test_the_tokens_of_a_clip_that_starts_after_its_se_sound_from_its_first_sample():
    turn = (5.0, 5.6)  # its clip is 4.8-5.8 s of the track
    first, last = basis.clip_range(turn)
    clip = np.zeros(last - first, "float32")
    clip[:240] = 0.1  # sound in its first 10 ms only

    def timed(clips, texts):  # 4 tokens from the clip's first sample: it starts 5 frames, over LEAD, behind the SE
        return [[(text, 0.0, 0.3)] for text in texts]

    [found] = cloud.place(spell, timed, [list(range(1000, 1004))], [clip], [turn], SPEC, TOKENS)
    assert isinstance(found, dict) and found["built"][3]["clip"] == 5


@pytest.mark.parametrize(
    ("start", "why"),
    [
        (3.0, "an answer to a silent user turn"),  # 1 s after the silent user turn ends
        (1.5, "an answer to a silent user turn"),  # under it
        (4.0, "an answer to a silent user turn"),  # ANSWER s after its end: the edge
        (4.01, ""),  # later: no answer to it
        (None, ""),  # no agent turn
    ],
)
def test_a_record_whose_agent_answers_a_silent_user_turn_is_unanswerable(start, why):
    user = np.random.default_rng(1).normal(0, 0.1, 10 * RATE).astype("float32")
    user[RATE : 2 * RATE] = 0  # the user's turn at 1-2 s is silent, the one at 6-7 s is not
    said, starts = [(1.0, 2.0), (6.0, 7.0)], [] if start is None else [start]
    assert cloud.unanswerable(user, said, starts) == why
    user[RATE : 2 * RATE] = 10 ** (-45 / 20)  # quiet, and still a voice
    assert cloud.unanswerable(user, said, starts) == ""
    assert cloud.unanswerable(np.zeros(10 * RATE, "float32"), said, starts) == "silent user channel"


@pytest.mark.parametrize(
    ("silent", "level", "kept", "why"),
    [
        ((9.0, 14.0), None, ["bs-012-00-01-001"], "an answer to a silent user turn"),  # the agent speaks at 15 s
        ((9.0, 14.0), -45.0, ["bs-012-00-01-000", "bs-012-00-01-001"], None),  # quiet, and a voice
        ((26.5, 33.0), None, ["bs-012-00-01-000", "bs-012-00-01-001"], None),  # no agent turn within ANSWER s
        ((0.0, 100.0), None, [], "silent user channel"),
    ],
)
def test_a_record_that_answers_a_silent_user_turn_is_refused(monkeypatch, silent, level, kept, why):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by, tracks_ = {who: basis.turns(rows) for who, rows in BY.items()}, tracks()
    part = slice(round(silent[0] * RATE), round(silent[1] * RATE))  # of the user's track
    tracks_[1][part] = 0 if level is None else tracks_[1][part] * 10 ** (level / 20) / 0.1
    records, stats = cloud.convert(12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {}, set(), set(), [])
    refused = {name.removeprefix("records refused: ") for name in stats if name.startswith("records refused")}
    assert sorted(one["meta"].id for one in records) == kept and refused == ({why} if why else set())


def test_an_agent_turn_that_lay_drops_answers_no_silent_user_turn(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by, tracks_ = {who: basis.turns(rows) for who, rows in BY.items()}, tracks()
    tracks_[1][round(4.4 * RATE) : round(7.5 * RATE)] = 0  # the agent's short turn at 8 s would answer it
    heard_, turn = heard(tracks_, by), (0, (8.0, 8.3))
    label, fed, cls, made = heard_[turn]["built"]
    heard_[turn] = heard_[turn] | {"built": (label, fed, cls, made | {"clip": 10**4})}  # its SE before the record
    records, stats = cloud.convert(12, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])
    assert stats["turns dropped: too close"] == 1  # `lay` dropped it, and the record stays
    assert sorted(one["meta"].id for one in records) == ["bs-012-00-01-000", "bs-012-00-01-001"]


def test_a_clip_or_a_window_under_10_ms_holds_no_sound():
    short = np.full(RATE // 100 - 1, 0.5, "float32")
    assert cloud.loudest(short) == -120.0
    assert cloud.place(spell, words, [list(range(1000, 1004))], [short], [(5.0, 5.6)], SPEC, TOKENS) == ["alignment"]
    built = ([0, 0], None, None, {"clip": 10})  # a stream that ends LEAD frames before its clip starts
    assert cloud.loudest(cloud.under(np.full(RATE, 0.5, "float32"), built)) == -120.0


def test_a_transcript_that_did_not_end_is_unended_and_an_empty_one_silent():
    clips = [np.full(3 * RATE, 0.1, "float32")] * 2
    assert cloud.place(spell, words, [None, []], clips, [(0.2, 2.8)] * 2, SPEC, TOKENS) == ["unended", "silent"]


def test_a_turn_whose_transcript_misses_part_of_its_speech_is_not_placed(monkeypatch):
    clips = [np.full(3 * RATE, 0.1, "float32")] * 5

    def timed(clips, texts):  # the turn is 0.2-2.8 s of its clip: in full, to 0.9 s before its end, its first half,
        spans = [[(0.2, 2.8)], [(0.2, 1.9)], [(0.2, 1.5)], [(1.4, 2.8)], []]  # from 1.2 s after its start, nothing
        return [[(text, *span) for span in one] for text, one in zip(texts, spans, strict=True)]

    found = cloud.place(spell, timed, hear(clips), clips, [(0.2, 2.8)] * 5, SPEC, TOKENS)
    assert [one if isinstance(one, str) else "placed" for one in found] == ["placed"] * 2 + ["coverage"] * 3
    # in a conversation, such a long turn is lost and ends the stretch: its time is in no record of its agent
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by, tracks_, turn = {who: basis.turns(rows) for who, rows in BY.items()}, tracks(), (15.0, 18.0)
    tracks_[1][int(15.4 * RATE) : int(17.6 * RATE)] = 0.7  # the user's track at that time
    clip = [tracks_[0][slice(*basis.clip_range(turn))]]
    half = cloud.place(spell, lambda clips, texts: [[(texts[0], 0.2, 1.8)]], hear(clip), clip, [turn], SPEC, TOKENS)
    for one, marked in ((None, True), (half[0], False)):
        heard_ = heard(tracks_, by) | ({(0, turn): one} if one else {})
        records, stats = cloud.convert(12, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])
        mine = [np.frombuffer(r["audio"], "float32") for r in records if r["meta"].agent_voice == "bs-00"]
        assert any((user == np.float32(0.7)).any() for user in mine) == marked
    assert half == ["coverage"] and stats["turns lost: coverage"] == 1


@pytest.mark.parametrize(("why", "counted"), [("alignment", 1), ("characters", 1), ("silent", 0), (None, 1)])
def test_short_agent_turns_lost_inside_a_record_are_counted_unless_silent(monkeypatch, why, counted):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the agent's short turn at 10 s, behind a short turn of the user, is lost; the one at 15 s is lost too but meets
    # the user's turn (and starts long before its end: it answers nothing)
    by = {0: [(2.0, 4.6), (10.0, 10.6), (15.0, 15.5), (20.5, 23.0)], 1: [(6.5, 7.5), (11.5, 20.0), (23.5, 30.0)]}
    heard_ = {(0, turn): why if turn[1] - turn[0] < 1 else PLACED for turn in by[0]}
    heard_ = {key: one for key, one in heard_.items() if one} | {(1, turn): "alignment" for turn in by[1]}
    records, stats = run(by, heard_)  # None: never heard; 1's turns are heard and not placed
    assert len(records) == 1 and stats["short turns lost in records"] == counted
    assert stats["turns not heard in stretches"] == 2 * (why is None)


def test_echo_rows_of_a_pair_under_the_share_are_in_no_record(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # 0 and 1 take turns every 6 s. At 33 s 0's track holds 1's turn, at 74.4 s 1's track 0's second row of a turn.
    rows = {0: [(6.0 * k + 0.5, 6.0 * k + 2.0) for k in range(20) if k != 12], 1: []}
    rows[1] = [(6.0 * k + 3.0, 6.0 * k + 4.6) for k in range(20) if k != 12]
    rows[0] += [(33.05, 34.5), (72.5, 74.0), (74.4, 75.8)]
    rows[1] += [(74.45, 75.8)]
    cuts = [[33.0, 34.6], [33.05, 34.5], [74.4, 75.8], [74.45, 75.8]]  # as `basis.read` gives them
    by = {who: basis.turns(found) for who, found in rows.items()}
    tracks_ = {who: np.full(130 * RATE, 0.1, "float32") for who in by}
    for track in tracks_.values():  # both tracks at the echo rows, a frame inside them
        track[int(33.1 * RATE) : int(34.4 * RATE)] = track[int(74.5 * RATE) : int(75.7 * RATE)] = 0.7
    # 0's turn at 72.5 s: a token every 0.25 s, groups that start 0.95 s to 2.95 s into its clip, so that 1's echo row
    # at 74.45 s would cut it
    onsets = [0.2 + 0.25 * k for k in range(13)]
    timing = TokenTiming(onsets, [3, 6, 9, 11], [1, 2, 4, 5, 7, 8, 10, 12], [], 1.0)
    ids = list(range(1000, 1013))
    built = build_stream(Utterance("agent", "あ" * 13, "ア" * 13, ids, "statement", "bs"), timing, SPEC, {})
    heard_ = {(who, turn): PLACED for who in by for turn in by[who]}
    heard_[0, (72.5, 75.8)] = {"built": built, "onsets": onsets, "end": 3.5}
    assert (0, (33.05, 34.5)) in cloud.asked(by, 130.0, set(), set(), [])
    assert (0, (33.05, 34.5)) not in cloud.asked(by, 130.0, set(), set(), cuts)
    for given, marked in (([], True), (cuts, False)):
        records, _ = cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), given)
        users = [np.frombuffer(one["audio"], "float32") for one in records]
        assert {"bs-00", "bs-01"} == {one["meta"].agent_voice for one in records}
        assert any((user == np.float32(0.7)).any() for user in users) == marked
        assert any(event["type"] == "barge_in" for one in records for event in one["meta"].events) == marked


def test_two_speakers_whose_tracks_echo_are_never_agent_and_user_of_one_record(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    assert (0, 1) in cloud.pairs(by, set(), set())
    assert not {(0, 1), (1, 0)} & set(cloud.pairs(by, set(), {frozenset((0, 1))}))
    assert cloud.asked(by, 100.0, set(), set(), []) and not cloud.asked(by, 100.0, set(), {frozenset((0, 1))}, [])
    tracks_ = tracks()
    records, _ = cloud.convert(
        12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {}, set(), {frozenset((0, 1))}, []
    )
    assert not [one for one in records if {one["meta"].agent_voice, one["meta"].user_voice} == {"bs-00", "bs-01"}]


def script_module():
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install
    return importlib.import_module("basis")  # scripts/basis.py


def test_the_builder_reads_the_echo_pairs_and_the_cuts_of_a_turns_file_of_the_piece_s_tracks(tmp_path, monkeypatch):
    script = script_module()
    found = {"segments": [[3, 1.0, 2.0], [5, 2.5, 3.0], [3, 3.5, 4.0]], "echo": [[3, 5, 0.2], [5, 3, 0.0]]}
    found |= {"cuts": [[2.5, 3.0]]}
    entry = {"folder": "f", "held": False, "tracks": {"3": "a.flac", "5": "b.flac"}}
    (tmp_path / "turns").mkdir()
    monkeypatch.setattr(script, "BASE", str(tmp_path))
    monkeypatch.setattr(script, "index", lambda: {"conversations": {"7": entry}})
    monkeypatch.setattr(script, "read_track", lambda path: Path(path).name)
    for tracks_ in ({"3": "a.flac", "9": "b.flac"}, None):  # a file of other tracks, or of before `tracks`
        (tmp_path / "turns" / "7.json").write_text(json.dumps(found | {"tracks": tracks_}), encoding="utf-8")
        with pytest.raises(ValueError, match="run `turns` again"):
            script.conversation(7)
    (tmp_path / "turns" / "7.json").write_text(json.dumps(found | {"tracks": entry["tracks"]}), encoding="utf-8")
    tracks_, by, apart, cuts = script.conversation(7)
    assert tracks_ == {3: "a.flac", 5: "b.flac"} and by == {3: [(1.0, 2.0), (3.5, 4.0)], 5: [(2.5, 3.0)]}
    assert apart == {frozenset((3, 5))} and cuts == [[2.5, 3.0]]


def test_the_jobs_pass_the_echo_cuts_the_echo_pairs_and_the_held_speakers(tmp_path, monkeypatch):
    script = script_module()
    entry = {"folder": "f", "held": False, "tracks": {"3": "a.flac", "5": "b.flac"}}
    held_out = {"folder": "g", "held": True, "tracks": {"4": "c.flac"}}
    monkeypatch.setattr(script, "BASE", str(tmp_path))
    monkeypatch.setattr(script, "index", lambda: {"conversations": {"7": entry, "8": held_out}})
    monkeypatch.setattr(script, "data", SimpleNamespace(commit=lambda: None))
    one = ({3: np.zeros(RATE, "float32"), 5: np.zeros(RATE, "float32")}, {3: [], 5: []}, {"apart"}, [[2.5, 3.0]])
    monkeypatch.setattr(script, "conversation", lambda number: one)
    calls = {}

    def asked(by, total, banned, apart, cuts):
        calls["asked"] = (banned, apart, cuts)
        return []

    def convert(number, tracks, by, heard, codes, pack, spec, tokens, gen, banned, apart, cuts):
        calls["convert"] = (banned, apart, cuts)
        return [], {}

    monkeypatch.setattr(script.work, "asked", asked)
    monkeypatch.setattr(script.work, "convert", convert)
    script.clips_job.local("r", [7])
    (tmp_path / "work" / "r" / "placed.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(script.tts_bakeoff, "verify", lambda lock, repos: None)
    monkeypatch.setattr(script.volume, "snapshot", lambda repo: tmp_path)
    mimi = SimpleNamespace(set_num_codebooks=lambda n: None)
    loaders = SimpleNamespace(get_mimi=lambda *a, **k: mimi)
    monkeypatch.setitem(sys.modules, "moshi.models", SimpleNamespace(loaders=loaders))
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: {})
    sealed = {"basis": ["bs-04"], "qwen3_tts": {}, "open_jtalk": "no"}
    monkeypatch.setattr(script.heldout, "load", lambda path=None: sealed)
    monkeypatch.setattr(script, "write_shard", lambda records, path, tone: None)
    monkeypatch.setattr(script.encode, "encode_many", lambda mimi, waves, device: [np.zeros((1, 8))] * 2)
    script.build_job.local("r", [7])
    assert calls["asked"] == calls["convert"] == ({4}, {"apart"}, [[2.5, 3.0]])


def test_convert_builds_a_piece_named_twice_once_and_gives_hearing_its_whole_time(monkeypatch):
    script, calls, clock = script_module(), {}, [1000.0]

    class Job:  # in the place of a cloud function
        def __init__(self, name):
            self.name = name

        def with_options(self, timeout):
            return self

        def remote(self, *arguments):
            calls[self.name] = arguments
            clock[0] += 600.0 * (self.name == "clips")  # the clips take 10 minutes
            return {}

    for name in ("clips", "hear", "place", "build"):
        monkeypatch.setattr(script, f"{name}_job", Job(name))
    monkeypatch.setattr(script.time, "time", lambda: clock[0])
    script.convert.info.raw_f(numbers="3,1,3", minutes=5)
    assert calls["clips"][1] == calls["build"][1] == [1, 3] and calls["hear"][1] == 1600.0 + 300


def test_hearing_saves_what_it_heard_at_the_deadline(tmp_path, monkeypatch):
    script, checks = script_module(), []
    monkeypatch.setitem(sys.modules, "soxr", SimpleNamespace(resample=lambda wave, rate, to: wave))
    (tmp_path / "work" / "r").mkdir(parents=True)
    np.savez(tmp_path / "work" / "r" / "clips.npz", **{f"1:0:{k}.0:{k}.5": np.zeros(100 + k) for k in range(50)})
    monkeypatch.setattr(script, "BASE", str(tmp_path))
    monkeypatch.setattr(script, "data", SimpleNamespace(commit=lambda: None))
    japanese = script.japanese
    monkeypatch.setattr(japanese, "verify", lambda lock, weights: None)
    monkeypatch.setattr(japanese, "load", lambda stand_in: (None, None, None))
    monkeypatch.setattr(japanese, "features", lambda thinker, extractor, waves: ([1] * len(waves), None))
    monkeypatch.setattr(japanese, "asr_prompt", lambda count: count)
    monkeypatch.setattr(  # every second clip's transcript ends
        japanese, "generate", lambda *_, **__: [[1000, japanese.END][: 1 + k % 2] for k in range(len(_[2]))]
    )

    def check(deadline):  # the deadline passes after two batches (8 and 32 clips)
        checks.append(deadline)
        if len(checks) > 2:
            raise TimeoutError

    monkeypatch.setattr(script.volume, "check_deadline", check)
    found = script.hear_job.local("r", 99.0)
    ids = json.loads((tmp_path / "work" / "r" / "ids.json").read_text(encoding="utf-8"))
    assert (found["clips"], found["left"], found["unended"], len(ids)) == (40, 10, 20, 40)
    assert {"1:0:49.0:49.5", "1:0:10.0:10.5"} <= set(ids) and "1:0:0.0:0.5" not in ids  # the longest first


def test_a_long_agent_turn_that_starts_shortly_before_the_user_ends_is_kept(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    by = {0: [(2.0, 4.6), (9.5, 12.0)], 1: [(4.8, 10.0), (12.5, 20.0)]}  # 0.5 s before the user's end: latching
    tracks_ = {who: np.full(30 * RATE, 0.1, "float32") for who in by}
    records, stats = cloud.convert(
        3, tracks_, by, {(0, t): PLACED for t in by[0]}, codes, pack, SPEC, TOKENS, {}, set(), set(), []
    )
    assert len(records) == 1 and not [name for name in stats if name.startswith("records refused")]
    assert [e["type"] for e in records[0]["meta"].events].count("agent_turn") == 2
