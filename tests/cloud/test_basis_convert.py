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


@pytest.mark.parametrize(
    ("answer", "frames"),
    [
        ((12.3, 13.0), [134, 213]),  # behind the end of the user's turn: the first record ends at its earliest SE
        ((11.8, 12.5), [214]),  # over it: that user turn is left out too, as for a lost long turn
    ],
)
@pytest.mark.parametrize("why", ["alignment", "unended", None])  # None: never heard
def test_a_short_answer_to_a_long_user_turn_that_is_not_placed_ends_the_stretch(monkeypatch, answer, frames, why):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    by = {0: [(2.0, 4.6), answer, (20.5, 23.0)], 1: [(5.0, 12.0), (14.0, 20.0), (23.5, 30.0)]}
    heard_ = {(0, turn): PLACED for turn in by[0] if turn != answer} | ({(0, answer): why} if why else {})
    records, stats = run(by, heard_ | {(1, turn): "alignment" for turn in by[1]})  # 1's turns: heard, not placed
    starts = [f0 for f0, _ in basis.windows(by, 0, 1, 90.0, cuts=[answer])[0]]
    se = basis.clip_range(answer)[0] // SAMPLES - LEAD - 2  # the earliest that its SE can be
    assert [one["meta"].frames for one in records] == frames  # no record of the agent 1: its turns are lost
    assert all(not f0 <= se < f0 + one["meta"].frames for f0, one in zip(starts, records, strict=True))
    assert stats["short turns lost in records"] == 0 and stats["turns not heard in stretches"] == (why is None)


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
    heard_ = {(who, turn): PLACED for who in by for turn in by[who]}
    assert (0, (33.05, 34.5)) in cloud.asked(by, 130.0, set(), set(), [])
    assert (0, (33.05, 34.5)) not in cloud.asked(by, 130.0, set(), set(), cuts)
    for given, marked in (([], True), (cuts, False)):
        records, _ = cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), given)
        users = [np.frombuffer(one["audio"], "float32") for one in records]
        assert {"bs-00", "bs-01"} == {one["meta"].agent_voice for one in records}
        assert any((user == np.float32(0.7)).any() for user in users) == marked
    assert not [event for one in records for event in one["meta"].events if event["type"] == "barge_in"]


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
