import importlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from saplex.cloud import basis as cloud
from saplex.datagen import basis
from saplex.datagen.schema import TokenTiming, Utterance
from saplex.datagen.streams import build_stream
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
    return dict(zip(keys, cloud.place(spell, timed, hear(clips), clips, SPEC, TOKENS), strict=True))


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


def test_a_turn_whose_transcript_misses_part_of_its_speech_is_not_placed(monkeypatch):
    clips = [np.full(3 * RATE, 0.1, "float32")] * 5

    def timed(clips, texts):  # the turn is 0.2-2.8 s of its clip: in full, to 0.9 s before its end, its first half,
        spans = [[(0.2, 2.8)], [(0.2, 1.9)], [(0.2, 1.5)], [(1.4, 2.8)], []]  # from 1.2 s after its start, nothing
        return [[(text, *span) for span in one] for text, one in zip(texts, spans, strict=True)]

    found = cloud.place(spell, timed, hear(clips), clips, SPEC, TOKENS)
    assert [one if isinstance(one, str) else "placed" for one in found] == ["placed"] * 2 + ["coverage"] * 3
    # in a conversation, such a long turn is lost and ends the stretch: its time is in no record of its agent
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by, tracks_, turn = {who: basis.turns(rows) for who, rows in BY.items()}, tracks(), (15.0, 18.0)
    tracks_[1][int(15.4 * RATE) : int(17.6 * RATE)] = 0.7  # the user's track at that time
    clip = [tracks_[0][slice(*basis.clip_range(turn))]]
    half = cloud.place(spell, lambda clips, texts: [[(texts[0], 0.2, 1.8)]], hear(clip), clip, SPEC, TOKENS)
    for one, marked in ((None, True), (half[0], False)):
        heard_ = heard(tracks_, by) | ({(0, turn): one} if one else {})
        records, stats = cloud.convert(12, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set(), [])
        mine = [np.frombuffer(r["audio"], "float32") for r in records if r["meta"].agent_voice == "bs-00"]
        assert any((user == np.float32(0.7)).any() for user in mine) == marked
    assert half == ["coverage"] and stats["turns lost: coverage"] == 1


@pytest.mark.parametrize(("why", "counted"), [("alignment", 1), ("characters", 1), ("silent", 0)])
def test_short_agent_turns_lost_inside_a_record_are_counted_unless_silent(monkeypatch, why, counted):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    # the agent's short turn at 10 s is lost; the one at 15 s is lost too but meets the user's turn
    by = {0: [(2.0, 4.6), (10.0, 10.6), (15.0, 15.5), (20.5, 23.0)], 1: [(6.5, 9.5), (11.5, 20.0), (23.5, 30.0)]}
    heard_ = {(0, turn): why if turn[1] - turn[0] < 1 else PLACED for turn in by[0]}
    records, stats = run(by, heard_)
    assert len(records) == 1 and stats["short turns lost in records"] == counted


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


def test_the_builder_reads_the_echo_pairs_and_the_cuts_of_a_turns_file(tmp_path, monkeypatch):
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install
    script = importlib.import_module("basis")  # scripts/basis.py
    found = {"segments": [[3, 1.0, 2.0], [5, 2.5, 3.0], [3, 3.5, 4.0]], "echo": [[3, 5, 0.2], [5, 3, 0.0]]}
    (tmp_path / "turns").mkdir()
    (tmp_path / "turns" / "7.json").write_text(json.dumps(found | {"cuts": [[2.5, 3.0]]}), encoding="utf-8")
    entry = {"folder": "f", "held": False, "tracks": {"3": "a.flac", "5": "b.flac"}}
    monkeypatch.setattr(script, "BASE", str(tmp_path))
    monkeypatch.setattr(script, "index", lambda: {"conversations": {"7": entry}})
    monkeypatch.setattr(script, "read_track", lambda path: Path(path).name)
    tracks_, by, apart, cuts = script.conversation(7)
    assert tracks_ == {3: "a.flac", 5: "b.flac"} and by == {3: [(1.0, 2.0), (3.5, 4.0)], 5: [(2.5, 3.0)]}
    assert apart == {frozenset((3, 5))} and cuts == [[2.5, 3.0]]


def test_a_long_agent_turn_that_starts_shortly_before_the_user_ends_is_kept(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    by = {0: [(2.0, 4.6), (9.5, 12.0)], 1: [(4.8, 10.0), (12.5, 20.0)]}  # 0.5 s before the user's end: latching
    tracks_ = {who: np.full(30 * RATE, 0.1, "float32") for who in by}
    records, stats = cloud.convert(
        3, tracks_, by, {(0, t): PLACED for t in by[0]}, codes, pack, SPEC, TOKENS, {}, set(), set(), []
    )
    assert len(records) == 1 and not [name for name in stats if name.startswith("records refused")]
    assert [e["type"] for e in records[0]["meta"].events].count("agent_turn") == 2
