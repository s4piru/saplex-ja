import re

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


def heard(tracks, by):
    keys = cloud.asked(by, len(next(iter(tracks.values()))) / RATE, set(), set())
    clips = [tracks[who][slice(*basis.clip_range(turn))] for who, turn in keys]
    return dict(zip(keys, cloud.place(spell, words, hear(clips), clips, SPEC, TOKENS), strict=True))


def tracks(seconds=100):
    rng = np.random.default_rng(1)
    return {who: rng.normal(0, 0.1, seconds * RATE).astype("float32") for who in BY}


def test_a_held_out_speaker_is_never_the_agent_or_the_user(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    tracks_ = tracks()
    assert all(who != 1 for who, _ in cloud.asked(by, 100.0, {1}, set()))
    voices, held = [], []
    for banned in ({1}, set()):
        records, stats = cloud.convert(
            12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {}, banned, set()
        )
        voices.append({voice for one in records for voice in (one["meta"].agent_voice, one["meta"].user_voice)})
        held.append(stats["speakers held out"])
    assert held == [1, 0] and "bs-01" not in voices[0] and "bs-01" in voices[1]


def test_tracks_of_different_length_are_refused():
    tracks_ = tracks()
    tracks_[1] = tracks_[1][: 50 * RATE]
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    with pytest.raises(ValueError, match="length"):
        cloud.convert(12, tracks_, by, {}, codes, pack, SPEC, TOKENS, {}, set(), set())


def test_a_conversation_gives_records_that_pass_the_grammar_checker(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)  # the made-up speakers talk for 10 s
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    tracks_ = tracks()
    records, stats = cloud.convert(
        12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {"source": "test"}, set(), set()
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
    ],
)
def test_a_record_that_would_lose_a_long_agent_turn_is_refused(monkeypatch, by, why):
    monkeypatch.setattr(cloud, "SPEECH", 1.0)
    tracks_ = {who: np.full(70 * RATE, 0.1, "float32") for who in by}
    heard_ = {(0, turn): PLACED for turn in by[0]}
    records, stats = cloud.convert(3, tracks_, by, heard_, codes, pack, SPEC, TOKENS, {}, set(), set())
    assert records == [] and stats == stats | {f"records refused: long turn {why}": 1}


def test_two_speakers_whose_tracks_echo_are_never_agent_and_user_of_one_record(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    assert (0, 1) in cloud.pairs(by, set(), set())
    assert not {(0, 1), (1, 0)} & set(cloud.pairs(by, set(), {frozenset((0, 1))}))
    tracks_ = tracks()
    records, _ = cloud.convert(
        12, tracks_, by, heard(tracks_, by), codes, pack, SPEC, TOKENS, {}, set(), {frozenset((0, 1))}
    )
    assert not [one for one in records if {one["meta"].agent_voice, one["meta"].user_voice} == {"bs-00", "bs-01"}]
