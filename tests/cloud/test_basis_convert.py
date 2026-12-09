import numpy as np
import pytest

from saplex.cloud import basis as cloud
from saplex.datagen import basis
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


def spell(ids):
    return "あ" * len(ids)


def heard(tracks, by):
    keys = cloud.asked(by, len(next(iter(tracks.values()))) / RATE)
    clips = [tracks[who][slice(*basis.clip_range(turn))] for who, turn in keys]
    return dict(zip(keys, cloud.place(spell, words, hear(clips), clips, SPEC, TOKENS), strict=True))


def tracks(seconds=100):
    rng = np.random.default_rng(1)
    return {who: rng.normal(0, 0.1, seconds * RATE).astype("float32") for who in BY}


def test_the_held_out_conversations_are_refused_before_any_work():
    with pytest.raises(ValueError, match="held out"):
        cloud.convert(11, {}, {}, {}, codes, SPEC, TOKENS, {})


def test_a_conversation_gives_records_that_pass_the_grammar_checker(monkeypatch):
    monkeypatch.setattr(cloud, "SPEECH", 5.0)  # the made-up speakers talk for 10 s
    by = {who: basis.turns(rows) for who, rows in BY.items()}
    tracks_ = tracks()
    records, stats = cloud.convert(12, tracks_, by, heard(tracks_, by), codes, SPEC, TOKENS, {"source": "test"})
    assert records and stats["agent turns heard"] > 0 and stats["seconds in records"] > 0
    names = {one["meta"].id for one in records}
    assert all(name.startswith("bs-012-") for name in names) and len(names) == len(records)
    assert {one["meta"].rights_id for one in records} == {basis.RIGHTS}
    assert {one["meta"].split for one in records} == {"train"}
    assert all(one["meta"].agent_voice != one["meta"].user_voice for one in records)
    events = [event for one in records for event in one["meta"].events]
    assert not [name for name in stats if name.startswith("records refused")]  # every record passed the checker
    assert any(event["type"] == "agent_backchannel" for event in events)
    assert all(0 < event["weight"] <= 1 for event in events if "weight" in event)
    # the stretch around the third speaker is not used, as the user's turn 41-44 s overlaps it
    assert stats["seconds: three speakers or an overlap"] > 0
