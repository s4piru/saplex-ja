import dataclasses

import pytest

from saplex.datagen.schema import TokenTiming, Utterance
from saplex.datagen.streams import LEAD, Rejection, build_stream, classes
from saplex.stream import IGNORE, Spec, replay

SPEC = Spec.from_first_id()
REPLY = Utterance(
    "agent", "一人で東京に行く。", "ヒトリデトーキョーニイク", [11, 12, 13, 14, 15, 16, 17], "statement", "a000"
)
# 一人 | で | 東 | 京 | に | 行く | 。: 東京 is one piece, 行く comes after 0.7 s of silence.
TIMING = TokenTiming([0.16, 0.56, 0.72, 0.72, 1.2, 2.08, 2.4], [2, 5], [1, 4], [5], 1.0)


def test_build_stream_places_every_token_before_its_sound_and_names_the_class_of_every_frame():
    label, fed, cls, stats = build_stream(REPLY, TIMING, SPEC, {})
    pause, pad, quiet = SPEC.pause, SPEC.pad, IGNORE
    turn = [SPEC.se, quiet, 11, 12, pause[4], quiet, quiet, quiet, quiet, 13, 14, 15, SPEC.ss]
    assert label == [*turn, *[pad] * 11, SPEC.se, quiet, 16, 17, SPEC.ss]  # the silence as an SS ... SE event
    assert fed[:9] == [SPEC.se, SPEC.epad, 11, 12, pad, pad, pad, pad, SPEC.epad] and fed[9:] == label[9:-4] + [
        SPEC.epad,
        16,
        17,
        SPEC.ss,
    ]
    assert cls == [5, 0, 2, 2, 3, 0, 0, 0, 0, 2, 2, 2, 4, *[1] * 11, 5, 0, 2, 2, 4] == classes(label, SPEC)
    assert not replay([IGNORE, *label], [SPEC.ss, *fed], SPEC)  # behind the first frame of a timeline
    # The clip starts 3 frames after the SE: its first sound, 2 frames later, is LEAD after the first token.
    # 京 has the onset of 東 and is fed right behind it: not late. で, に and 。 are early.
    assert stats == {"clip": 3, "starts": [0, 2, 5], "offset": [0, -4, 0, 0, -4, 0, -3]} and LEAD == 3


def test_a_token_just_after_the_token_before_it_is_late_or_loses_its_group():
    near = dataclasses.replace(TIMING, onset_s=[0.16, 0.56, 0.72, 0.73, 1.2, 2.08, 2.4])
    stats = build_stream(REPLY, near, SPEC, {})[3]
    assert stats["starts"] == [0, 5] and stats["offset"][:4] == [0, -4, -5, -4]  # the boundary before 東 is dropped
    assert build_stream(REPLY, near, SPEC, {"w_drop": 20.0})[3]["offset"][:4] == [0, -4, 0, 1]


def test_rejections_carry_their_reason():
    assert build_stream(REPLY, dataclasses.replace(TIMING, confidence=0.8), SPEC, {}) == Rejection(
        "alignment confidence"
    )
    assert not isinstance(
        build_stream(REPLY, dataclasses.replace(TIMING, confidence=0.8), SPEC, {"confidence": 0.5}), Rejection
    )
    fast = TokenTiming([0.5, 0.501, 0.502, 0.503, 0.504, 0.505, 0.506], [], [], [], 1.0)
    assert build_stream(REPLY, fast, SPEC, {}) == Rejection("token lag")
    assert build_stream(REPLY, fast, SPEC, {"lag_tok": 6})[3]["offset"] == [0, 1, 2, 3, 4, 5, 6]
    nothing = dataclasses.replace(REPLY, token_ids=[])
    assert build_stream(nothing, TokenTiming([], [], [], [], 0.0), SPEC, {"confidence": 0.0}) == Rejection("empty")
    with pytest.raises(ValueError, match="3 onsets for the 7 tokens"):
        build_stream(REPLY, TokenTiming([0.0, 0.1, 0.2], [], [], [], 1.0), SPEC, {})
