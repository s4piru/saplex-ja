"""Tests of the key of the leak sweep, `saplex.datagen.user_side.matched`: a recording that an evaluation keeps is
known by its label, its text and the seconds of its speech."""

from saplex.datagen import user_side

HELD = [("cv-1", "明日は晴れです。", 2.40)]


def test_a_recording_fetched_again_matches_by_label_text_and_length():
    clips = [("cv-1", "明日は晴れです。", 2.48), ("cv-1", "明日は晴れです。", 2.70), ("cv-2", "明日は晴れです。", 2.40)]
    assert user_side.matched(clips, HELD) == [0]  # 0.08 s apart; 0.3 s apart or another speaker's reading is not


def test_a_held_clip_without_a_label_matches_by_text_and_length():
    clips = [
        ("cv-7", "明日は晴れです。", 2.35),
        ("jc-0123456789", "明日は晴れです。", 2.6),
        ("cv-8", "明日は雨です。", 2.4),
    ]
    assert user_side.matched(clips, [(None, "明日は晴れです。", 2.40)]) == [0]


def test_a_held_length_of_a_file_is_a_range_from_its_length_less_both_margins_to_its_whole_length():
    clips = [(f"cv-{k}", "雪です。", seconds) for k, seconds in enumerate((2.25, 2.5, 2.6, 2.15, 2.65))]
    assert user_side.matched(clips, [(None, "雪です。", (2.32, 2.52))]) == [0, 1, 2]  # 2.5: its sound to its ends


def test_a_held_voice_matches_every_clip_of_it_and_a_clip_without_text_no_text():
    clips = [("u183", "何でも。", 1.0), ("u183", None, 3.0), ("cv-1", None, 2.40), ("u001", "明日は晴れです。", 9.0)]
    assert user_side.matched(clips, [("u183", None, None), *HELD]) == [0, 1]


def test_texts_are_one_without_their_punctuation_and_width():
    clips = [("cv-1", "明日は晴れです", 2.4), ("cv-1", "明日は、晴れです！", 2.4), ("cv-1", "ＡＢＣです。", 1.0)]
    assert user_side.matched(clips, [*HELD, ("cv-1", "ABCです", 1.05)]) == [0, 1, 2]


def test_left_out_is_written_by_a_sweep_and_says_why():
    import json

    written = json.loads(user_side.LEFT_OUT.read_text(encoding="utf-8"))
    assert written and all(one["records"] == sorted(set(one["records"])) for one in written.values())
    assert all(one["why"].startswith("clean M7-C8/") for one in written.values())  # `clean` alone writes it
