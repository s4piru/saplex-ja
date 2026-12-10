"""Dialogues of one voice out of J-CHAT: turns where the floor passes, the draw of a voice, acknowledgements."""

import pytest
from test_user_side_rules import speech

from saplex.datagen import user_side

LENGTHS = (1.5, 12.0)
# A says a sentence with a pause of 1 s behind えっと, then, after 0.5 s of silence, a second one.
WORDS = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("えっと", 0.6, 0.9), ("雨", 1.9, 2.2), ("です", 2.2, 2.5)]
WORDS += [("次", 3.0, 3.4), ("も", 3.4, 3.6), ("雨", 3.6, 4.0), ("です", 4.0, 4.4), ("よ", 4.4, 4.6)]
TEXT = "今日はえっと、雨です。次も雨ですよ。"
LOUD = user_side.loudness(speech([(0.0, 0.9), (1.9, 2.5), (3.0, 4.6)], 5.0), 1000)


def test_a_pause_behind_a_filler_stays_inside_and_a_silence_behind_a_complete_sentence_splits():
    assert user_side.floor_turns(WORDS, LOUD, ["A"] * 10, TEXT, LENGTHS) == [(0, 4), (5, 9)]
    # A silence longer than a pause behind the filler breaks the run, and the first part ends nothing.
    late = [*WORDS[:3], *((w, a + 2.0, b + 2.0) for w, a, b in WORDS[3:])]
    loud = user_side.loudness(speech([(0.0, 0.9), (3.9, 4.5), (5.0, 6.6)], 7.0), 1000)
    assert user_side.floor_turns(late, loud, ["A"] * 10, TEXT, LENGTHS) == [(5, 9)]
    # A gap that is not quiet (someone the recognizer did not write down) breaks it too.
    noisy = user_side.loudness(speech([(0.0, 2.5), (3.0, 4.6)], 5.0), 1000)
    assert user_side.floor_turns(WORDS, noisy, ["A"] * 10, TEXT, LENGTHS) == [(5, 9)]


def test_a_voice_change_ends_a_turn_even_on_a_particle_and_a_window_end_on_one_is_no_end():
    words = [("駅", 0.0, 0.4), ("まで", 0.4, 0.8), ("歩い", 0.8, 1.3), ("て", 1.3, 1.6), ("そう", 1.7, 2.0)]
    words += [("なんだ", 2.0, 2.4)]
    loud = user_side.loudness(speech([(0.0, 2.4)], 3.0), 1000)
    text = "駅まで歩いて、そうなんだ。"
    assert user_side.floor_turns(words, loud, [*"AAAA", "B", "B"], text, LENGTHS) == [(0, 3)]
    assert user_side.floor_turns(words, loud, ["A"] * 6, text, LENGTHS) == [(0, 5)]
    assert user_side.floor_turns(words[:4], loud, ["A"] * 4, "駅まで歩いて", LENGTHS) == []  # the speaker may go on


def test_an_overlapped_or_unattributed_word_breaks_the_run():
    assert user_side.floor_turns(WORDS, LOUD, ["A", None, *["A"] * 8], TEXT, LENGTHS) == [(2, 4), (5, 9)]
    # Before a word of no one voice a run ends only on a complete sentence; the one behind it is too short here.
    assert user_side.floor_turns(WORDS, LOUD, [*["A"] * 5, None, *["A"] * 4], TEXT, LENGTHS) == [(0, 4)]
    assert user_side.floor_turns(WORDS, LOUD, [None] * 10, TEXT, LENGTHS) == []


def test_a_turn_has_its_length_of_speech():
    assert user_side.floor_turns(WORDS, LOUD, ["A"] * 10, TEXT, (1.5, 2.0)) == [(5, 9)]
    assert user_side.floor_turns(WORDS, LOUD, ["A"] * 10, TEXT, (2.0, 12.0)) == [(0, 4)]


def test_a_turn_says_the_corpus_text_of_its_words_with_the_marks_behind_them():
    assert user_side.excerpt(WORDS, TEXT, 0, 4) == "今日はえっと、雨です。"
    assert user_side.excerpt(WORDS, TEXT, 5, 9) == "次も雨ですよ。"
    assert user_side.excerpt([("雨", 0.0, 0.2), ("晴れ", 0.3, 0.5)], "雨。", 0, 1) == "雨晴れ"  # not in the text


def test_the_voice_of_a_word_is_the_one_diarizer_turn_that_holds_its_middle():
    turns = [(10.0, 12.0, "A"), (11.5, 14.0, "B")]
    words = [("あ", 0.0, 0.4), ("い", 1.4, 1.8), ("う", 1.8, 2.4), ("え", 2.5, 3.0), ("お", 5.0, 6.0)]
    assert user_side.speakers_of(words, turns, 10.0) == ["A", None, "B", "B", None]  # う starts in A's turn


def by_cut(count, turns=(3, 8)):
    """`count` dialogues, each with a voice x of `turns[0]` turns and a voice y of `turns[1]`."""
    return {f"c{n}": {f"c{n}-x": list(range(turns[0])), f"c{n}-y": list(range(turns[1]))} for n in range(count)}


def test_taken_draws_one_voice_of_a_dialogue_its_first_turns_until_the_show_is_full(monkeypatch):
    made = user_side.taken(by_cut(10), 0, (3, 6))
    assert sorted(cut for cut, _, _ in made) == sorted(by_cut(10))  # 60 turns at most: the show has room for all
    assert all(voice.startswith(cut) and len(turns) in (3, 6) for cut, voice, turns in made)
    assert [turns for _, voice, turns in made if voice.endswith("y")][0] == list(range(6))  # in time order
    assert made == user_side.taken(by_cut(10), 0, (3, 6)) != user_side.taken(by_cut(10), 1, (3, 6))
    few = user_side.taken(by_cut(10), 0, (3, 6), room=7)
    assert sum(len(turns) for *_, turns in few) >= 7 and sum(len(turns) for *_, turns in few[:-1]) < 7
    assert user_side.taken(by_cut(4, (2, 2)), 0, (3, 6)) == []  # no voice with three turns
    monkeypatch.setattr(user_side, "OWNED", 1.0)
    owned = {f"c{n}-x" for n in range(10)}
    assert {voice for _, voice, _ in user_side.taken(by_cut(10), 0, (3, 6), owned)} == owned
    monkeypatch.setattr(user_side, "OWNED", 0.0)
    assert {voice for _, voice, _ in user_side.taken(by_cut(10), 0, (3, 6), owned)} != owned


ITEMS = ["うん", "そうですね", "ほんと", "たしかに", "ああ"]


def acknowledged(said, voices=("B", "B", "A", "B")):
    """`acknowledgements` of `said` behind a sentence of B (to 1.0 s), with B going on 0.5 s behind it."""
    end = said[-1][2]
    words = [("雨", 0.0, 0.5), ("です", 0.5, 1.0), *said, ("それ", end + 0.5, end + 0.9)]
    loud = user_side.loudness(speech([(0.0, 1.0), (said[0][1], end), (end + 0.5, end + 0.9)], end + 1.4), 1000)
    return user_side.acknowledgements(words, loud, [*voices[:2], *[voices[2]] * len(said), voices[3]], ITEMS)


def test_an_acknowledgement_opens_its_voices_turn_between_quiet_and_is_an_item_of_the_bank():
    assert acknowledged([("うん", 1.3, 1.5)]) == [(2, 2, "うん")]
    assert acknowledged([("確か", 1.3, 1.6), ("に", 1.6, 1.8)]) == [(2, 3, "たしかに")]
    assert acknowledged([("そう", 1.3, 1.5), ("です", 1.5, 1.7), ("ね", 1.7, 1.8)]) == [(2, 4, "そうですね")]
    assert acknowledged([("本当", 1.3, 1.6), ("に", 1.6, 1.8)]) == []  # 本当に is no ほんと
    assert acknowledged([("ああ", 1.3, 1.5), ("いう", 1.5, 1.7)]) == [] and acknowledged([("ああいう", 1.3, 1.7)]) == []


@pytest.mark.parametrize(
    ("said", "voices"),
    [
        ([("うん", 1.1, 1.3)], ("B", "B", "A", "B")),  # 0.1 s after the other voice: no quiet before it
        ([("うん", 1.3, 1.5)], ("A", "A", "A", "B")),  # inside its own turn, not behind another voice
        ([("うん", 1.3, 1.5)], ("B", None, "A", "B")),  # behind a word of no one voice
        ([("うん", 1.3, 1.5)], ("B", "B", None, "B")),  # of no one voice itself
        ([("うん", 1.3, 2.7)], ("B", "B", "A", "B")),  # longer than NOD
    ],
)
def test_a_word_without_quiet_before_it_or_not_opening_a_turn_is_no_acknowledgement(said, voices):
    assert acknowledged(said, voices) == []


def test_an_acknowledgement_needs_quiet_behind_it_up_to_the_next_word():
    words = [("雨", 0.0, 0.5), ("です", 0.5, 1.0), ("うん", 1.3, 1.5), ("それ", 1.6, 2.0), ("で", 2.0, 2.2)]
    loud = user_side.loudness(speech([(0.0, 1.0), (1.3, 2.2)], 2.7), 1000)
    assert user_side.acknowledgements(words, loud, ["B", "B", "A", "A", "A"], ITEMS) == []
    assert user_side.acknowledgements(words[:3], loud, ["B", "B", "A"], ITEMS) == []  # nothing known behind it
