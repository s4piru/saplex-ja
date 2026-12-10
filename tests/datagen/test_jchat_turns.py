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
LATER = [(w, a + 0.3, b + 0.3) for w, a, b in WORDS[5:]]  # the second sentence 0.8 s behind the first
QUIET = user_side.loudness(speech([(0.0, 0.9), (1.9, 2.5), (3.3, 4.9)], 5.3), 1000)


def test_a_turn_ends_at_a_sentence_its_speaker_is_proven_to_have_ended():
    # The next sentence 0.5 s behind: one turn, whose end the manifest proves at the window's last word, or none.
    assert user_side.floor_turns(WORDS, LOUD, ["A"] * 10, TEXT, LENGTHS, closed=True) == [(0, 9, "manifest")]
    assert user_side.floor_turns(WORDS, LOUD, ["A"] * 10, TEXT, LENGTHS) == []
    # 0.8 s of quiet behind the first sentence prove its end; the pause of 1 s behind えっと stays inside.
    quiet = user_side.floor_turns([*WORDS[:5], *LATER], QUIET, ["A"] * 10, TEXT, LENGTHS, closed=True)
    assert quiet == [(0, 4, "quiet"), (5, 9, "manifest")]
    # A silence longer than a pause behind the filler breaks the run, and the first part ends nothing.
    late = [*WORDS[:3], *((w, a + 2.0, b + 2.0) for w, a, b in WORDS[3:])]
    loud = user_side.loudness(speech([(0.0, 0.9), (3.9, 4.5), (5.0, 6.6)], 7.0), 1000)
    assert user_side.floor_turns(late, loud, ["A"] * 10, TEXT, LENGTHS, closed=True) == [(3, 9, "manifest")]
    # A gap that is not quiet (someone the recognizer did not write down) breaks it too.
    noisy = user_side.loudness(speech([(0.0, 2.5), (3.0, 4.6)], 5.0), 1000)
    assert user_side.floor_turns(WORDS, noisy, ["A"] * 10, TEXT, LENGTHS, closed=True) == [(3, 9, "manifest")]


def test_another_voice_proves_an_end_behind_a_sentence_and_never_on_a_word_that_goes_on():
    words = [("駅", 0.0, 0.4), ("まで", 0.4, 0.8), ("歩き", 0.8, 1.3), ("まし", 1.3, 1.5), ("た", 1.5, 1.6)]
    words += [("そう", 1.7, 2.0), ("なんだ", 2.0, 2.4)]
    loud = user_side.loudness(speech([(0.0, 2.4)], 3.0), 1000)
    voices = [*"AAAAA", "B", "B"]
    assert user_side.floor_turns(words, loud, voices, "駅まで歩きました。そうなんだ。", LENGTHS) == [(0, 4, "floor")]
    assert (
        user_side.floor_turns(words, loud, voices, "駅まで歩きました、そうなんだ。", LENGTHS) == []
    )  # a sentence alone
    going = [*words[:3], ("て", 1.3, 1.6), *words[5:]]
    assert user_side.floor_turns(going, loud, [*"AAAA", "B", "B"], "駅まで歩きて、そうなんだ。", LENGTHS) == []


@pytest.mark.parametrize("back", [0.45, 0.5])
def test_a_listeners_word_between_two_sentences_of_a_voice_within_its_quiet_proves_no_end(back):
    # A ends a sentence at 1.6 s, B says うん in a diarizer turn of its own, A goes on `back` s after its end.
    first = [("駅", 0.0, 0.4), ("まで", 0.4, 0.8), ("歩き", 0.8, 1.3), ("まし", 1.3, 1.5), ("た", 1.5, 1.6)]
    then = [("それ", 0.0, 0.3), ("で", 0.3, 0.4), ("電車", 0.4, 0.9), ("に", 0.9, 1.0), ("乗り", 1.0, 1.4)]
    then += [("まし", 1.4, 1.6), ("た", 1.6, 1.7)]

    def window(listener, delay=0.0):
        words = [*first, *listener, *((w, a + 1.6 + back + delay, b + 1.6 + back + delay) for w, a, b in then)]
        loud = user_side.loudness(speech([(a, b) for _, a, b in words], words[-1][2] + 0.5), 1000)
        voices = ["A"] * 5 + ["B"] * len(listener) + ["A"] * 7
        return words, loud, voices

    text = "駅まで歩きました。うん。それで電車に乗りました。"
    words, loud, voices = window([("うん", 1.7, 1.95)])
    assert user_side.floor_turns(words, loud, voices, text, LENGTHS) == []
    # Without the listener's word A's next sentence is the same turn; with A going on later, B's word is the floor.
    assert user_side.floor_turns(*window([])[:2], ["A"] * 12, text, LENGTHS, closed=True) == [(0, 11, "manifest")]
    assert user_side.floor_turns(*window([("うん", 1.7, 1.95)], 0.2), text, LENGTHS)[0] == (0, 4, "floor")


def test_an_overlapped_or_unattributed_word_breaks_the_run():
    words, text = [*WORDS[:5], *LATER], TEXT
    assert user_side.floor_turns(words, QUIET, ["A", None, *["A"] * 8], text, LENGTHS) == [(2, 4, "quiet")]
    # Behind a word of no one voice: the end is proven by the quiet before it; the run behind it is too short here.
    assert user_side.floor_turns(words, QUIET, [*["A"] * 5, None, *["A"] * 4], text, LENGTHS, True) == [(0, 4, "quiet")]
    assert user_side.floor_turns(words, QUIET, [None] * 10, text, LENGTHS, True) == []


def test_a_turn_has_its_length_of_speech():
    words = [*WORDS[:5], *LATER]
    assert user_side.floor_turns(words, QUIET, ["A"] * 10, TEXT, (1.5, 2.0), True) == [(5, 9, "manifest")]
    assert user_side.floor_turns(words, QUIET, ["A"] * 10, TEXT, (2.0, 12.0), True) == [(0, 4, "quiet")]


def test_the_manifest_proves_the_end_of_a_windows_last_word():
    said, turns = [10.0, 13.0], [12.9]  # starts of the corpus's words and of the diarizer's turns
    assert user_side.closed_by(said, turns, 12.0, 12.1, 13.0)  # nothing starts within 0.6 s, the next window 0.9 s on
    assert not user_side.closed_by(said, turns, 12.5, 12.6, 13.0)  # a turn starts 0.4 s behind it
    assert not user_side.closed_by(said, [], 12.5, 12.6, 13.0)  # a word does
    assert not user_side.closed_by(said, turns, 12.0, 12.8, 13.0)  # the next window begins 0.2 s on
    assert not user_side.closed_by(said, [], 13.5, 13.6, None)  # the dialogue's last word
    assert user_side.closed_by([*said, 20.0], [], 13.5, 13.6, None)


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
    for room in (7, 4, 3):  # never past the room, never a voice under three turns; it stops with less than 3 left
        few = user_side.taken(by_cut(10), 0, (3, 6), room=room)
        assert room - 3 < sum(len(turns) for *_, turns in few) <= room and all(len(t) >= 3 for *_, t in few)
    assert user_side.taken(by_cut(10), 0, (3, 6), room=2) == []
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
