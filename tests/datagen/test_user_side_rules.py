import dataclasses
import json
from pathlib import Path

import pytest
import tomllib
from test_schema import META

from saplex.datagen import user_side
from saplex.datagen.timeline import SAMPLES
from saplex.stream import Spec

MIX = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))["mix"]
SHARES = {pool: MIX[pool] for pool in user_side.POOLS}


def test_spans_are_the_samples_of_what_the_user_says():
    events = [
        {"type": "user_turn", "start_f": 10, "end_f": 30},
        {"type": "agent_turn", "se_f": 32, "ss_f": 70},
        {"type": "user_aizuchi", "start_f": 50, "end_f": 55},
        {"type": "agent_backchannel", "se_f": 80, "ss_f": 84},
    ]
    assert user_side.spans(events) == [(10 * SAMPLES, 31 * SAMPLES), (50 * SAMPLES, 56 * SAMPLES)]


def test_quiet_pauses_are_the_pauses_of_a_users_turn_that_are_a_silence_against_its_speech():
    import numpy as np

    wave = np.full(1000 * SAMPLES, 0.001, np.float32)  # the user speaks in less than a tenth of the channel
    for first, last, level in ((10, 20, 0.5), (30, 35, 0.5), (35, 42, 0.2), (42, 50, 0.5), (60, 70, 0.5)):
        wave[first * SAMPLES : last * SAMPLES] = level  # a turn with a quiet pause, 20 to 30, and a loud one
    events = [
        {"type": "user_turn", "start_f": 10, "end_f": 49, "pause": [[20, 30], [44, 47]]},  # 44: no whole step inside
        {"type": "agent_turn", "se_f": 52, "ss_f": 58},
        {"type": "user_aizuchi", "start_f": 60, "end_f": 69},
        {"type": "user_turn", "start_f": 80, "end_f": 90},  # a turn without the key `pause`
    ]
    assert user_side.quiet_pauses(events, wave) == [(21 * SAMPLES, 30 * SAMPLES)]  # behind the frame of the word end
    assert user_side.spans(events)[0] == (10 * SAMPLES, 50 * SAMPLES)  # the turn's span stays whole
    events[0]["pause"].append([35, 42])
    assert user_side.quiet_pauses(events, wave) is None  # a loud pause: the record has no step `silence`


def test_a_quiet_pause_is_silenced_as_if_the_turn_ended_at_the_word_before_it_and_began_again_behind_it():
    import numpy as np

    from saplex.datagen import augment

    word = 20 * SAMPLES - 40  # the aligner's end of the word before the pause, late in its frame, 19
    tail = word + round(user_side.GRID_S * augment.RATE)  # the word may sound that far past its end
    wave = np.full(60 * SAMPLES, 0.001, np.float32)
    wave[10 * SAMPLES : tail], wave[40 * SAMPLES : 50 * SAMPLES] = 0.5, 0.5
    paused = [{"type": "user_turn", "start_f": 10, "end_f": 49, "pause": [[word // SAMPLES, 40]]}]
    ended = [
        {"type": "user_turn", "start_f": 10, "end_f": word // SAMPLES},
        {"type": "user_turn", "start_f": 40, "end_f": 49},
    ]
    out = augment.silenced(wave, user_side.spans(paused), user_side.quiet_pauses(paused, wave))
    assert np.array_equal(out[10 * SAMPLES : tail], wave[10 * SAMPLES : tail])  # the word's tail stays whole
    assert np.array_equal(out, augment.silenced(wave, user_side.spans(ended)))  # zeros begin as behind a turn's end


def test_a_pause_is_quiet_only_if_the_loudest_step_of_what_would_be_silenced_is_and_its_margins_are_not_judged():
    import numpy as np

    from saplex.datagen import augment

    rate, at = augment.RATE, lambda frame: frame * SAMPLES
    edge, ramp = round(augment.MARGIN * rate), round(augment.RAMP * rate)
    wave = np.full(at(80), 0.001, np.float32)
    for first in (10, 30, 50, 70):
        wave[at(first) : at(first + 10)] = 0.5  # words around three pauses of ten frames
    wave[at(25) : at(25) + round(0.06 * rate)] = 0.5  # in the first a burst of 60 ms at the speech's level
    wave[at(40) : at(41) + edge - ramp] = wave[at(50) - edge + ramp : at(50)] = 0.5  # in the second its margins only
    turn, pauses = {"type": "user_turn", "start_f": 10, "end_f": 79}, [[20, 30], [40, 50], [60, 70]]
    loud = user_side.loudness(wave[at(10) :], rate)  # of the turn
    assert user_side.hushed(loud, (at(20) - at(10)) / rate, (at(30) - at(10)) / rate)  # the burst's pause by median
    judged = [user_side.quiet_pauses([turn | {"pause": [pause]}], wave) for pause in pauses]
    assert judged == [None, [(at(41), at(50))], [(at(61), at(70))]]  # but not by its loudest step
    events = [turn | {"pause": pauses}]
    assert user_side.quiet_pauses(events, wave) is None  # nor is the record with it
    found = judged[1] + judged[2]
    out = augment.silenced(wave, user_side.spans(events), found)
    assert np.array_equal(out[at(20) : at(30)], wave[at(20) : at(30)])  # the burst stays, its pause whole
    for first, last in ((40, 50), (60, 70)):  # silenced inside the margins, and what the margins hold stays
        assert not out[at(first + 1) + edge + ramp : at(last) - edge - ramp].any()
        for kept in (slice(at(first), at(first + 1) + edge - ramp), slice(at(last) - edge + ramp, at(last))):
            assert np.array_equal(out[kept], wave[kept])


def test_refuse_fails_a_build_with_anything_of_the_evaluation_and_names_nobody():
    user_side.refuse(["u000", "u179"], user_side.HELD_VOICES, "voices")
    for voice in ("u180", "u189", "u190", "u228"):  # the dev and the sealed voices
        with pytest.raises(ValueError, match="1 voices of the evaluation in a training build"):
            user_side.refuse(["u000", voice], user_side.HELD_VOICES, "voices")
    with pytest.raises(ValueError) as error:
        user_side.refuse(["speaker-a", "speaker-b", "speaker-c"], {"speaker-b", "speaker-c"}, "speakers")
    assert str(error.value) == "2 speakers of the evaluation in a training build"  # a count, no speaker


def test_reworked_keeps_everything_but_gen_and_refuses_what_is_not_for_training():
    meta = dataclasses.replace(META, split="train", user_voice="u017")
    chain = [{"step": "level", "dbfs": -20.0}, {"step": "opus", "kbps": 16}]
    made = user_side.reworked(meta, chain, "M2-04/run")
    assert made.gen == meta.gen | {"user_side": json.dumps(chain), "source": "M2-04/run"}
    assert dataclasses.replace(made, gen=meta.gen) == meta
    assert made.from_json(made.to_json()) == made
    with pytest.raises(ValueError, match="only training records"):
        user_side.reworked(dataclasses.replace(meta, split="dev"), chain, "M2-04/run")
    with pytest.raises(ValueError, match="voices of the evaluation"):
        user_side.reworked(dataclasses.replace(meta, user_voice="u185"), chain, "M2-04/run")


def test_dialogues_are_of_one_speaker_and_use_an_exchange_once_a_cut():
    exchanges = {"cv-00001": [f"{n:04d}" for n in range(11)], "cv-00002": ["0020", "0021", "0022"], "rs-ab": ["0030"]}
    made = user_side.dialogues(exchanges, 0, (3, 6))
    assert made == user_side.dialogues(exchanges, 0, (3, 6)) != user_side.dialogues(exchanges, 1, (3, 6))
    assert all(3 <= len(one) <= 6 for one in made)
    owners = [{name for name, mine in exchanges.items() if number in mine} for one in made for number in one]
    assert all(len(owner) == 1 for owner in owners)
    assert all(len({name for name, mine in exchanges.items() if set(one) & set(mine)}) == 1 for one in made)
    used = [number for one in made for number in one]
    assert len(used) == len(set(used)) and set(exchanges["cv-00002"]) <= set(used) and "0030" not in used
    assert len(set(exchanges["cv-00001"]) - set(used)) < 3  # only what is too short for a dialogue is left
    twice = user_side.dialogues(exchanges, 0, (3, 6), times=2)
    assert all(sum(number in one for one in twice) == 2 for number in exchanges["cv-00002"])
    assert len({tuple(one) for one in twice}) == len(twice) > len(made)


def test_mix_reads_the_pools_at_their_shares_and_no_pool_twice_by_itself():
    pools = {
        "real": {f"M7-A3/real{n}": 450 for n in range(4)},
        "processed": {f"M7-A3/processed{n}": 100 for n in range(40)},
        "plain": {f"M2-04/plain{n}": 180 for n in range(30)},
    }
    folders, read = user_side.mix(pools, SHARES, 0)
    assert (folders, read) == user_side.mix(pools, SHARES, 0)
    assert read == pytest.approx(SHARES, abs=0.03) and sum(read.values()) == pytest.approx(1.0)
    assert len(folders) == len(set(folders))  # the real pool is the scarce one: every folder of it once, no other twice
    assert sum(name.startswith("M7-A3/real") for name in folders) == 4
    other, _ = user_side.mix(pools, SHARES, 1)
    assert sorted(other) != sorted(folders)  # another seed takes other folders of the larger pools


def test_mix_reads_a_small_pool_again_for_a_given_size():
    pools = {"real": {"a": 100}, "processed": {"b": 300, "c": 300}, "plain": {"d": 500, "e": 500, "f": 500}}
    folders, read = user_side.mix(pools, SHARES, 0, size=2000)
    assert folders.count("a") == 9 and folders.count("b") == folders.count("c") == 1  # 900, 600 and 500 records
    assert sum(name in "def" for name in folders) == 1
    assert read == pytest.approx(SHARES, abs=0.01)
    small = {"real": {"a": 26}, "processed": {"b": 200}, "plain": {"d": 172, "e": 180}}  # a pilot: one folder each
    folders, read = user_side.mix(small, SHARES, 0)
    assert folders.count("a") == 12 and folders.count("b") == 1 and read == pytest.approx(SHARES, abs=0.03)
    for shares in ({"real": 1.0}, SHARES | {"real": 0.5}, SHARES | {"plain": 0.0, "real": 0.7}):
        with pytest.raises(ValueError, match="must be above 0"):
            user_side.mix(pools, shares, 0)
    with pytest.raises(ValueError, match="every pool needs a folder"):
        user_side.mix(pools | {"real": {}}, SHARES, 0)


def test_stages_name_the_mix_of_every_kind_and_count_what_each_stage_reads(tmp_path):
    kinds = {
        "single": {"real": {"/data/r": (45, 1.0)}, "processed": {"p/1": (30, 2.0)}, "plain": {"s/1": (25, 3.0)}},
        "dialogues": {"real": {"/data/r-3b": (9, 0.5)}, "processed": {"p/2": (6, 1.0)}, "plain": {"d/1": (5, 1.0)}},
        "bargein": {"real": {"/data/r-4a": (9, 0.25)}, "processed": {"p/3": (6, 0.25)}, "plain": {"b/1": (5, 0.25)}},
        "backchannel": {"processed": {"p/4": (3, 0.5)}, "plain": {"c/1": (2, 0.5)}},
    }
    made = user_side.stages(kinds, MIX, 0, 25)
    assert made["2"] == made["3a"] and sorted(made["2"]["data"].split(",")) == ["/data/r", "p/1", "s/1"]
    assert sorted(made["3b"]["data"].split(",")) == ["/data/r-3b", "d/1", "p/2"]
    assert sorted(made["4a"]["data"].split(",")) == ["/data/r-4a", "b/1", "p/3"]  # the second compositions alone
    assert sorted(made["4b"]["data"].split(",")) == ["/data/r-4a", "b/1", "c/1", "p/3", "p/4"]
    assert made["4a"]["read"]["processed bargein"] == {"records": 6, "hours": 0.25}
    assert made["2"]["read"] == {
        "plain single": {"records": 25, "hours": 3.0},
        "processed single": {"records": 30, "hours": 2.0},
        "real single": {"records": 45, "hours": 1.0},
    }
    assert user_side.stages(kinds, MIX, 0, 25) == made  # the same seed, the same manifest
    kinds["single"]["real"] = {"/data/r": (5, 0.1)}  # a small pool is read again, up to the size of the plain one
    assert user_side.stages(kinds, MIX, 0, 25)["2"]["read"]["real single"] == {"records": 10, "hours": 0.2}
    file = tmp_path / "mix.json"
    file.write_text(json.dumps({"stages": made}), encoding="utf-8")
    assert user_side.stage_data(f"{file}:4b") == made["4b"]["data"]
    assert user_side.stage_data("M2-04/a,jchat:podcast-00001") == "M2-04/a,jchat:podcast-00001"


def test_the_silences_of_a_turn_and_the_pauses_the_agent_holds_through():
    import numpy as np

    loud, low = np.full(SAMPLES, 0.1), np.full(SAMPLES, 0.001)
    # Frames 2 to 13 are a turn: speech, three quiet frames (6 to 8), speech, one quiet frame (11), speech.
    frames = [low, low, loud, loud, loud, loud, low, low, low, loud, loud, low, loud, loud, low, low]
    levels = user_side.levels(np.concatenate(frames))
    assert levels.shape == (16,) and levels[2] == pytest.approx(0.1) and levels[6] == pytest.approx(0.001)
    events = [{"type": "user_turn", "start_f": 2, "end_f": 13, "pause": []}]
    pad, label = 0, [0] * 16
    assert user_side.silences(levels, events[0]) == [(6, 9), (11, 12)]
    spoken = [0] * 8 + [5] + [0] * 7
    # The pauses a record has, and whether the target holds through them.
    paused = [events[0] | {"pause": [[6, 9]]}, {"type": "agent_turn", "se_f": 14, "ss_f": 15}]
    assert user_side.held(paused, label, pad) == [(3, True)] and user_side.held(paused, spoken, pad) == [(3, False)]


def test_onsets_are_the_frames_from_the_start_a_record_names_to_the_first_loud_frame():
    import numpy as np

    levels = np.full(60, 0.001)
    levels[10:20], levels[31:40], levels[50:55] = 0.1, 0.1, 0.1
    events = [
        {"type": "user_turn", "start_f": 10, "end_f": 19},
        {"type": "agent_turn", "se_f": 21, "ss_f": 45},
        {"type": "barge_in", "user_f": 30, "cut_f": 38},
        {"type": "user_turn", "start_f": 30, "end_f": 39},  # heard a frame late
        {"type": "user_aizuchi", "start_f": 52, "end_f": 54},  # heard two frames early
    ]
    assert user_side.onsets(levels, events) == [("user_turn", 0), ("barge_in", 1), ("user_aizuchi", -2)]
    assert user_side.onsets(np.full(60, 0.0), events[:1]) == [("user_turn", None)]


def test_a_pause_falls_after_a_filler_a_particle_or_elsewhere():
    assert [user_side.place(word) for word in ("えーと", "あのー", "けど", "行って", "から")] == [
        "filler",
        "filler",
        "particle",
        "particle",
        "particle",
    ]
    assert [user_side.place(word) for word in ("です", "ました", "ね", "東京")] == ["elsewhere"] * 4


def speech(spans, length, rate=1000):
    """A wave at `rate` that is loud in `spans` (s) and quiet elsewhere."""
    import numpy as np

    wave = np.full(round(length * rate), 0.001)
    for start, end in spans:
        wave[round(start * rate) : round(end * rate)] = 0.5
    return wave


def test_pauses_are_silences_of_their_lengths_between_two_words():
    words = [("今日", 0.0, 0.5), ("は", 0.5, 0.7), ("えー", 0.7, 1.0), ("雨", 1.8, 2.2), ("です", 2.2, 2.6)]
    loud = user_side.loudness(speech([(0.0, 1.0), (1.8, 2.6)], 3.0), 1000)
    assert user_side.pauses(words, loud, 0.4, 1.5) == [(2, 1.0, 1.8)]
    assert user_side.pauses(words, loud, 0.9, 1.5) == []
    noisy = user_side.loudness(speech([(0.0, 2.6)], 3.0), 1000)  # the aligner's gap is not quiet: no pause
    assert user_side.pauses(words, noisy, 0.4, 1.5) == []


def test_a_turn_is_cut_around_a_pause_after_a_filler_or_particle_from_silence_to_a_proven_end():
    words = [
        ("前", 0.0, 0.4),  # a silence of 0.5 s behind it: the turn begins behind it
        ("今日", 0.9, 1.3),
        ("けど", 1.3, 1.6),  # the pause of 0.8 s
        ("雨", 2.4, 2.8),
        ("です", 2.8, 3.2),  # the end of a sentence and a silence of 0.7 s behind it: the turn ends here
        ("次", 3.9, 4.2),
    ]
    spans = [(0.0, 0.4), (0.9, 1.6), (2.4, 3.2), (3.9, 4.2)]
    loud = user_side.loudness(speech(spans, 4.7), 1000)
    text = "前。今日けど、雨です。次。"
    assert user_side.cut_turns(words, loud, 0.4, 1.5, text) == [(1, 2, 4, "quiet")]
    # A turn ends at the end of a sentence of the text with a proof: not on a word that goes on, not before the
    # comma of a sentence that goes on (unless no end is asked for), not at the window's last word without the
    # manifest's word, not before a silence shorter than END_S or not quiet.
    ends_on = [*words[:4], ("から", 2.8, 3.2), words[5]]
    assert user_side.cut_turns(ends_on, loud, 0.4, 1.5, "前。今日けど、雨から次。") == []
    assert user_side.cut_turns(words, loud, 0.4, 1.5, "前。今日けど、雨です、次。") == []
    assert user_side.cut_turns(words, loud, 0.4, 1.5, "前。今日けど、雨です、次。", ended=False) == [(1, 2, 4, None)]
    assert user_side.cut_turns(words[:5], loud, 0.4, 1.5, "前。今日けど、雨です。") == []
    assert user_side.cut_turns([*words[:5], ("次", 3.6, 4.0)], loud, 0.4, 1.5, text) == []
    filled = user_side.loudness(speech([(0.0, 0.4), (0.9, 1.6), (2.4, 4.2)], 4.7), 1000)
    assert user_side.cut_turns(words, filled, 0.4, 1.5, text) == []
    # Even with no end asked for, a turn ends where its speaker stops: not before a silence that is not quiet,
    # not where LONGEST s of running speech end; at the window's last word, yes.
    assert user_side.cut_turns(words, filled, 0.4, 1.5, "前。今日けど、雨です、次。", ended=False) == []
    running = [("あの", 0.0, 0.5), *(("雨", 1.3 + 0.42 * k, 1.7 + 0.42 * k) for k in range(20))]
    loud_running = user_side.loudness(speech([(start, end) for _, start, end in running], 10.0), 1000)
    assert user_side.cut_turns(running, loud_running, 0.64, 2.0, "あの、" + "雨" * 20 + "。", ended=False) == []
    short = user_side.cut_turns(running[:8], loud_running[:225], 0.64, 2.0, "あの、" + "雨" * 7 + "。", ended=False)
    assert short == [(0, 0, 7, None)]
    # The window ends at です, at 13.2 s of its dialogue, quiet behind it; the next word of anyone starts at 14.0
    # s and the speaker's diarizer turn ends with です. Not where the window goes on behind です (次, which the
    # recognizer missed).
    spoken, diarized = [10.0, 10.9, 11.3, 12.4, 12.8, 14.0], [(10.0, 13.2, "A")]
    window = user_side.loudness(speech(spans[:3], 3.4), 1000)
    proved = user_side.cut_turns(words[:5], window, 0.4, 1.5, "前。今日けど、雨です。", spoken, (10.0, 13.4, None))
    assert proved == []  # never without the diarizer's turns
    proved = user_side.cut_turns(
        words[:5], window, 0.4, 1.5, "前。今日けど、雨です。", spoken, (10.0, 13.4, None), diarized=diarized
    )
    assert proved == [(1, 2, 4, "manifest")]
    missed = user_side.cut_turns(
        words[:5], loud, 0.4, 1.5, "前。今日けど、雨です。", spoken, (10.0, 14.7, None), diarized=diarized
    )
    assert missed == []
    after_sentence = [words[0], words[1], ("でした", 1.3, 1.6), *words[3:]]  # no pause after a complete sentence
    assert user_side.cut_turns(after_sentence, loud, 0.4, 1.5, "前。今日でした、雨です。次。") == []
    asked = [words[0], ("なんで", 0.9, 1.6), *words[3:]]  # nor after a question: the other speaker answers it
    assert user_side.cut_turns(asked, loud, 0.4, 1.5, "前。なんで？雨です。次。") == []
    assert user_side.cut_turns(asked, loud, 0.4, 1.5, "前。なんで、雨です。次。") == [(1, 1, 3, "quiet")]


def test_the_end_of_a_turn_is_proved_by_an_unbroken_quiet_silence_or_at_a_windows_edge_by_the_manifest():
    words = [("雨", 0.0, 0.4), ("です", 0.4, 0.8), ("次", 1.5, 1.8)]
    loud = user_side.loudness(speech([(0.0, 0.8), (1.5, 1.8)], 2.0), 1000)
    text = "雨です。次。"
    assert user_side.end_proof(words, 1, text, loud) == "quiet"  # 0.7 s of quiet behind a sentence
    assert user_side.still(loud, 0.8, 1.5) == 0.7
    assert user_side.end_proof(words, 0, text, loud) is None  # no sentence ends with 雨
    assert user_side.end_proof(words, 1, "雨です、次。", loud) is None  # a sentence alone is never a proof
    noisy = user_side.loudness(speech([(0.0, 1.8)], 2.0), 1000)
    assert user_side.end_proof(words, 1, text, noisy) is None
    # END_S of unbroken quiet: not where a filler the recognizer missed or です sounding on breaks the silence.
    for spans in ([(0.0, 0.8), (0.84, 1.1), (1.5, 1.8)], [(0.0, 0.95), (1.5, 1.8)]):
        assert user_side.end_proof(words, 1, text, user_side.loudness(speech(spans, 2.0), 1000)) is None
    # The window's last word, at 21.8 s of its dialogue (the window from 20.0 s to 22.0 s): only the manifest
    # proves its end: nobody within END_S behind it (no word or turn of anyone starts there, one starts later, no
    # diarizer turn runs into it), the window quiet behind it, and the next stored window apart.
    spoken, place, diarized = [20.0, 21.5, 22.5], (20.0, 22.0, None), [(20.0, 21.8, "A")]
    assert user_side.end_proof(words, 2, text, loud) is None
    assert user_side.end_proof(words, 2, text, loud, spoken, place, diarized) == "manifest"
    assert user_side.end_proof(words, 2, text, loud, spoken, place) is None  # never without the diarizer's turns
    assert user_side.end_proof(words, 2, text, loud, [20.0, 21.5, 22.3], place, diarized) is None  # 0.5 s
    assert user_side.end_proof(words, 2, text, loud, [20.0, 21.5], place, diarized) is None  # nothing behind
    assert user_side.end_proof(words, 2, text, loud, spoken, place, [(20.0, 22.4, "A")]) is None  # A goes on
    assert user_side.end_proof(words, 2, text, loud, [20.0, 22.5], (20.0, 22.0, 22.3), diarized) is None
    assert user_side.end_proof(words, 2, text, loud, [20.0, 22.5], (20.0, 22.0, 22.5), diarized) == "manifest"
    # The window behind its last word: speech the recognizer missed refuses the end whatever the manifest says;
    # the word may sound GRID_S past its end; a window that stops right behind it (its cut silence) is quiet.
    missed = user_side.loudness(speech([(0.0, 0.8), (1.5, 1.8), (2.1, 2.6)], 3.0), 1000)
    assert user_side.end_proof(words, 2, text, missed, [20.0, 21.5, 23.5], (20.0, 23.0, None), diarized) is None
    on = user_side.loudness(speech([(0.0, 0.8), (1.5, 1.86)], 2.0), 1000)
    assert user_side.end_proof(words, 2, text, on, spoken, place, diarized) == "manifest"
    over = user_side.loudness(speech([(0.0, 0.8), (1.5, 1.9)], 2.0), 1000)
    assert user_side.end_proof(words, 2, text, over, spoken, place, diarized) is None
    edge = user_side.loudness(speech([(0.0, 0.8), (1.5, 1.8)], 1.84), 1000)
    assert user_side.end_proof(words, 2, text, edge, spoken, (20.0, 21.84, None), diarized) == "manifest"
    # Inside the window only its measured silence proves an end, whatever the manifest says: 0.5 s behind です
    # (the aligner times 次 though the window does not say it).
    near, quiet = [*words[:2], ("次", 1.3, 1.8)], user_side.loudness(speech([(0.0, 0.8)], 2.0), 1000)
    assert user_side.end_proof(near, 1, text, quiet, spoken, place, [(20.0, 20.8, "A")]) is None
    assert user_side.quiet_after([1.0, 2.0, 3.5], 2.0) == 1.5 and user_side.quiet_after([1.0], 2.0) is None


def test_a_synthetic_turn_is_paused_behind_the_word_that_goes_on_with_the_longest_silence():
    words = [("雨", 0.0, 0.3), ("が", 0.3, 0.5), ("降っ", 0.7, 1.0), ("て", 1.0, 1.1), ("寒い", 1.4, 1.8)]
    assert user_side.boundary(words, "雨が降って寒い。") == 3  # behind て (0.3 s), not behind が (0.2 s)
    assert user_side.boundary([("雨", 0.0, 0.3), ("です", 0.8, 1.0), ("ね", 1.0, 1.2)], "雨ですね。") is None


def test_a_synthetic_turn_is_never_paused_behind_a_complete_sentence_a_greeting_or_laughter():
    # The sentence's end has the longest silence of the turn; the pause goes behind を (0.15 s), never behind
    # こんにちは。 (0.4 s) nor behind the て of a request that ends a sentence.
    greeting = [("こんにちは", 0.08, 0.72), ("明日", 1.12, 1.4), ("の", 1.4, 1.5), ("天気", 1.5, 1.8)]
    greeting += [("を", 1.8, 1.9), ("教え", 2.05, 2.3), ("て", 2.3, 2.4), ("ね", 2.8, 3.0)]
    assert user_side.boundary(greeting, "こんにちは。明日の天気を教えて。ね。") == 4
    asked = [("本当", 0.0, 0.3), ("に", 0.3, 0.56), ("じゃあ", 0.96, 1.3), ("明日", 1.3, 1.6), ("は", 1.6, 1.7)]
    asked += [("どう", 1.9, 2.1), ("です", 2.1, 2.3), ("か", 2.3, 2.5)]
    assert user_side.boundary(asked, "本当に？じゃあ明日はどうですか") == 4  # は, not the に of 本当に？
    laughing = [("あはは", 0.0, 0.6), ("それ", 1.0, 1.2), ("は", 1.2, 1.3), ("いい", 1.3, 1.6), ("ね", 1.6, 1.8)]
    assert user_side.boundary(laughing, "あはは、それはいいね。") is None  # neither a filler nor a particle
    assert user_side.placed(laughing, "あはは、それはいいね。") == [
        "elsewhere",
        "elsewhere",
        "particle",
        *["elsewhere"] * 2,
    ]
    assert user_side.placed([("ちょっと", 0.0, 0.4), ("ほんと", 0.6, 1.0)], "ちょっとほんと") == ["elsewhere"] * 2
    # A silence that is longer than a pause already: no pause is put into the turn, none is recorded.
    late = [("えっと", 0.1, 0.4), ("明日", 3.2, 3.5), ("は", 3.5, 3.6), ("晴れ", 3.6, 3.9)]
    assert user_side.boundary(late, "えっと、明日は晴れ。") is None
    assert user_side.boundary([late[0], *((w, a - 2.0, b - 2.0) for w, a, b in late[1:])], "えっと、明日は晴れ。") == 0


def test_the_records_left_out_of_training_are_the_dialogues_of_the_held_common_voice_speaker():
    folder = "/data/user-side/records/20261210T005137Z-3b"
    assert {f"d3b-{n:06d}" for n in range(73, 77)} <= user_side.left_out(folder)  # and what `clean` found since
    assert user_side.left_out("/data/user-side/records/none") == set()  # a folder that it does not name


def test_a_recorded_turn_trails_when_its_last_word_continues_the_sentence():
    assert user_side.trailing("駅まで歩いて行ったんですけど。") and user_side.trailing("それで、雨が降ってきて")
    assert user_side.trailing("雨が降ったら") and user_side.trailing("高いし。")
    assert not user_side.trailing("駅まで歩いて行きました。") and not user_side.trailing("明日は晴れますか？")
    assert not user_side.trailing("それが一番大事なこと。") and not user_side.trailing("")
    # A greeting, an adverb, a hearsay ending, a question or a call ends clear, whatever kana it ends in.
    clear = ("こんにちは。", "こんばんは。", "きっと。", "そうなんだって。", "本当に？", "え、なんで？", "お名前は？")
    assert not any(user_side.trailing(text) for text in (*clear, "感想を教えて！"))


def test_a_user_turn_is_of_the_first_kind_that_fits():
    found = {
        "いや、雨が降ったら": "trailing",
        "駅まで歩いて行ったんですけど。": "trailing",
        "違います、三時に来てください。": "correction",
        "いえ、明日ですか？": "correction",
        "いいえ、違います。": "correction",
        "えっと、そうじゃなくて三時です。": "correction",
        "あ、違う違う、四時です。": "correction",
        "いやー、暑いね。": "chit-chat",  # a filler, not a correction
        "いえいえ、こちらこそ。": "chit-chat",
        "もう一度説明してください。": "request",
        "一緒に行きましょうか？": "request",
        "本を読んでください。": "request",
        "水をください。": "request",
        "手伝ってもらえますか？": "request",
        "これ飲んでくれる？": "request",
        "友達が手伝ってくれた。": "chit-chat",  # a past statement, not a request
        "来てくれてありがとう。": "chit-chat",
        "明日は晴れますか？": "question",
        "それって何なの。": "question",
        "どこで買ったんですか": "question",
        "今日は天気がいいですね。": "chit-chat",
        "そっか。": "chit-chat",  # acknowledgements
        "なるほど、そうですか。": "chit-chat",
        "部屋が静か。": "chit-chat",  # a na-adjective
        "外は穏やかで静か": "chit-chat",
        "そうなのかな": "question",
        "どうしたらいいでしょう": "question",
        "何がいいと思う": "question",
        "何でもいい。": "chit-chat",  # an interrogative word that asks nothing
        "いつも行く": "chit-chat",
        "道路はどこまでも延びている": "chit-chat",
        "いつの間にか常連あつかいされてた": "chit-chat",
        "何度も注意するが、態度を改めない後輩に言ってやる。": "chit-chat",  # the numeral 何
        "こんなにあった白菜が煮るとこれっぽっちになる": "chit-chat",  # no interrogative word inside another word
        "ちょっと反省しているところなんです。": "chit-chat",
        "急ぐほどの話じゃなかった": "chit-chat",
        "何か知らない？いや、もう帰る": "question",  # a ？ anywhere
        "そうか、なんでだろう": "question",  # なん of なんで, in the last sentence
        "誰が来た。それで、もう帰る": "chit-chat",  # the interrogative word is in another sentence
        "今週の週末、何して過ごそうか？": "question",  # a ？ before an end like そうか
        "雨が降りそうですか？": "question",
        "明日の天気はどうなりそうですか。": "question",  # そうですか that is no clause of its own
    }
    assert {text: user_side.kind(text) for text in found} == found


def test_a_speaker_of_jchat_is_an_opaque_label_of_its_dialogue_and_its_diarizer_label():
    one = user_side.talker("podcast-00002/c1", "SPEAKER_00")
    assert one == user_side.talker("podcast-00002/c1", "SPEAKER_00") and one.startswith("jc-") and len(one) == 13
    assert (
        one != user_side.talker("podcast-00002/c1", "SPEAKER_01") != user_side.talker("podcast-00002/c2", "SPEAKER_01")
    )
    assert "podcast" not in one and "SPEAKER" not in one


def test_spoken_over_counts_barge_ins_pairs_backchannels_and_long_gaps_of_a_record():
    def agent(first, ss):
        return {"type": "agent_turn", "se_f": first - 2, "first_tok_f": first, "ss_f": ss}

    user = {"type": "user_turn"}
    events = [
        user,
        agent(10, 40),
        {"type": "barge_in", "user_f": 30, "cut_f": 36, "start": 0.5},  # drawn
        user,
        agent(60, 120),  # 4.8 s said whole, with a backchannel of the user
        {"type": "user_aizuchi", "item": "うん"},
        user,
        agent(140, 190),
        {
            "type": "barge_in",
            "user_f": 170,
            "cut_f": 180,
            "start": 0.4,
            "opening": "うん",
            "pair": True,
            "words_f": 176,
        },
        user,
        agent(210, 220),
        {"type": "barge_in", "user_f": 215, "cut_f": 218},  # planned by the text
        user,
        agent(240, 300),
        {"type": "user_aizuchi", "item": "はい", "pair": True},  # the other half of a pair
        user,
        agent(320, 350),  # the last answer, 2.4 s
    ]
    pause = Spec.from_first_id().pause
    label = [pause[2], 0, 0, pause[0], 7, pause[12], *[0] * 12, pause[1], 0, 7]  # gaps of 4 frames and of 15
    found = user_side.spoken_over(events, label, pause)
    assert {name: value for name, value in found.items() if not isinstance(value, list)} == {
        "answers": 5,
        "planned": 1,
        "drawn": 2,
        "pairs": 1,
        "stops": 0,
        "keeps": 1,
        "long": 1,
        "asides": 1,
        "gaps": 2,
        "long gaps": 1,
    }
    assert found["starts"] == [0.5, 0.4] and found["overlaps"] == [9, 7, 6]  # the pair's from its words
