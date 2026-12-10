import dataclasses
import json
from pathlib import Path

import pytest
import tomllib
from test_schema import META

from saplex.datagen import user_side
from saplex.datagen.timeline import SAMPLES

SHARES = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))["mix"]


def test_spans_are_the_samples_of_what_the_user_says():
    events = [
        {"type": "user_turn", "start_f": 10, "end_f": 30},
        {"type": "agent_turn", "se_f": 32, "ss_f": 70},
        {"type": "user_aizuchi", "start_f": 50, "end_f": 55},
        {"type": "agent_backchannel", "se_f": 80, "ss_f": 84},
    ]
    assert user_side.spans(events) == [(10 * SAMPLES, 31 * SAMPLES), (50 * SAMPLES, 56 * SAMPLES)]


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
        "bargein": {"processed": {"p/3": (6, 0.25)}, "plain": {"b/1": (5, 0.25)}},
        "backchannel": {"processed": {"p/4": (6, 0.5)}, "plain": {"c/1": (5, 0.5)}},
    }
    made = user_side.stages(kinds, SHARES, 0)
    assert made["2"] == made["3a"] and sorted(made["2"]["data"].split(",")) == ["/data/r", "p/1", "s/1"]
    talks = made["3b"]["data"].split(",") + 8 * ["b/1", "p/3"]
    assert sorted(made["4a"]["data"].split(",")) == sorted(talks)
    assert sorted(made["4b"]["data"].split(",")) == sorted([*talks, "c/1", "p/4"])
    assert made["4a"]["read"]["processed bargein"] == {"records": 48, "hours": 2.0}
    assert made["2"]["read"] == {
        "plain single": {"records": 25, "hours": 3.0},
        "processed single": {"records": 30, "hours": 2.0},
        "real single": {"records": 45, "hours": 1.0},
    }
    assert user_side.stages(kinds, SHARES, 0) == made  # the same seed, the same manifest
    kinds["single"]["real"] = {"/data/r": (5, 0.1)}  # a small pool is read again, up to the size of the plain one
    assert user_side.stages(kinds, SHARES, 0)["2"]["read"]["real single"] == {"records": 10, "hours": 0.2}
    file = tmp_path / "mix.json"
    file.write_text(json.dumps({"stages": made}), encoding="utf-8")
    assert user_side.stage_data(f"{file}:4b") == made["4b"]["data"]
    assert user_side.stage_data("M2-04/a,jchat:podcast-00001") == "M2-04/a,jchat:podcast-00001"


def test_a_place_for_a_pause_is_a_silence_between_two_words_that_the_agent_holds_through():
    import numpy as np

    loud, low = np.full(SAMPLES, 0.1), np.full(SAMPLES, 0.001)
    # Frames 2 to 13 are a turn: speech, three quiet frames (6 to 8), speech, one quiet frame (11), speech.
    frames = [low, low, loud, loud, loud, loud, low, low, low, loud, loud, low, loud, loud, low, low]
    levels = user_side.levels(np.concatenate(frames))
    assert levels.shape == (16,) and levels[2] == pytest.approx(0.1) and levels[6] == pytest.approx(0.001)
    events = [{"type": "user_turn", "start_f": 2, "end_f": 13, "pause": []}]
    pad, label = 0, [0] * 16
    assert user_side.places(levels, events, label, label, pad) == [7]  # a quiet frame of the turn on either side
    assert user_side.silences(levels, events[0]) == [(6, 9), (11, 12)]
    # A single quiet frame may lie inside a word; a turn with a pause of its own gets no second one.
    short = [{"type": "user_turn", "start_f": 9, "end_f": 13, "pause": []}]
    assert user_side.places(levels, short, label, label, pad) == []
    assert user_side.places(levels, [events[0] | {"pause": [[6, 9]]}], label, label, pad) == []
    # Not where the agent speaks (a backchannel in the silence), fed or given.
    spoken = [0] * 8 + [5] + [0] * 7
    assert user_side.places(levels, events, spoken, label, pad) == []
    assert user_side.places(levels, events, label, spoken, pad) == []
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


def test_a_turn_is_cut_around_a_pause_after_a_filler_or_particle_from_silence_to_a_word_that_ends():
    words = [
        ("前", 0.0, 0.4),  # a silence of 0.5 s behind it: the turn begins behind it
        ("今日", 0.9, 1.3),
        ("けど", 1.3, 1.6),  # the pause of 0.8 s
        ("雨", 2.4, 2.8),
        ("です", 2.8, 3.2),  # a silence of 0.5 s behind it, and a word that ends: the turn ends here
        ("次", 3.7, 4.0),
    ]
    spans = [(0.0, 0.4), (0.9, 1.6), (2.4, 3.2), (3.7, 4.0)]
    loud = user_side.loudness(speech(spans, 4.5), 1000)
    assert user_side.cut_turns(words, loud, 0.4, 1.5) == [(1, 2, 4)]
    ends_on = [*words[:4], ("から", 2.8, 3.2), words[5]]  # a turn does not end on a word that goes on: the
    assert user_side.cut_turns(ends_on, loud, 0.4, 1.5) == [(3, 4, 5)]  # pause behind から is the next turn's
    after_sentence = [words[0], words[1], ("でした", 1.3, 1.6), *words[3:]]  # no pause after a complete sentence
    assert user_side.cut_turns(after_sentence, loud, 0.4, 1.5) == []


def test_a_synthetic_turn_is_paused_behind_the_word_that_goes_on_with_the_longest_silence():
    words = [("雨", 0.0, 0.3), ("が", 0.3, 0.5), ("降っ", 0.7, 1.0), ("て", 1.0, 1.1), ("寒い", 1.4, 1.8)]
    assert user_side.boundary(words) == 3  # behind て (0.3 s), not behind が (0.2 s)
    assert user_side.boundary([("雨", 0.0, 0.3), ("です", 0.8, 1.0), ("ね", 1.0, 1.2)]) is None
