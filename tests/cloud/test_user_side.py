"""The user side: the choice of recorded clips, what is kept of them, synthetic records with a processed user
channel, and records whose user is a recorded clip. A made-up codec stands for Mimi, typed rows for the corpora."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import tomllib
from test_records import CFG, SPANS, SPEC, TOKENS, WORDS, read, run, stream

from saplex.cloud import records, user_side
from saplex.datagen import augment
from saplex.datagen.encode import SAMPLES
from saplex.stream import replay

TABLES = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))
PROCESSED = TABLES["processed"] | {"opus": 0.0}  # the tests of `saplex.datagen.augment` have Opus
REAL = TABLES["real"] | {"opus": 0.0}
SENTENCE = "きのうは朝から雨が降っていました。"


def validated() -> tuple[list, list, dict]:
    """A corpus: the speakers s00 to s11 with 6 clips each, s12 with 2; s03 is in the test set, s07 in dev."""
    rows = [
        {"client_id": f"s{speaker:02d}", "path": f"common_voice_ja_{100 * speaker + clip}.mp3", "sentence": SENTENCE}
        for speaker in range(13)
        for clip in range(2 if speaker == 12 else 6)
    ]
    rows[0]["sentence"] = "ABCを教えて"  # a letter: no user's turn
    held = [row for row in rows if row["client_id"] in ("s03", "s07")][::3]
    durations = {row["path"]: 4000 for row in rows} | {rows[1]["path"]: 900, rows[2]["path"]: 15000}
    return rows, held, durations


def test_fits_takes_a_sentence_of_the_scripts_charset_and_of_a_turns_length():
    assert user_side.fits(SENTENCE) and user_side.fits("今日は三日です。")
    assert not user_side.fits("はい。") and not user_side.fits("あ" * 61)
    assert not user_side.fits("今日は3日です。") and not user_side.fits("ABCを教えてください")


def test_speakers_takes_no_held_out_speaker_and_writes_a_label_for_the_speaker_field():
    rows, held, durations = validated()
    chosen, counts = user_side.speakers(rows, held, durations, 4, 5, 0)
    assert (chosen, counts) == user_side.speakers(rows[::-1], held, durations, 4, 5, 0)  # the order does not matter
    by_path = {row["path"]: row["client_id"] for row in rows}
    assert all(set(row) == {"path", "sentence", "voice"} for row in chosen)
    speakers = {}
    for row in chosen:
        speakers.setdefault(row["voice"], set()).add(by_path[row["path"]])
    assert len(speakers) == 4 and all(len(names) == 1 for names in speakers.values())  # a label is one speaker
    assert not {"s03", "s07"} & {by_path[row["path"]] for row in chosen}
    assert all(sum(row["voice"] == voice for row in chosen) == 5 for voice in speakers)
    assert all(voice.startswith("cv-") and voice[3:].isdecimal() and len(voice) == 8 for voice in speakers)
    assert "s0" not in json.dumps(chosen)  # nothing of the speaker field
    # s00 has three usable clips (a letter, a short and a long one are left out), s12 two: 9 speakers have five.
    assert {"speakers": 11, "enough": 9, "clips": 54, "usable": 59}.items() <= counts.items()
    assert not {by_path[row["path"]] for row in chosen} & {"s00", "s12"}
    more, _ = user_side.speakers(rows, held, durations, 6, 5, 0)
    assert more[: len(chosen)] == chosen  # a larger build goes on in the same order, with the same labels
    assert user_side.speakers(rows, held, durations, 4, 5, 1)[0] != chosen


def test_a_task_that_wants_details_chooses_only_the_sentences_that_keep_says_fit():
    rows, held, durations = validated()
    ones = {row["sentence"] for row in rows}
    chosen, counts = user_side.speakers(rows, held, durations, 4, 1, 0, keep=lambda sentence: False)
    assert chosen == [] and counts["usable"] == 0
    one = sorted(ones)[0]
    kept, counts = user_side.speakers(rows, held, durations, 4, 1, 0, keep=lambda sentence: sentence == one)
    assert {row["sentence"] for row in kept} == {one} and counts["usable"] >= len(kept) > 0
    assert user_side.detailed("来週の三時に山本さんと会います。") and not user_side.detailed(SENTENCE)
    assert not user_side.detailed("三と四と五が好きです。")  # a number without a counter is no detail


def test_with_each_zero_count_is_clips_and_every_speaker_gives_up_to_the_smallest_cap_that_has_so_many():
    rows, held, durations = validated()
    _, counts = user_side.speakers(rows, held, durations, 4, 5, 0)
    assert counts["by each"][4][0] >= counts["by each"][8][0]
    clips, again = user_side.speakers(rows, held, durations, 30, 0, 0)
    assert len(clips) == 30 and again["by each"] == counts["by each"]
    assert len({row["voice"] for row in clips}) > 4
    assert user_side.speakers(rows, held, durations, 30, 0, 0)[0] == clips


def test_utterances_come_from_the_archive_that_training_has_read_and_never_from_a_held_out_one(monkeypatch):
    texts = {f"000/clip{n}.flac": SENTENCE for n in range(8)} | {"000/short.flac": "はい", "001/other.flac": SENTENCE}
    labels = user_side.utterances(texts, 5, 0)
    assert len(labels) == 5 and all(name.startswith("000/clip") for name in labels)
    assert labels == user_side.utterances(texts, 5, 0) != user_side.utterances(texts, 5, 1)
    assert len(set(labels.values())) == 5 and all(
        label.startswith("rs-") and len(label) == 13 for label in labels.values()
    )
    assert len(user_side.utterances(texts, 99, 0)) == 8
    monkeypatch.setattr(user_side.reazon, "HELD", (0, 7))
    with pytest.raises(ValueError, match="1 archives of the evaluation in a training build"):
        user_side.utterances(texts, 5, 0)


def test_gather_keeps_what_the_recognizer_hears_cut_to_its_speech_at_one_level():
    rng = np.random.default_rng(0)
    wave = np.concatenate([np.zeros(24000), 0.02 * rng.standard_normal(72000), np.zeros(24000)]).astype(np.float32)
    words = [["きのう", 1.0, 2.0], ["降っていました", 2.0, 4.0]]
    candidates = [
        ("common-voice", "cv-00003", SENTENCE, wave),
        ("common-voice", "cv-00003", SENTENCE, wave),
        ("reazonspeech", "rs-0123456789", SENTENCE, wave),
        ("reazonspeech", "rs-9876543210", SENTENCE, wave),
    ]
    heard = [
        {"heard": "昨日は朝から雨が降っていました", "words": words},  # the same in kana
        {"heard": "今日は晴れです", "words": words},
        {"heard": SENTENCE, "words": [["きのう", 1.0, 2.0]]},  # a second of speech
        {"heard": SENTENCE, "words": words},
    ]
    written = {}
    rows, counts = user_side.gather(candidates, heard, written.__setitem__)
    assert counts == {
        "common-voice, kept": 1,
        "common-voice, not heard": 1,
        "reazonspeech, kept": 1,
        "reazonspeech, length": 1,
    }
    assert rows == [
        {"file": "clips/000000.wav", "source": "common-voice", "voice": "cv-00003", "text": SENTENCE}
        | {"speech": [0.15, 3.15]},
        {"file": "clips/000001.wav", "source": "reazonspeech", "voice": "rs-9876543210", "text": SENTENCE}
        | {"speech": [0.15, 3.15]},
    ]
    clip = written["clips/000000.wav"]
    assert list(written) == ["clips/000000.wav", "clips/000001.wav"] and len(clip) == round(3.3 * 24000)
    assert augment.speech_dbfs(clip) == pytest.approx(user_side.LEVEL, abs=0.01)
    early = [{"heard": SENTENCE, "words": [["きのう", 0.05, 3.0]]}]  # speech from the start of the clip
    rows, _ = user_side.gather(candidates[:1], early, written.__setitem__)
    assert rows[0]["speech"] == [0.05, 3.0] and len(written["clips/000000.wav"]) == round(3.15 * 24000)


def codes(waves) -> list[np.ndarray]:
    """In the place of the codec: the code of a frame grows with its largest sample."""
    return [
        np.repeat(np.rint(1000 * np.abs(wave).reshape(-1, SAMPLES).max(axis=1))[:, None], 8, axis=1) for wave in waves
    ]


def synthetic(tmp_path) -> list[dict]:
    """Two records of the synthetic pipeline with their two channels as `audio`."""
    _, _, dialogues, found, words, spans = run(tmp_path)
    args = (dialogues, "a000", found, words, spans, read, CFG, SPEC, stream)
    return records.build(*args, lambda user, agent: (user, agent), {"audio": "M1-08/run"}, TOKENS)[0]


def test_processed_changes_the_users_channel_and_nothing_else(tmp_path):
    plain = synthetic(tmp_path)
    args = ("M1-08/run", 0, PROCESSED, lambda audio: audio, lambda user, agent: (user, agent), codes)
    made = list(user_side.processed(plain, *args))
    assert len(made) == len(plain) == 2
    for (new, (before, after)), old in zip(made, plain, strict=True):
        assert all(np.array_equal(new[name], old[name]) for name in ("agent_codes", "fed", "label", "cls"))
        assert new["user_codes"].shape == old["user_codes"].shape and not np.array_equal(
            new["user_codes"], old["user_codes"]
        )
        chain = json.loads(new["meta"].gen["user_side"])
        assert chain == augment.draw(user_side.number_of(0, "M1-08/run", old["meta"].id), PROCESSED)
        assert new["meta"] == dataclasses.replace(
            old["meta"], gen=old["meta"].gen | {"user_side": json.dumps(chain), "source": "M1-08/run"}
        )
        user, agent = new["audio"]
        assert np.array_equal(agent, old["audio"][1]) and len(user) == len(old["audio"][0])
        assert np.array_equal(new["user_codes"], codes([user])[0])  # the codes are those of the stored channel
        first = old["meta"].events[0]
        assert len(before) == len(after) == (first["end_f"] + 1 - first["start_f"]) * SAMPLES
        assert np.array_equal(before, old["audio"][0][first["start_f"] * SAMPLES :][: len(before)])
        assert not replay(new["label"], new["fed"], SPEC)
    again = list(user_side.processed(plain, *args))
    assert all(np.array_equal(one[0]["user_codes"], two[0]["user_codes"]) for one, two in zip(made, again, strict=True))
    other = list(user_side.processed(plain, "M1-08/run", 1, *args[2:]))
    assert other[0][0]["meta"].gen["user_side"] != made[0][0]["meta"].gen["user_side"]
    held = [plain[0] | {"meta": dataclasses.replace(plain[0]["meta"], user_voice="u185")}]
    with pytest.raises(ValueError, match="voices of the evaluation in a training build"):
        list(user_side.processed(held, *args))
    dev = [plain[0] | {"meta": dataclasses.replace(plain[0]["meta"], split="dev")}]
    with pytest.raises(ValueError, match="only training records"):
        list(user_side.processed(dev, *args))


def test_processed_encodes_the_channels_in_calls_of_a_batch(tmp_path):
    plain, calls = synthetic(tmp_path)[:1] * 19, []

    def counted(waves):
        calls.append(len(waves))
        return codes(waves)

    made = list(user_side.processed(plain, "M1-08/run", 0, PROCESSED, lambda a: a, lambda *pcm: b"", counted))
    assert len(made) == 19 and calls == [8, 8, 3]
    calls.clear()
    assert (
        len(list(user_side.processed(plain[:16], "M1-08/run", 0, PROCESSED, lambda a: a, lambda *pcm: b"", counted)))
        == 16
    )
    assert calls == [8, 8]  # no empty call behind whole batches


def exchanges(count, source="common-voice", voice="cv-00007"):
    """`count` exchanges of a recorded speaker: the sentence of a clip, and the reply that the agent's voice said."""
    scripts, clips, found, words, spans = {}, {}, {}, {}, {}
    for number in (f"{n:04d}" for n in range(count)):
        ask = {
            "id": f"{number}-00",
            "role": "user",
            "kind": "statement",
            "display": SENTENCE,
            "reading": "",
            "ids": None,
        }
        reply = {"id": f"{number}-01", "role": "agent", "kind": "statement", "display": "はい、こんにちは。"}
        scripts[number] = [ask, reply | {"reading": "ハイコンニチワ", "ids": [1, 2]}]
        clips[number] = {"file": f"clips/00{number}.wav", "source": source, "voice": voice, "text": SENTENCE}
        clips[number]["speech"] = [0.15, 1.0]
        file = f"run/line/a000/{number}-01.wav"
        found[f"{number}-01"] = {"file": file, "voice": "a000", "passes": True}
        words[file], spans[file] = WORDS["はい、こんにちは。"], SPANS["はい、こんにちは。"]
    return scripts, clips, found, words, spans


def heard(file):
    """A recorded clip of 1.15 s that sounds from 0.15 to 1.0 s, or a reply of the agent (`test_records.read`)."""
    if not file.startswith("clips/"):
        return read(file)
    return np.concatenate([np.zeros(3600), np.full(20400, 0.1), np.zeros(3600)]).astype(np.float32)


def long_heard(file):
    """A recorded clip of 3.8 s that sounds from 0.15 to 3.65 s, or a reply of the agent."""
    if not file.startswith("clips/"):
        return read(file)
    return np.concatenate([np.zeros(3600), np.full(84000, 0.1), np.zeros(3600)]).astype(np.float32)


def built(groups, made, table=REAL, stage=("1b", "2", "3a"), bank=None, draw=0):
    scripts, clips, found, words, spans = made
    pack, gen = lambda user, agent: user, {"audio": "M7-A3/run"}  # noqa: E731
    args = (scripts, clips, "a000", found, words, spans, heard, CFG, table, SPEC, stream, pack, gen, TOKENS, stage)
    return user_side.real(groups, *args, 0, bank, draw)


def test_real_makes_a_training_record_of_a_recorded_clip_and_the_thinkers_reply():
    made = exchanges(3)
    del made[2]["0001-01"]  # the reply of the second exchange did not pass its gates
    found, dropped, kept, kinds = built([["0000"], ["0001"], ["0002"]], made, REAL | {"speed": 0.0})
    assert [one["meta"].id for one in found] == ["d1b-000000", "d1b-000002"] and dropped == {}
    assert kept == ["0000-01", "0002-01"] and kinds == {"d1b-000000": ["chit-chat"], "d1b-000002": ["chit-chat"]}
    one = found[0]
    meta = one["meta"]
    assert (meta.split, meta.user_voice, meta.agent_voice, meta.stage) == (
        "train",
        "cv-00007",
        "a000",
        ["1b", "2", "3a"],
    )
    assert meta.rights_id == "common-voice-27.0-ja" and meta.gen["audio"] == "M7-A3/run"
    chain = json.loads(meta.gen["user_side"])
    assert chain == augment.draw(user_side.number_of(0, "d1b-000000"), REAL) and chain[0]["step"] == "level"
    assert [event["type"] for event in meta.events] == ["user_turn", "agent_turn"]
    turn = meta.events[0]
    assert turn["end_f"] - turn["start_f"] == pytest.approx(0.85 / 0.08, abs=1)  # the speech of the clip
    assert meta.events[1]["se_f"] >= turn["end_f"] and not replay(one["label"], one["fed"], SPEC)
    assert one["user_codes"].shape == one["agent_codes"].shape == (meta.frames, 8)
    assert len(one["audio"]) == meta.frames * SAMPLES and np.abs(one["audio"]).max() <= 1.0
    half = dict(TOKENS) | {2: "い".encode()[:2]}  # a token that ends inside a character
    scripts, clips, replies, words, spans = made
    args = (scripts, clips, "a000", replies, words, spans, heard, CFG, REAL, SPEC, stream, lambda *pcm: b"", {}, half)
    assert user_side.real([["0000"]], *args, ("1b",))[1] == {"d1b-000000": ["its tokens do not spell UTF-8"]}
    reazon = built([["0000"]], exchanges(1, "reazonspeech", "rs-0123456789"))[0][0]["meta"]
    assert (reazon.rights_id, reazon.user_voice, reazon.split) == ("reazonspeech-v2-medium", "rs-0123456789", "train")


def test_real_composes_a_dialogue_of_one_speaker_and_says_a_clip_faster_before_that():
    made = exchanges(4)
    found, dropped, kept, kinds = built([["0002", "0000", "0003"], ["0001"]], made, REAL | {"speed": 1.0}, ("3b",))
    assert [one["meta"].id for one in found] == ["d3b-000000", "d3b-000001"] and dropped == {}
    assert kept == ["0002-01", "0000-01", "0003-01", "0001-01"] and kinds["d3b-000000"] == ["chit-chat"] * 3
    meta = found[0]["meta"]
    assert meta.seed == 0  # the seed of a dialogue of 3b is its number
    assert [event["type"] for event in meta.events] == ["user_turn", "agent_turn"] * 3
    assert (meta.stage, meta.split, meta.user_voice) == (["3b"], "train", "cv-00007")
    speed, *chain = json.loads(meta.gen["user_side"])
    low, high = REAL["speed_rate"]
    assert speed["step"] == "speed" and len(speed["rates"]) == 3 and all(low <= rate <= high for rate in speed["rates"])
    assert chain == augment.draw(user_side.number_of(0, "d3b-000000"), REAL)
    turns = [event for event in meta.events if event["type"] == "user_turn"]
    for turn, rate in zip(turns, speed["rates"], strict=True):
        assert turn["end_f"] - turn["start_f"] == pytest.approx(0.85 / rate / 0.08, abs=1)
    assert not replay(found[0]["label"], found[0]["fed"], SPEC)
    same = built([["0002", "0000", "0003"], ["0001"]], made, REAL | {"speed": 1.0}, ("3b",))[0]
    assert all(np.array_equal(one["user_codes"], two["user_codes"]) for one, two in zip(found, same, strict=True))
    # A second composition draws the speed rates and the chain of the user's channel afresh too.
    again = built([["0002", "0000", "0003"], ["0001"]], made, REAL | {"speed": 1.0}, ("3b",), draw=2)[0][0]["meta"]
    redrawn, *rechain = json.loads(again.gen["user_side"])
    assert rechain == augment.draw(user_side.number_of(2 * records.OFFSET, "d3b-000000"), REAL) != chain
    assert again.id == meta.id and redrawn["rates"] != speed["rates"]
    del made[2]["0000-01"]  # a dialogue ends before the first exchange that cannot be used
    short = built([["0002", "0000", "0003"]], made, REAL, ("3b",))[0][0]["meta"]
    assert [event["type"] for event in short.events] == ["user_turn", "agent_turn"]


def test_a_recorded_turn_that_ends_on_a_continuing_word_has_the_delay_of_a_trailing_one(monkeypatch):
    made, asked = exchanges(2), []
    made[0]["0001"][0] = made[0]["0001"][0] | {"display": "駅まで歩いて行ったんですけど。"}
    made[0]["0000"][0] = made[0]["0000"][0] | {"display": "こんにちは。"}  # a greeting ends clear, though in は
    turns = user_side.real_records.turns
    monkeypatch.setattr(user_side.real_records, "turns", lambda rows, *rest: asked.append(rows) or turns(rows, *rest))
    built([["0000", "0001"]], made, REAL, ("3b",))
    assert [row["kind"] for row in asked[0]] == ["statement", "statement", "trailing", "statement"]


@pytest.mark.parametrize("rate", [0.9, 1.1])
def test_a_recorded_pause_is_held_at_the_speed_of_its_clip_inside_the_turn_on_pad_targets(rate):
    scripts, clips, found, words, spans = exchanges(3, "jchat", "jc-000001")
    for number, pause in (("0000", [1.0, 3.0]), ("0001", [3.0, 3.75])):  # the second runs behind the speech
        clips[number] |= {"speech": [0.15, 3.65], "pause": pause}
    clips["0002"] |= {"speech": [0.15, 3.65], "source": "common-voice", "voice": "cv-00007"}  # no pause stored
    table = REAL | {"speed": 1.0, "speed_rate": [rate] * 2}
    pack, gen = lambda user, agent: user, {"audio": "M7-A3/run"}  # noqa: E731
    args = (scripts, clips, "a000", found, words, spans, long_heard, CFG, table, SPEC, stream, pack, gen, TOKENS)
    made, dropped, _, _ = user_side.real([["0000"], ["0001"], ["0002"]], *args, ("3b",), 0, None, 0)
    assert [one["meta"].id for one in made] == ["d3b-000000", "d3b-000001", "d3b-000002"] and dropped == {}
    (inside, behind, plain) = (one["meta"].events[0] for one in made)
    ((first, last),) = inside["pause"]
    assert abs(last - first - 2.0 / rate / 0.08) <= 1 and abs(last - first - 2.0 / 0.08) > 1  # the scaled pause
    assert abs(first - inside["start_f"] - 0.85 / rate / 0.08) <= 1
    ((first, last),) = behind["pause"]
    assert last == behind["end_f"] and abs(last - first - 0.65 / rate / 0.08) <= 1  # cut at the turn's end
    assert plain["pause"] == []
    for one, event in zip(made, (inside, behind, plain), strict=True):
        label = np.asarray(one["label"])
        for first, last in event["pause"]:  # the agent waits through the user's pause
            assert (label[first:last] == SPEC.pad).all()
        assert not np.isin(label[event["start_f"] : event["end_f"]], [SPEC.se, SPEC.ss]).any()


def test_each_turn_of_a_recorded_dialogue_holds_the_pause_of_its_own_clip_at_its_own_speed():
    scripts, clips, found, words, spans = exchanges(2, "jchat", "jc-000001")
    pauses = {"0000": [1.0, 1.5], "0001": [2.0, 3.0]}
    for number, pause in pauses.items():
        clips[number] |= {"speech": [0.15, 3.65], "pause": pause}
    table = REAL | {"speed": 1.0, "speed_rate": [0.85, 1.15]}
    pack, gen = lambda user, agent: user, {"audio": "M7-A3/run"}  # noqa: E731
    args = (scripts, clips, "a000", found, words, spans, long_heard, CFG, table, SPEC, stream, pack, gen, TOKENS)
    (one,), dropped, _, _ = user_side.real([["0000", "0001"]], *args, ("3b",), 0, None, 0)
    rates = json.loads(one["meta"].gen["user_side"])[0]["rates"]
    assert dropped == {} and abs(rates[0] - rates[1]) > 0.05  # the two turns are said at speeds of their own
    turns = [event for event in one["meta"].events if event["type"] == "user_turn"]
    for event, (start, end), rate in zip(turns, pauses.values(), rates, strict=True):
        ((first, last),) = event["pause"]
        assert abs(first - event["start_f"] - (start - 0.15) / rate / 0.08) <= 1
        assert abs(last - first - (end - start) / rate / 0.08) <= 1


def test_a_quiet_recorded_pause_is_silenced_like_the_outside_of_its_turn_and_a_loud_one_leaves_the_record_whole():
    scripts, clips, found, words, spans = exchanges(2, "jchat", "jc-000001")
    for number in ("0000", "0001"):
        clips[number] |= {"speech": [0.15, 3.65], "pause": [1.0, 3.0]}

    def hear(file):  # the first clip is quiet in its pause, the second sounds all through it
        wave = long_heard(file)
        wave[24000:72000] *= 0.001 if file == clips["0000"]["file"] else 1.0
        return wave

    table = REAL | {"speed": 0.0, "silence": 1.0, "tone": 0.0, "gate": 0.0, "band": 0.0}
    room = CFG | {"room_tone_dbfs": CFG["room_tone_dbfs"] | {"stage3b": [-75.0, -60.0]}}  # 40 dB under the speech
    pack, gen = lambda user, agent: user, {"audio": "M7-A3/run"}  # noqa: E731
    args = (scripts, clips, "a000", found, words, spans, hear, room, table, SPEC, stream, pack, gen, TOKENS)
    made, dropped, _, _ = user_side.real([["0000"], ["0001"]], *args, ("3b",), 0, None, 0)
    assert len(made) == 2 and dropped == {}
    margin = round((augment.MARGIN + augment.RAMP) * augment.RATE)
    for one, quiet in zip(made, (True, False), strict=True):
        turn = one["meta"].events[0]
        ((first, last),) = turn["pause"]
        inside = one["audio"][(first + 1) * SAMPLES + margin : last * SAMPLES - margin]  # first: the word's end
        assert not inside.any() if quiet else inside.all()
        steps = [step["step"] for step in json.loads(one["meta"].gen["user_side"])]
        assert ("silence" in steps) == quiet  # no zeros behind the turn's end either, which would mark it
        assert one["audio"][turn["start_f"] * SAMPLES : (first + 1) * SAMPLES].all()  # the speech on either side
        assert one["audio"][last * SAMPLES : (turn["end_f"] + 1) * SAMPLES].all()


def test_a_real_voice_says_backchannels_of_its_own_recordings_only_and_in_a_composition_of_its_own(monkeypatch):
    bank = {"jc-0000000001": [["うん", "clips/bc/000001.wav"]], "jc-0000000002": [["はい", "clips/bc/000002.wav"]]}
    assert user_side.own(bank, "jc-0000000001") == [["うん", "clips/bc/000001.wav"]]
    assert user_side.own(bank, "jc-0000000003") == [] == user_side.own(bank, "cv-00007")
    for voice, rows in (
        ("jc-0000000003", [["うん", "M1-04/run/bc/u000/ub01.wav"]]),  # a designed clip
        ("jc-0000000003", [["はい", "clips/bc/000002.wav"]]),  # a clip of another speaker
        ("cv-00007", [["うん", "clips/bc/000003.wav"]]),  # Common Voice has no clips of its own
    ):
        with pytest.raises(ValueError, match=f"not the own recordings of {voice}"):
            user_side.own(bank | {voice: rows}, voice)
    with pytest.raises(ValueError, match="not the own recordings of cv-00007"):  # the composer refuses it
        built([["0000"]], exchanges(1), REAL, ("4a",), {"cv-00007": [["うん", "M1-04/run/bc/u000/ub01.wav"]]})
    given, record = [], user_side.real_records.record
    monkeypatch.setattr(user_side.real_records, "record", lambda *a: given.append(a[10]) or record(*a))
    made = exchanges(3, "jchat", "jc-0000000001")
    found, dropped, kept, kinds = built([["0000", "0001", "0002"]], made, REAL, ("4a", "4b"), bank, 1)
    meta = found[0]["meta"]
    assert (meta.id, meta.stage, meta.seed, meta.user_voice) == ("d4a-000000", ["4a", "4b"], 10**7, "jc-0000000001")
    assert meta.gen["draw"] == "1"  # composed apart from the dialogue of 3b
    assert meta.gen["overlap_s"] == ",".join(map(str, CFG["barge_in"]["overlap_s"]))  # a barge-in's overlap
    assert CFG["room_tone_dbfs"]["stage4a"][0] <= meta.noise_dbfs <= CFG["room_tone_dbfs"]["stage4a"][1]
    (item, clip), *others = given[0]["u"]
    assert given[0]["a"] == [] and item == "うん" and np.array_equal(clip, heard("clips/bc/000001.wav")) and not others
    assert kinds == {"d4a-000000": ["chit-chat"] * 3} and dropped == {}
    given.clear()
    assert built([["0000"]], made, REAL, ("4a",))[0] and given == [None]  # no bank, none laid


def test_a_record_of_a_designed_voice_keeps_its_split_and_its_rights(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    said = records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)
    with stream() as step:
        args = ("d3b-000000", said, 0, ("a000", "u185"), CFG, SPEC, step, lambda *pcm: b"", {"audio": "run"})
        plain = records.record(*args)
        quiet = records.record(*args, line=lambda wave, events: (0.5 * wave, [{"step": "half"}]))
        other = records.record(*args, recorded=("train", "common-voice-27.0-ja"))
    assert (plain["meta"].split, plain["meta"].rights_id, plain["meta"].gen) == (
        "dev",
        records.RIGHTS,
        {"audio": "run"},
    )
    assert quiet["meta"].gen == {"audio": "run", "user_side": '[{"step": "half"}]'}
    assert np.array_equal(quiet["agent_codes"], plain["agent_codes"])
    assert not np.array_equal(quiet["user_codes"], plain["user_codes"])
    assert (other["meta"].split, other["meta"].rights_id) == ("train", "common-voice-27.0-ja")


def test_a_part_is_written_once_read_back_and_checked_for_held_out_voices(tmp_path):
    from test_shards import TEST, record

    def make(numbers, voice="u001"):
        made = [record(f"d3b-{n:06d}", 12) for n in range(3)]
        made = [one | {"meta": dataclasses.replace(one["meta"], user_voice=voice)} for one in made]
        numbers["ids"] = [one["meta"].id for one in made]
        yield from made

    shard, done = tmp_path / "shards" / "000000.tar", tmp_path / "records.json"
    assert user_side.part(shard, done, make, TEST) == {"ids": ["d3b-000000", "d3b-000001", "d3b-000002"], "back": 3}
    assert user_side.part(shard, done, lambda numbers: 1 / 0, TEST)["back"] == 3  # a finished part is not made again
    with pytest.raises(ValueError, match="held-out voices in training data: u185"):
        user_side.part(tmp_path / "x.tar", tmp_path / "x.json", lambda numbers: make(numbers, "u185"), TEST)
    assert not (tmp_path / "x.json").exists()


def test_real_numbers_the_dialogues_of_a_part_after_those_before_it():
    found = built([["0000", "0001", "0002"]], exchanges(3), REAL, ("3b",))[0]
    later = user_side.real(
        [["0000", "0001", "0002"]],
        *exchanges(3)[:2],
        "a000",
        *exchanges(3)[2:],
        heard,
        CFG,
        REAL,
        SPEC,
        stream,
        lambda user, agent: user,
        {},
        TOKENS,
        ("3b",),
        400,
    )[0]
    assert found[0]["meta"].id == "d3b-000000" and later[0]["meta"].id == "d3b-000400"


def test_a_dialogue_of_one_exchange_is_numbered_by_its_place_and_a_single_turn_by_its_exchange():
    found, _, _, kinds = built([["0000", "0001"], ["0002"], ["0003", "0004"]], exchanges(5), REAL, ("3b",))
    assert [one["meta"].id for one in found] == ["d3b-000000", "d3b-000001", "d3b-000002"] and len(kinds) == 3
    assert [one["meta"].seed for one in found] == [0, 1, 2]  # `real --fewest 1`: no two records share a name
    single = built([["0002"]], exchanges(3))[0][0]["meta"]
    assert single.id == "d1b-000002"  # `held_records` and `replied_from` read the exchange of a d1b name


def test_kept_audio_finds_the_user_on_channel_0_at_24_khz():
    from test_shards import record

    one = record("d1b-000000", 10)
    one["meta"] = dataclasses.replace(
        one["meta"], events=[{"type": "user_turn", "start_f": 2, "end_f": 5}], heard_tokens={}
    )
    samples = np.zeros((10 * SAMPLES, 2), np.float32)
    samples[2 * SAMPLES : 6 * SAMPLES, 0] = 0.1
    one["audio"] = b"flac"
    assert user_side.kept_audio(one, lambda audio: (24000, samples)) == dict.fromkeys(
        ("audio", "rate", "length", "user"), True
    )
    swapped = user_side.kept_audio(one, lambda audio: (16000, samples[:, ::-1][:-1]))
    assert swapped == {"audio": True, "rate": False, "length": False, "user": False}
    assert not user_side.kept_audio(one | {"audio": None}, None)["audio"]


def test_held_records_finds_the_records_that_may_speak_a_clip_that_an_evaluation_keeps():
    stored = [{"file": f"clips/{n:06d}.wav", "voice": f"cv-{n % 3}"} for n in range(10)]
    manifest = [["d1b-000000", "train", "cv-2"], ["d1b-000003", "train", "cv-2"], ["d1b-000004", "train", "cv-0"]]
    held = {"clips/000005.wav", "clips/000003.wav"}
    assert user_side.held_records(manifest, stored, 2, held) == {"d1b-000003"}  # the clip 2 + 3
    dialogues = [["d3b-000000", "train", "cv-0"], ["d3b-000001", "train", "cv-1"], ["d3b-000002", "train", "cv-2"]]
    assert user_side.held_records(dialogues, stored, 2, held) == {"d3b-000000", "d3b-000002"}  # their speakers


def test_processed_keeps_the_agents_echo_off_the_voice_step(tmp_path):
    plain = synthetic(tmp_path)[:1]
    echoed = [plain[0] | {"meta": dataclasses.replace(plain[0]["meta"], gen=plain[0]["meta"].gen | {"echo": "{}"})}]
    table = PROCESSED | {"voice": 1.0}
    args = ("M1-08/run", 0, table, lambda audio: audio, lambda user, agent: (user, agent), codes)
    (new, _), (old, _) = (next(user_side.processed(records, *args)) for records in (echoed, plain))
    drawn = augment.draw(user_side.number_of(0, "M1-08/run", plain[0]["meta"].id), table)
    assert json.loads(old["meta"].gen["user_side"]) == drawn and drawn[0]["step"] == "voice"
    assert json.loads(new["meta"].gen["user_side"]) == drawn[1:]  # the same chain without `voice`


def paused(tmp_path) -> list[dict]:
    """The records of `synthetic` with a pause of 0.48 s in the second turn of the user: quiet in the first record
    (its channel there a thousandth as loud), as loud as the speech in the second."""
    made = []
    for one, gain in zip(synthetic(tmp_path), (0.001, 1.0), strict=True):
        events = [dict(event) for event in one["meta"].events]
        turn = [event for event in events if event["type"] == "user_turn"][1]
        turn["pause"] = [[turn["start_f"] + 3, turn["start_f"] + 9]]
        user = one["audio"][0].copy()
        user[(turn["start_f"] + 3) * SAMPLES : (turn["start_f"] + 9) * SAMPLES] *= gain
        made.append(one | {"meta": dataclasses.replace(one["meta"], events=events), "audio": (user, one["audio"][1])})
    return made


@pytest.mark.parametrize("silence", [1.0, 0.0])
def test_processed_silences_a_quiet_pause_of_a_turn_and_leaves_out_the_step_in_a_record_with_a_loud_one(
    tmp_path, silence
):
    records, margin, ramp = paused(tmp_path), round(augment.MARGIN * augment.RATE), round(augment.RAMP * augment.RATE)
    table = PROCESSED | {"silence": silence, "voice": 0.0, "tone": 0.0, "gate": 0.0, "band": 0.0}
    args = ("M1-08/run", 0, table, lambda audio: audio, lambda user, agent: (user, agent), codes)
    for (new, _), old, quiet in zip(user_side.processed(records, *args), records, (True, False), strict=True):
        seed, events = user_side.number_of(0, "M1-08/run", old["meta"].id), old["meta"].events
        drawn = augment.draw(seed, table)
        assert ("silence" in [step["step"] for step in drawn]) == bool(silence)
        chain = drawn if quiet else [step for step in drawn if step["step"] != "silence"]  # no zeros behind its end
        before = augment.apply(old["audio"][0], chain, user_side.spans(events), seed)  # the turns whole
        assert json.loads(new["meta"].gen["user_side"]) == chain
        assert new["meta"].events == events and new["label"] == old["label"]
        ((first, last),) = [event for event in events if event["type"] == "user_turn"][1]["pause"]
        start, stop, user = (first + 1) * SAMPLES + margin, last * SAMPLES - margin, new["audio"][0]  # silenced
        if quiet and silence:
            assert not user[start + ramp : stop - ramp].any() and before[start + ramp : stop - ramp].all()
            assert np.array_equal(user[: start - ramp], before[: start - ramp])  # the speech before the pause
            assert np.array_equal(user[stop + ramp :], before[stop + ramp :])  # and behind it
        else:
            assert np.array_equal(user, before)


def test_processed_judges_a_pause_on_the_users_channel_before_its_chain(tmp_path):
    (one,) = paused(tmp_path)[:1]  # with noise in the quiet pause: not quiet before the chain, quiet behind a gate
    user = (one["audio"][0] + 0.011 * np.random.default_rng(0).standard_normal(len(one["audio"][0]))).astype(np.float32)
    one, events = one | {"audio": (user, one["audio"][1])}, one["meta"].events
    table = PROCESSED | {"silence": 1.0, "gate": 1.0, "voice": 0.0, "tone": 0.0, "band": 0.0}
    args = ("M1-08/run", 0, table, lambda audio: audio, lambda user, agent: (user, agent), codes)
    ((new, _),) = user_side.processed([one], *args)
    seed = user_side.number_of(0, "M1-08/run", one["meta"].id)
    assert user_side.quiet_pauses(events, user) is None
    chain = [step for step in augment.draw(seed, table) if step["step"] != "silence"]  # the record's pause sounds
    assert json.loads(new["meta"].gen["user_side"]) == chain
    assert np.array_equal(new["audio"][0], augment.apply(user, chain, user_side.spans(events), seed))
