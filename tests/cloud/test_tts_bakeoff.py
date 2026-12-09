"""Tests of the TTS bake-off: the 200 sentences, the plan of a run, the two jobs with stand-ins for the checkpoints,
the numbers of a clip, the tables, and `scripts/tts_bakeoff.py` without a provider.
"""

import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.cloud import tts_bakeoff, volume
from saplex.datagen import tts
from saplex.text import charset
from saplex.text.kana import count_morae, to_kana

ROOT = Path(__file__).resolve().parents[2]
ROWS = tts_bakeoff.sentences(ROOT / "tests" / "fixtures" / "tts_sentences.tsv")
BY_ID = {row["id"]: row for row in ROWS}
HARD = [row for row in ROWS if row["kind"] not in ("plain", "kana")]

# The 200 sentences.


def test_the_fixture_has_200_distinct_sentences_and_100_of_them_are_hard():
    kinds = {"plain": 80, "kana": 20, "counter": 25, "date": 15, "number": 15, "name": 15, "homograph": 20}
    assert Counter(row["kind"] for row in ROWS) == kinds | {"accent": 10}
    assert len({row["id"] for row in ROWS}) == len({row["display"] for row in ROWS}) == 200
    assert len(HARD) == 100 and all(row["reading"] and row["target"] and row["yomi"] for row in HARD)
    assert not any(row["reading"] or row["target"] or row["yomi"] for row in ROWS if row["kind"] == "plain")


def test_every_text_that_the_tts_is_given_has_allowed_characters_only_and_ends_a_sentence():
    for row in ROWS:  # docs/decisions/0015-zero-in-charset.md: 一一〇番 is allowed, a digit or a letter is not
        for text in (row["display"], tts_bakeoff.spoken(row, "kana")):
            assert charset.is_allowed_text(text) and text[-1] in "。？！", row["id"]
    assert tts_bakeoff.spoken(BY_ID["h041"], "icl") == "警察は一一〇番です。"
    assert tts_bakeoff.spoken(BY_ID["h041"], "kana") == "警察はひゃくとおばんです。"
    assert tts_bakeoff.spoken(BY_ID["p001"], "kana") == BY_ID["p001"]["display"]


def test_every_sentence_has_10_to_60_morae_and_a_limit_far_below_the_one_of_the_checkpoints():
    morae = [count_morae(tts_bakeoff.said(row)) for row in ROWS]
    assert (min(morae), max(morae)) == (11, 51)
    assert max(map(tts.frame_limit, morae)) == 184  # 14.7 s; the checkpoints set 8,192 frames


def test_a_kana_only_sentence_has_no_kanji_and_its_reading_has_the_morae_of_its_text():
    for row in (row for row in ROWS if row["kind"] == "kana"):
        assert set(row["display"]) <= charset.KANA | set("ー、。"), row["id"]
        assert set(row["reading"]) <= charset.KANA | {"ー"}, row["id"]
        assert count_morae(row["reading"]) == count_morae(row["display"]), row["id"]
    # The dictionary does not read every kana text: here it takes き for a symbol and gives it no reading.
    assert to_kana("きをつけてくださいね。") == "オツケテクダサイネ"
    assert tts_bakeoff.said(BY_ID["k020"]).endswith("キオツケテクダサイネ")


def test_the_reading_of_a_hard_sentence_is_the_dictionary_reading_outside_its_target():
    for row in HARD:
        before, _, rest = row["reading"].partition("[")
        target, _, after = rest.partition("]")
        assert row["display"].count(row["target"]) == 1 and target, row["id"]
        assert set(before + target + after) <= charset.KANA | {"ー"}, row["id"]
        dictionary = to_kana(row["display"])
        assert dictionary.startswith(before) and dictionary.endswith(after), row["id"]
        assert count_morae(target) == count_morae(row["yomi"]), row["id"]  # the same reading in the two spellings
        assert tts_bakeoff.said(row) == before + target + after
    # What a recognizer that writes kanji cannot show: the dictionary reads 46 of the 100 targets otherwise.
    assert sum(to_kana(row["display"]) != tts_bakeoff.said(row) for row in HARD) == 46
    assert (
        tts_bakeoff.said(BY_ID["h001"]) == "エンピツオサンボンクダサイ"
        and to_kana("鉛筆を三本ください。") == "エンピツオサンポンクダサイ"
    )
    assert tts_bakeoff.said(BY_ID["p013"]) == to_kana(BY_ID["p013"]["display"])  # no reading: the dictionary's


# The plan of a run.


def test_plan_of_the_smoke_run_and_of_the_whole_matrix():
    voices, cells = tts_bakeoff.plan(ROWS, 8, 1, 1)
    assert [voice["id"] for voice in voices] == ["af1", "uf1"] and [voice["morae"] for voice in voices] == [20, 27]
    assert voices[0]["description"] == tts_bakeoff.VOICES["af1"] and voices[1]["text"] == tts_bakeoff.REFERENCE["u"]
    assert [voice["seed"] for voice in voices] == [0, 4]  # the place among the ten voices, not among those of the run
    found = [(cell["name"], cell["voice"], cell["icl"], cell["seed"], len(cell["rows"])) for cell in cells]
    assert found == [
        ("icl", "af1", True, 1, 16),
        ("kana", "af1", True, 1, 8),
        ("xvec", "af1", False, 1, 16),
        ("seed2", "af1", True, 2, 8),
        ("seed3", "af1", True, 3, 8),
        ("user", "uf1", True, 1, 4),
    ]
    assert all(cell["rows"] == sorted(cell["rows"], key=lambda row: row["morae"]) for cell in cells)
    assert cells[0]["rows"][0] == {"id": "h001", "text": "鉛筆を三本ください。", "morae": 13}
    assert cells[1]["rows"][0] == {"id": "h001", "text": "鉛筆をさんぼんください。", "morae": 13}
    assert {row["id"] for row in cells[5]["rows"]} <= {row["id"] for row in cells[0]["rows"]}
    assert tts_bakeoff.morae_of(voices, cells) == 1295

    voices, cells = tts_bakeoff.plan(ROWS, *tts_bakeoff.FULL)
    assert [voice["id"] for voice in voices] == ["af1", "am1", "af2", "am2", "uf1", "um1", "uf2", "um2", "uf3", "um3"]
    assert [voice["seed"] for voice in voices] == list(range(10))  # `uf1` has the 4 of the smoke run
    assert Counter(cell["name"] for cell in cells) == dict.fromkeys(("icl", "kana", "xvec", "seed2", "seed3"), 4) | {
        "user": 6
    }
    assert len(voices) + sum(len(cell["rows"]) for cell in cells) == 3110  # 4 x 700 and 6 x 50 clips, 10 references
    assert tts_bakeoff.morae_of(voices, cells) == 66866  # 2.56 hours at 7.25 morae a second
    assert len(tts_bakeoff.plan(ROWS, 1, 1, 1)[1][5]["rows"]) == 1  # a user voice speaks at least one sentence


def test_no_description_and_no_reference_text_has_a_character_outside_the_allowed_set():
    # A Latin word would be tokenized otherwise from a folder than from the hub id (docs/reports/M1-03-tts.md).
    assert all(
        charset.is_allowed_text(text) for text in (*tts_bakeoff.VOICES.values(), *tts_bakeoff.REFERENCE.values())
    )
    assert all(name[0] in tts_bakeoff.REFERENCE and name[0] in tts_bakeoff.BAND for name in tts_bakeoff.VOICES)


def test_verify_compares_the_files_of_the_named_repositories_only(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "MOUNT", str(tmp_path))
    monkeypatch.setattr(volume, "HF_HOME", str(tmp_path / "huggingface"))
    lock = {}
    for repo in (tts_bakeoff.BASE, tts_bakeoff.ASR):
        path = volume.snapshot(repo) / "config.json"
        path.parent.mkdir(parents=True)
        path.write_text(repo, encoding="utf-8")
        record = {"revision": volume.MODELS[repo], "size": len(repo), "sha256": tts_bakeoff.volume.locks.sha256(path)}
        lock[str(path.relative_to(tmp_path))] = record
    (tmp_path / "models.json").write_text(json.dumps(lock), encoding="utf-8")
    tts_bakeoff.verify(tmp_path / "models.json", (tts_bakeoff.BASE, tts_bakeoff.ASR))
    with pytest.raises(RuntimeError, match=f"no record of {tts_bakeoff.DESIGN}"):
        tts_bakeoff.verify(tmp_path / "models.json", (tts_bakeoff.BASE, tts_bakeoff.DESIGN))
    (volume.snapshot(tts_bakeoff.ASR) / "config.json").write_text("other", encoding="utf-8")
    tts_bakeoff.verify(tmp_path / "models.json", (tts_bakeoff.BASE,))  # the changed file is of another repository
    with pytest.raises(RuntimeError, match="config.json"):
        tts_bakeoff.verify(tmp_path / "models.json", (tts_bakeoff.BASE, tts_bakeoff.ASR))


# The two jobs, with stand-ins for the checkpoints.


class Tensor:
    """In the place of the tensor that the speaker encoder returns."""

    def __init__(self, vector):
        self.vector = vector

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.vector


class Design:
    """In the place of the VoiceDesign checkpoint: a silent clip of 40 frames."""

    def __init__(self):
        self.calls = []

    def generate_voice_design(self, text, instruct, language, max_new_tokens):
        self.calls.append((text, instruct, max_new_tokens))
        return [np.zeros(40 * tts.FRAME, np.float32)], tts.RATE


class Base:
    """In the place of the Base checkpoint: a clip has three frames for each character of its text and the value
    `level` in every sample; a text of `endless` runs to the limit."""

    def __init__(self, endless=(), level=lambda: 0.5):
        self.endless, self.level, self.prompts, self.calls = endless, level, [], []
        self.model = SimpleNamespace(extract_speaker_embedding=self.vector)

    @staticmethod
    def vector(audio, sr):
        return Tensor(np.array([1.0, 2 * audio[0]], np.float32))

    def create_voice_clone_prompt(self, ref_audio, ref_text, x_vector_only_mode):
        self.prompts.append((len(ref_audio[0]), ref_text, x_vector_only_mode))
        return ["icl" if ref_text else "xvec"]

    def generate_voice_clone(self, text, language, voice_clone_prompt, non_streaming_mode, max_new_tokens):
        self.calls.append((voice_clone_prompt, text, max_new_tokens))
        frames = [max_new_tokens if one in self.endless else 3 * len(one) for one in text]
        return [np.full(count * tts.FRAME, self.level(), np.float32) for count in frames], tts.RATE


def line(ident, text):
    return {"id": ident, "text": text, "morae": count_morae(to_kana(text))}


VOICES = [
    {"id": "af1", "seed": 0, "description": "落ち着いた声。", "text": tts_bakeoff.REFERENCE["a"], "morae": 20},
    {"id": "uf1", "seed": 4, "description": "明るい声。", "text": tts_bakeoff.REFERENCE["u"], "morae": 27},
]
R1, R2, R3 = line("r1", "はい。"), line("r2", "いいえ。"), line("r3", "そうですね。")  # 2, 3 and 5 morae
CELLS = [
    {"name": "icl", "voice": "af1", "icl": True, "seed": 1, "rows": [R1, R2, R3]},
    {"name": "xvec", "voice": "af1", "icl": False, "seed": 1, "rows": [R1]},
    {"name": "user", "voice": "uf1", "icl": True, "seed": 2, "rows": [R1, R2]},
]


@pytest.fixture
def seeds(monkeypatch):
    found = []
    monkeypatch.setattr(tts, "seed", found.append)
    return found


def test_synthesize_writes_a_reference_for_every_voice_and_the_clips_in_batches(tmp_path, seeds):
    design, base, written, saved = Design(), Base(endless={"そうですね。"}), {}, []

    def save(result):  # what a job that ends here would leave: the batches so far, and no word on the repeat
        saved.append((len(result["clips"]), *result["batches"], result["repeat"]))

    result = tts_bakeoff.synthesize(
        tmp_path, time.time() + 60, design, base, VOICES, CELLS, 2, lambda path, wav: written.update({path: wav}), save
    )
    assert saved == [(4, 1, 4, None), (6, 2, 4, None), (7, 3, 4, None), (8, 4, 4, None)]  # the largest batch first
    files = ["reference/af1/reference.wav", "reference/uf1/reference.wav", "icl/af1/r1.wav", "icl/af1/r2.wav"]
    files += ["user/uf1/r1.wav", "user/uf1/r2.wav", "icl/af1/r3.wav", "xvec/af1/r1.wav"]
    clips = result["clips"]
    assert [clip["file"] for clip in clips] == files and list(written) == [tmp_path / name for name in files]
    assert all((tmp_path / name).parent.is_dir() for name in files)
    # A reference is designed with the seed of its voice and the limit of its 20 or 27 morae.
    assert design.calls == [(VOICES[0]["text"], "落ち着いた声。", 87), (VOICES[1]["text"], "明るい声。", 109)]
    # One prompt for a voice in a mode, from the reference clip of the voice; its text only when it is continued.
    reference = 40 * tts.FRAME
    assert base.prompts == [
        (reference, VOICES[0]["text"], False),
        (reference, VOICES[1]["text"], False),
        (reference, None, True),
    ]
    # Batches of two, each with the limit of its longest row, the largest (clips times limit) first and a batch's
    # seed from its first row whatever the order; the last call makes the first batch again.
    assert base.calls == [
        (["icl"], ["はい。", "いいえ。"], 34),
        (["icl"], ["はい。", "いいえ。"], 34),
        (["icl"], ["そうですね。"], 40),
        (["xvec"], ["はい。"], 31),
        (["icl"], ["はい。", "いいえ。"], 34),
    ]
    assert seeds == [0, 4, 1000, 2000, 1002, 1000, 1000]
    assert [clip["seed"] for clip in clips] == [0, 4, 1000, 1000, 2000, 2000, 1002, 1000]
    assert [(clip["cell"], clip["voice"], clip["row"]) for clip in clips[1:4]] == [
        ("reference", "uf1", "reference"),
        ("icl", "af1", "r1"),
        ("icl", "af1", "r2"),
    ]
    assert [clip["samples"] // tts.FRAME for clip in clips] == [40, 40, 9, 12, 9, 12, 40, 9]
    assert [clip["capped"] for clip in clips] == [False] * 6 + [True, False]  # r3 ran to its 40 frames
    assert [clip["rows"] for clip in clips] == [1, 1, 2, 2, 2, 2, 1, 1]
    assert all(clip["seconds"] >= 0 for clip in clips)
    # The vector of a reference is (1, 0) and that of a clip (1, 1): the cosine is 1 and 0.7071.
    assert [round(clip["similarity"], 4) for clip in clips] == [1.0, 1.0] + [0.7071] * 6
    assert result["batches"] == [4, 4] and result["repeat"] is True
    assert len(written[tmp_path / "icl/af1/r2.wav"]) == 12 * tts.FRAME


def test_synthesize_says_when_the_same_seed_gives_other_samples(tmp_path, seeds):
    levels = iter(np.arange(1, 10) / 10)
    result = tts_bakeoff.synthesize(
        tmp_path, time.time() + 60, Design(), Base(level=lambda: next(levels)), VOICES, CELLS, 2, *[lambda *_: None] * 2
    )
    assert result["repeat"] is False


def test_synthesize_stops_between_two_batches_at_the_deadline_and_keeps_its_clips(tmp_path, seeds, monkeypatch):
    with pytest.raises(TimeoutError):  # no reference is designed after the deadline
        tts_bakeoff.synthesize(tmp_path, time.time() - 1, Design(), Base(), VOICES, CELLS, 2, *[lambda *_: None] * 2)
    assert seeds == []
    deadline, base = time.time() + 60, Base()

    def late():  # the first batch ends after the deadline
        monkeypatch.setattr(time, "time", lambda: deadline + 1)
        return 0.5

    base.level = late
    result = tts_bakeoff.synthesize(tmp_path, deadline, Design(), base, VOICES, CELLS, 2, *[lambda *_: None] * 2)
    assert [clip["file"] for clip in result["clips"][2:]] == ["icl/af1/r1.wav", "icl/af1/r2.wav"]
    assert result["batches"] == [1, 4] and result["repeat"] is None and len(base.calls) == 1


class Ears:
    """In the place of the recognizer and of the aligner: a clip is heard as `heard` says for its length in
    frames, and every character of a text is a word of two frames."""

    def __init__(self, heard):
        self.heard, self.calls = heard, []

    def transcribe(self, audio, language):
        self.calls.append(("transcribe", [len(wav) // tts.FRAME for wav, rate in audio if rate == tts.RATE], language))
        return [SimpleNamespace(text=self.heard[len(wav) // tts.FRAME]) for wav, _ in audio]

    def align(self, audio, text, language):
        self.calls.append(("align", len(audio), text, language))
        word = SimpleNamespace
        return [[word(text=c, start_time=0.16 * k, end_time=0.16 * k + 0.16) for k, c in enumerate(t)] for t in text]


def test_recognize_hears_and_times_the_clips_in_batches(tmp_path):
    clips = [
        {"file": f"icl/af1/{name}.wav", "text": text} for name, text in (("a", "はい"), ("b", "いいえ"), ("c", "ええ"))
    ]
    frames = {"a": 9, "b": 12, "c": 6}
    ears = Ears({9: "はい。", 12: "いいえ", 6: ""})

    def read(path):
        assert path.parent == tmp_path / "icl/af1"
        return np.full(frames[path.stem] * tts.FRAME, 0.1, np.float32)  # -20 dBFS

    rows = tts_bakeoff.recognize(tmp_path, time.time() + 60, ears, ears, clips, 2, read)
    assert ears.calls == [
        ("transcribe", [9, 12], "Japanese"),
        ("align", 2, ["はい", "いいえ"], "Japanese"),
        ("transcribe", [6], "Japanese"),
        ("align", 1, ["ええ"], "Japanese"),
    ]
    level = rows[0].pop("level")
    assert level == pytest.approx(-20.0) and rows[1]["level"] == pytest.approx(-20.0)
    assert rows[0] == {"file": "icl/af1/a.wav", "heard": "はい。", "words": [["は", 0.0, 0.16], ["い", 0.16, 0.32]]} | {
        "before": None  # the first word starts with the clip
    }
    assert [row["heard"] for row in rows] == ["はい。", "いいえ", ""] and len(rows[1]["words"]) == 3
    with pytest.raises(TimeoutError):
        tts_bakeoff.recognize(tmp_path, time.time() - 1, ears, ears, clips, 2, read)
    assert len(ears.calls) == 4  # the deadline is read before every batch


def clip(cell, voice, row, frames, **more):
    made = {
        "file": f"{cell}/{voice}/{row}.wav",
        "cell": cell,
        "voice": voice,
        "row": row,
        "samples": frames * tts.FRAME,
    }
    return made | {"seed": 1000, "capped": False, "similarity": 0.9, "rows": 2, "seconds": 0.5} | more


def test_asked_gives_the_text_that_the_tts_got_and_leaves_out_a_clip_under_half_a_second():
    clips = [clip("icl", "af1", "h001", 30), clip("kana", "af1", "h001", 28), clip("reference", "uf1", "reference", 40)]
    clips += [clip("seed2", "af1", "h001", 6), clip("icl", "af1", "p001", 7)]  # 0.48 s and 0.56 s
    assert tts_bakeoff.asked(ROWS, clips) == [  # the longest first: a batch that does not fit shows at once
        {"file": "reference/uf1/reference.wav", "text": tts_bakeoff.REFERENCE["u"]},
        {"file": "icl/af1/h001.wav", "text": "鉛筆を三本ください。"},
        {"file": "kana/af1/h001.wav", "text": "鉛筆をさんぼんください。"},
        {"file": "icl/af1/p001.wav", "text": BY_ID["p001"]["display"]},
    ]


# The numbers of a clip.

WORDS = [["鉛筆", 0.16, 0.64], ["を", 0.64, 0.8], ["三", 0.8, 1.04], ["本", 1.04, 1.36], ["ください", 1.36, 1.96]]


def numbers(heard, row="h001", frames=30, words=WORDS, **more):
    found = {"heard": heard, "words": words}
    return tts_bakeoff.numbers(BY_ID[row], clip("icl", "af1", row, frames, **more), found)


def test_numbers_of_a_clip_that_is_heard_as_written():
    found = numbers("鉛筆を三本ください。")
    assert (found["file"], found["cell"], found["voice"], found["row"]) == ("icl/af1/h001.wav", "icl", "af1", "h001")
    assert (found["kind"], found["morae"], found["similarity"], found["capped"]) == ("counter", 13, 0.9, False)
    # The transcript has the kanji, and the dictionary reads them サンポン: one of 13 kana is counted wrong although
    # nothing says that the clip is. A clip that says さんほん and is written 三本 has the same numbers.
    assert (found["kana"], found["dictionary"], found["written"]) == ((1, 13), (0, 13), (0, 9))
    assert (found["spelled"], found["read"]) == (True, False)
    assert (found["begins"], found["ends"], found["short"], found["empty"], found["digits"]) == (
        True,
        True,
        False,
        False,
        False,
    )
    assert found["passes"]  # 1 of 13 is 0.077, under the 0.10 of an agent voice
    assert found["seconds"] == pytest.approx(2.4) and (found["span"], found["speech"]) == pytest.approx((1.8, 1.8))
    assert found["rate"] == pytest.approx(13 / 1.8) and found["drift"] is None  # under 30 morae
    assert (found["lead"], found["tail"]) == (0.16, pytest.approx(0.44))


def test_numbers_see_a_reading_only_where_the_recognizer_writes_kana():
    found = numbers("えんぴつをさんぼんください。")
    assert (found["kana"], found["dictionary"], found["written"]) == ((0, 13), (1, 13), (8, 9))
    assert (found["spelled"], found["read"]) == (False, True)
    found = numbers("えんぴつをさんほんください。")  # a wrong reading, written in kana
    assert found["kana"] == (1, 13) and (found["spelled"], found["read"]) == (False, False)


def test_numbers_read_a_digit_of_the_recognizer_as_its_number_and_say_so():
    found = numbers("鉛筆を3本ください。")
    assert found["digits"] and found["kana"] == (1, 13) and found["passes"]  # as 三本, which the dictionary reads
    assert (found["spelled"], found["read"]) == (False, False) and found["written"] == (1, 9)
    assert numbers("鉛筆を12,000本ください。")["kana"] == numbers("鉛筆を一万二千本ください。")["kana"]


def test_numbers_of_clips_that_do_not_pass():
    assert not numbers("鉛筆を三本").pop("ends") and not numbers("鉛筆を三本")["passes"]
    assert numbers("鉛筆を三本")["problems"] == ["kana CER above the gate", "its end is not heard"]
    long = {"heard": "鉛筆を三本くださーい。", "words": WORDS, "level": -20.0, "before": -30.0}  # a longer vowel
    found = tts_bakeoff.numbers(BY_ID["h001"], clip("icl", "af1", "h001", 30), long)
    assert found["ends"] and found["problems"] == ["sound before its first word"] and found["level"] == -20.0
    assert not numbers("本ください。")["begins"]
    assert not numbers("鉛筆を三本ください。", capped=True)["passes"]
    short = numbers("鉛筆を三本ください。", frames=16)  # 1.28 s for 13 morae: more than 10 morae a second
    assert short["short"] and not short["passes"]
    user = tts_bakeoff.numbers(
        BY_ID["h001"], clip("user", "uf1", "h001", 30), {"heard": "鉛筆を三本下さい", "words": WORDS}
    )
    assert user["written"] == (2, 9) and user["kana"] == (1, 13) and user["passes"]
    assert numbers("鉛筆を三本もください。")["kana"] == (2, 13)  # 0.154: above the 0.10 of an agent voice
    assert not numbers("鉛筆を三本もください。")["passes"]
    two = {"heard": "鉛筆を三本もください。", "words": WORDS}
    assert tts_bakeoff.numbers(BY_ID["h001"], clip("user", "uf1", "h001", 30), two)[
        "passes"
    ]  # under the 0.20 of a user


def test_numbers_of_a_clip_that_was_not_sent_to_the_recognizer():
    found = tts_bakeoff.numbers(BY_ID["h001"], clip("icl", "af1", "h001", 2), None)
    assert found["empty"] and found["kana"] == (13, 13) and found["written"] == (9, 9) and not found["passes"]
    assert (found["rate"], found["drift"], found["lead"], found["tail"], found["speech"]) == (None, None, None, None, 0)
    assert (found["begins"], found["ends"], found["spelled"], found["read"]) == (False, False, False, False)


def test_numbers_of_a_plain_sentence_and_of_a_reference_have_no_target():
    text = BY_ID["p001"]["display"]  # 37 morae
    words = [
        [c, 0.08 * k, 0.08 * k + 0.08]
        for k, c in enumerate("そうですね今日はよく晴れているので散歩に出かけるのもいいと思いますよ")
    ]
    found = tts_bakeoff.numbers(BY_ID["p001"], clip("icl", "af1", "p001", 60), {"heard": text, "words": words})
    assert found["kana"] == found["dictionary"] == (0, 37) and (found["spelled"], found["read"]) == (None, None)
    assert found["drift"] is not None and found["kind"] == "plain"
    reference = clip("reference", "uf1", "reference", 40)
    found = tts_bakeoff.numbers(tts_bakeoff.sentence(BY_ID, reference), reference, {"heard": "すみません", "words": []})
    assert found["kind"] == "reference" and found["kana"] == (23, 28) and found["spelled"] is None


def test_drift_compares_the_two_halves_of_the_morae():
    words = [["ねこ", 0.0, 0.4], ["が", 0.4, 0.6], ["いる", 0.6, 0.8]]  # 3 morae in 0.6 s, then 2 in 0.2 s
    assert tts_bakeoff.drift(words) == pytest.approx(2.0)
    assert tts_bakeoff.drift([["ねこ", 0.0, 0.4], ["が", 0.4, 0.6], ["いる", 0.8, 1.2]]) == pytest.approx(1.0)
    # A pause counts for neither half: 3 morae in 0.4 + 0.2 s, then 2 in 0.4 s.
    assert tts_bakeoff.drift([["ねこ", 0.0, 0.4], ["が", 1.0, 1.2], ["いる", 1.2, 1.6]]) == pytest.approx(1.0)
    assert tts_bakeoff.drift(words[:1]) is None and tts_bakeoff.drift([["ねこ", 0.0, 0.0], ["が", 0.4, 0.6]]) is None


# The tables.


def found_row(**changes):
    """What `numbers` returns for a clip of 20 morae in 2.5 s of speech that is heard without an error."""
    row = {"file": "icl/af1/p001.wav", "cell": "icl", "voice": "af1", "row": "p001", "kind": "plain", "capped": False}
    row |= {"similarity": 0.9, "kana": (0, 20), "dictionary": (0, 20), "written": (0, 15), "empty": False}
    row |= {"digits": False, "begins": True, "ends": True, "short": False, "passes": True, "morae": 20, "seconds": 3.0}
    row |= {
        "span": 3.0,
        "speech": 2.5,
        "rate": 8.0,
        "drift": None,
        "lead": 0.16,
        "tail": 0.32,
        "spelled": None,
        "read": None,
    }
    return row | changes


def test_summary_of_a_group_of_clips():
    found = [found_row() for _ in range(18)]
    found.append(found_row(kana=(3, 20), capped=True, passes=False, ends=False, speech=2.8, rate=20 / 2.8, drift=1.1))
    found.append(
        found_row(kana=(10, 20), dictionary=(8, 20), written=(9, 15), digits=True, passes=False, similarity=0.5)
    )
    found[-1] |= {"rate": None, "speech": 0.0, "lead": None, "tail": None, "spelled": True, "read": False}
    found[0] |= {"spelled": False, "read": False, "lead": 0.4, "tail": 0.08, "drift": 0.9}
    found[1] |= {"spelled": False, "read": True}
    out = tts_bakeoff.summary(found)
    assert (out["clips"], out["capped"], out["short"], out["empty"], out["digits"]) == (20, 1, 0, 0, 1)
    assert (out["kana"], out["dictionary"], out["written"]) == ("0.033", "0.020", "0.030")  # 13, 8 of 400; 9 of 300
    assert (out["median"], out["p95"], out["above"]) == ("0.000", "0.150", "2 (10.0%) / 1 (5.0%)")
    assert (out["begins"], out["ends"], out["passes"]) == ("20 (100.0%)", "19 (95.0%)", "18 (90.0%)")
    assert (out["targets"], out["spelled"], out["read"], out["neither"]) == (3, 1, 1, 1)
    # 19 clips have word times: 380 morae in 18 x 2.5 + 2.8 s. A rate of 8.0 lies outside the 7.0 to 7.5 of an agent.
    assert (out["timed"], out["rate"], out["paused"], out["band"]) == (19, "7.95", "6.67", "1 (5.3%)")
    assert out["spread"] == "8.00 / 0.19" and out["drift"] == "1.00 (2)"
    assert (out["lead"], out["tail"]) == ("0.16 / 0.40", "0.32 / 0.32")
    assert (out["similarity"], out["least"]) == ("0.880", "0.500")
    users = tts_bakeoff.summary([found_row(voice="uf1"), found_row(voice="uf1", rate=9.6)])
    assert users["band"] == "1 (50.0%)" and users["drift"] == "- (0)"  # 6.5 to 9.5 for a user
    none = tts_bakeoff.summary([found_row(rate=None)])
    assert (none["timed"], none["rate"], none["paused"], none["spread"], none["band"]) == (0, *["-"] * 4)


def test_tries_count_the_hard_sentences_that_pass_within_one_two_and_three_seeds():
    def hard(cell, row, passes, voice="af1"):
        return found_row(cell=cell, row=row, voice=voice, passes=passes, spelled=True, read=False)

    found = [hard("icl", "h001", True), hard("seed2", "h001", False), hard("seed3", "h001", False)]
    found += [hard("icl", "h002", False), hard("seed2", "h002", False), hard("seed3", "h002", True)]
    found += [hard("icl", "h003", False), hard("seed2", "h003", True), hard("seed3", "h003", False)]
    found += [hard("icl", "h004", False), hard("seed2", "h004", False), hard("seed3", "h004", False)]
    found += [hard("icl", "h005", True), hard("kana", "h001", False), found_row(cell="icl", passes=False)]
    found += [hard(cell, "h001", True, "am1") for cell in ("icl", "seed2", "seed3")]
    assert tts_bakeoff.tries(found).splitlines()[2:] == [
        "| af1 | 4 | 1 (25.0%) | 2 (50.0%) | 3 (75.0%) |",
        "| am1 | 1 | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) |",
    ]


def test_listening_names_the_accent_sentences_the_worst_ten_and_ten_of_the_rest():
    found = [found_row(row=f"p{k:03}", kana=(k, 100)) for k in range(1, 41)]
    found += [found_row(row=f"h{k:03}", kind="accent", kana=(50, 100)) for k in range(91, 101)]
    found += [found_row(row="p099", cell="xvec"), found_row(row="p001", voice="uf1", cell="user")]
    (only,) = tts_bakeoff.listening(found, "20261203T120000Z").splitlines()
    assert only == (
        "- `modal volume get saplex-runs M1-03/20261203T120000Z/icl/af1/ <folder>`, "
        "accent: h091 h092 h093 h094 h095 h096 h097 h098 h099 h100; "
        "highest kana CER: p040 p039 p038 p037 p036 p035 p034 p033 p032 p031; "
        "spread: p030 p027 p024 p021 p018 p015 p012 p009 p006 p003"
    )


def ran(tmp_path, monkeypatch, count=2, stop=None):
    """What the two jobs return for the plan of `count` sentences of each half, with the stand-ins: every clip is
    heard as its sentence is written. With `stop`, the deadline passes in that batch of the synthesis."""
    monkeypatch.setattr(tts, "seed", lambda number: None)
    voices, cells = tts_bakeoff.plan(ROWS, count, 1, 1)
    nothing = [lambda *_: None] * 2
    deadline, base = time.time() + 60, Base()
    with monkeypatch.context() as clock:

        def level():
            if len(base.calls) == stop:
                clock.setattr(time, "time", lambda: deadline + 1)
            return 0.5

        base.level = level
        made = tts_bakeoff.synthesize(tmp_path, deadline, Design(), base, voices, cells, 16, *nothing)
    made |= {"run": "20261203T120000Z", "gpu": "NVIDIA L4", "peak_bytes": 9 * 2**30, "host_bytes": 6 * 2**30}
    made |= {"versions": {"qwen-tts": "0.1.1", "transformers": "4.57.3", "torch": "2.8.0", "torchaudio": "2.8.0"}}
    for one in made["clips"]:
        one["seconds"] = 0.5
    made["seconds"] = {"verify": 30.0, "load": 60.0, "job": 100.0 + 0.5 * len(made["clips"])}
    asked = tts_bakeoff.asked(ROWS, made["clips"])
    by_file = {one["file"]: one for one in made["clips"]}
    rows = []
    for one in asked:
        sentence = tts_bakeoff.sentence(BY_ID, by_file[one["file"]])
        end = by_file[one["file"]]["samples"] / tts.RATE - 0.24
        rows.append({"file": one["file"], "heard": sentence["display"], "words": [[one["text"], 0.16, end]]})
    heard = {"run": made["run"], "gpu": "NVIDIA L4", "versions": {"qwen-asr": "0.0.6", "transformers": "4.57.6"}}
    heard |= {"seconds": {"verify": 10.0, "load": 20.0, "rows": 0.1 * len(rows), "job": 40.0}, "rows": rows}
    return made, heard


def test_render_and_estimate(tmp_path, monkeypatch):
    made, heard = ran(tmp_path, monkeypatch)
    found = tts_bakeoff.tabulate(ROWS, made["clips"], heard["rows"])
    assert len(found) == len(made["clips"]) == 17 and sum(row["morae"] for row in found) == 422
    # 17 clips of 0.5 s and 100 s outside them; 1.7 s of recognition and 38.3 s outside it. Ten times the morae:
    synthesis, recognition = tts_bakeoff.estimate(made, heard, found, 4220)
    assert (synthesis, recognition) == (pytest.approx(100 + 85), pytest.approx(38.3 + 17))
    text = tts_bakeoff.render(made, heard, found, 1.0572 / 3600, 4220)
    lines = text.splitlines()
    assert lines[0] == (
        "Run `20261203T120000Z`: synthesis on `NVIDIA L4` with qwen-tts 0.1.1, transformers 4.57.3, torch 2.8.0, "
        "torchaudio 2.8.0; recognition on `NVIDIA L4` with qwen-asr 0.0.6, transformers 4.57.6."
    )
    audio = sum(row["seconds"] for row in found)
    assert f"17 clips, {audio:.1f} s of audio in 8.5 s: a real-time factor of {8.5 / audio:.3f}" in lines[2]
    assert (
        "30.0 s for the hashes, 60.0 s for the two loads, 108.5 s in the job ($0.032 at list price). 6 of 6" in lines[2]
    )
    assert "stopped" not in text and "9.00 GiB on the GPU at the peak, 6.00 GiB on the host" in lines[3]
    assert "The first batch made twice with one seed: the same samples." in lines[3]
    assert "1.7 s for 17 clips, 40.0 s in the job ($0.012)." in lines[4]
    heads = [line for line in lines if line.startswith("| Recipe |") or line.startswith("| Voice |")]
    assert [head.split(" | ")[1] for head in heads] == ["Voice", "Voice", "Kind", "Sentences with three tries"]
    assert heads[0].split(" | ")[2:5] == ["Clips", "At the limit", "Too short"] and "| Pass |" in heads[0]
    assert "Morae a second of speech, all clips together | With the pauses" in heads[1] and heads[2].endswith(
        "| Reading in the kana | Neither |"
    )
    groups = [
        line.split(" | ")[:3] for line in lines if line.startswith("| ") and "| af1 |" in line or "| uf1 |" in line
    ]
    assert (
        ["| reference", "af1", "1"] in groups and ["| icl", "af1", "4"] in groups and ["| user", "uf1", "1"] in groups
    )
    kinds = [line.split(" | ")[:2] for line in lines if line.startswith("| kana | ") or line.startswith("| icl | ")]
    assert ["| kana", "counter"] in kinds and ["| icl", "plain"] in kinds and ["| icl", "number"] in kinds
    assert (
        "| af1 | 2 | " in text and "- `modal volume get saplex-runs M1-03/20261203T120000Z/icl/af1/ <folder>`" in text
    )
    assert lines[-1] == (
        "The whole matrix has 4220 morae against the 422 of this run: about 185 s of synthesis and 55 s of "
        "recognition, $0.07 at list price."
    )
    made["batches"], made["repeat"] = [3, 6], None
    text = tts_bakeoff.render(made, heard, found, 1.0572 / 3600)
    assert "3 of 6 batches (stopped at the deadline)" in text and "one seed: not made twice." in text
    assert "The whole matrix" not in text


def test_render_of_a_run_that_was_cut_short_has_no_tries_of_a_voice_without_all_three(tmp_path, monkeypatch):
    for stop in (1, 4):  # the synthesis ends after the first batch of `icl`, and after the batch of `seed2`
        made, heard = ran(tmp_path, monkeypatch, stop=stop)
        assert made["batches"] == [stop, 6] and made["repeat"] is None
        found = tts_bakeoff.tabulate(ROWS, made["clips"], heard["rows"])
        text = tts_bakeoff.render(made, heard, found, 1.0572 / 3600)
        assert f"{stop} of 6 batches (stopped at the deadline)" in text and "| icl | af1 | 4 |" in text
        tried = text.partition("Tries of a hard sentence:\n")[2].partition("To hear")[0]
        assert "| Voice | Sentences with three tries |" in tried and "af1" not in tried


# The script: its two jobs on a temporary directory in the place of the volumes, and what its entry points ask.


@pytest.fixture
def script():
    return pytest.importorskip("tts_bakeoff")  # needs the extra `cloud`, which make setup does not install


@pytest.fixture
def mount(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    return tmp_path


WHERE = {"gpu": "cpu", "peak_bytes": 0, "host_bytes": 2**30, "versions": {"qwen-tts": "0.1.1"}}


def test_the_two_jobs_leave_the_clips_and_what_they_return_on_the_volume(script, mount, monkeypatch, seeds):
    locked, design, base = [], Design(), Base()

    def load(folder):
        assert locked[-1][1] == (tts_bakeoff.DESIGN, tts_bakeoff.BASE)  # compared before anything is loaded
        return {volume.snapshot(tts_bakeoff.DESIGN): design, volume.snapshot(tts_bakeoff.BASE): base}[folder]

    monkeypatch.setattr(script.tts_bakeoff, "verify", lambda lock, repos: locked.append((lock, repos)))
    monkeypatch.setattr(script.tts, "load", load)
    monkeypatch.setattr(script.tts, "environment", lambda: WHERE)
    with pytest.raises(TimeoutError):
        script.synthesize_job.local("run1", time.time() - 1, VOICES, CELLS, 2)
    assert locked == [] and (mount / "M1-03" / "run1" / "attempt-synthesize").exists()  # the attempt is taken

    made = script.synthesize_job.local("run2", time.time() + 60, VOICES, CELLS, 2)
    assert locked == [("/root/locks/models.json", (tts_bakeoff.DESIGN, tts_bakeoff.BASE))]
    assert made["run"] == "run2" and set(made["seconds"]) == {"verify", "load", "job"} and made["batches"] == [4, 4]
    assert made | WHERE == made and len(made["clips"]) == 8
    out = mount / "M1-03" / "run2"
    assert json.loads((out / "synthesis.json").read_text(encoding="utf-8")) == made
    assert len(script.replay.read_wav(out / "icl/af1/r2.wav")) == 12 * tts.FRAME  # mono PCM16 at 24 kHz
    calls = len(base.calls)  # a later start of a finished job makes no batch again: it takes the saved clips
    again = script.synthesize_job.local("run2", time.time() + 60, VOICES, CELLS, 2)
    assert len(base.calls) == calls and again["clips"][2:] == made["clips"][2:]  # the references are made again
    assert again["batches"] == [4, 4] and again["repeat"] is None

    ears = Ears({9: "はい。", 12: "いいえ。"})
    where = {"gpu": "cpu", "versions": {"qwen-asr": "0.0.6"}}
    monkeypatch.setattr(script.tts_bakeoff, "load_ears", lambda: (ears, ears, where))
    clips = [{"file": "icl/af1/r2.wav", "text": "いいえ。"}, {"file": "user/uf1/r1.wav", "text": "はい。"}]
    heard = script.recognize_job.local("run2", "first", time.time() + 60, clips, 2)
    assert locked[-1] == ("/root/locks/models.json", (tts_bakeoff.ASR, tts_bakeoff.ALIGNER))
    assert heard["run"] == "run2" and heard | where == heard
    assert set(heard["seconds"]) == {"verify", "load", "rows", "job"}
    assert [row["heard"] for row in heard["rows"]] == ["いいえ。", "はい。"] and ears.calls[0][1] == [12, 9]
    assert json.loads((out / "recognition.json").read_text(encoding="utf-8")) == heard
    heard_calls = len(ears.calls)  # the provider starts the same input again: the saved result, no new hearing
    assert script.recognize_job.local("run2", "first", time.time() + 60, clips, 2) == heard
    assert len(ears.calls) == heard_calls
    assert script.recognize_job.local("run2", "second", time.time() + 60, clips, 2)["rows"] == heard["rows"]
    with pytest.raises(TimeoutError):
        script.recognize_job.local("run2", "third", time.time() - 1, clips, 2)

    # A job that ends in its third batch (the provider takes a container away) leaves the two before it.
    clone, batches = tts.clone, []

    def taken(*arguments):
        batches.append(arguments)
        if len(batches) == 3:
            raise RuntimeError("taken away")
        return clone(*arguments)

    monkeypatch.setattr(tts, "clone", taken)
    with pytest.raises(RuntimeError, match="taken away"):
        script.synthesize_job.local("run3", time.time() + 60, VOICES, CELLS, 2)
    kept = json.loads((mount / "M1-03" / "run3" / "synthesis.json").read_text(encoding="utf-8"))
    assert (kept["run"], kept["batches"], kept["repeat"], len(kept["clips"])) == ("run3", [2, 4], None, 6)
    assert set(kept["seconds"]) == {"verify", "load", "job"} and kept | WHERE == kept
    # Its next start makes only the two batches left (and the first of them once more for `repeat`).
    monkeypatch.setattr(tts, "clone", clone)
    calls = len(base.calls)
    done = script.synthesize_job.local("run3", time.time() + 60, VOICES, CELLS, 2)
    assert len(base.calls) - calls == 3 and done["batches"] == [4, 4] and done["repeat"] is True
    assert done["clips"][2:6] == kept["clips"][2:] and sorted(c["file"] for c in done["clips"]) == sorted(
        c["file"] for c in made["clips"]
    )


class Job:
    """In the place of a cloud function: it notes what it is asked and returns `result`."""

    object_id = "fc-1"

    def __init__(self, result):
        self.result, self.asked = result, []

    def with_options(self, **options):
        self.asked.append(options)
        return self

    def spawn(self, *arguments):
        self.asked.append(arguments)
        return self

    def get(self):
        return self.result


def test_bakeoff_runs_the_two_jobs_before_one_deadline_and_prints_the_tables(script, tmp_path, monkeypatch, capsys):
    made, heard = ran(tmp_path, monkeypatch)
    first, second = Job(made), Job(heard)
    monkeypatch.setattr(script, "synthesize_job", first)
    monkeypatch.setattr(script, "recognize_job", second)
    before = time.time()
    script.bakeoff.info.raw_f(sentences=2, minutes=20)
    options, (run_id, deadline, voices, cells, batch) = first.asked
    gib = 16 * 1024
    assert options == {"gpu": "L4", "cpu": (4, 4), "memory": (gib, gib), "timeout": 1200}  # the limit is the request
    assert time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(before)) <= run_id
    assert before + 960 <= deadline <= time.time() + 960 and batch == 16  # four fifths of the 20 minutes
    assert (voices, cells) == tts_bakeoff.plan(ROWS, 2, 1, 1)
    options, (run, attempt, limit, clips, batch) = second.asked
    assert options | {"timeout": 0} == first.asked[0] | {"timeout": 0} and 1190 <= options["timeout"] <= 1200
    assert (run, batch) == (made["run"], 16) and limit == pytest.approx(deadline + 240) and attempt >= run_id
    assert clips == tts_bakeoff.asked(ROWS, made["clips"])
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith(": 17 clips, 1.06 USD an hour at list price, at most 0.37 USD for the two jobs")
    assert out[1] == "synthesis: function call fc-1" and out[2].endswith(": function call fc-1")
    assert out[3].startswith("Run `20261203T120000Z`: synthesis on `NVIDIA L4`")
    assert out[-2].startswith("The whole matrix has 66866 morae against the 422 of this run: about ")


def test_bakeoff_without_a_gpu_asks_for_a_host_that_holds_the_checkpoints_in_float32(
    script, tmp_path, monkeypatch, capsys
):
    made, heard = ran(tmp_path, monkeypatch, 1)
    first, second = Job(made), Job(heard)
    monkeypatch.setattr(script, "synthesize_job", first)
    monkeypatch.setattr(script, "recognize_job", second)
    script.bakeoff.info.raw_f(sentences=1, gpu="", minutes=10)
    gib = 32 * 1024
    assert first.asked[0] == {"gpu": None, "cpu": (8, 8), "memory": (gib, gib), "timeout": 600}
    assert second.asked[0] | {"timeout": 600} == first.asked[0]
    assert "0.63 USD an hour at list price, at most 0.12 USD" in capsys.readouterr().out


def test_measure_and_tables_read_what_the_jobs_left_on_the_volume(script, tmp_path, monkeypatch, capsys):
    made, heard = ran(tmp_path, monkeypatch)
    kept = {"M1-03/run9/synthesis.json": made, "M1-03/run9/recognition.json": heard}

    def read_file(path):  # the client gives the file in pieces
        data = json.dumps(kept[path], ensure_ascii=False).encode()
        return iter([data[:100], data[100:]])

    job = Job(heard)
    monkeypatch.setattr(script, "runs", SimpleNamespace(read_file=read_file))
    monkeypatch.setattr(script, "recognize_job", job)
    script.measure.info.raw_f(run="run9", minutes=5)
    options, (run, attempt, deadline, clips, batch) = job.asked
    assert options["gpu"] == "L4" and 290 <= options["timeout"] <= 300 and run == made["run"] and batch == 16
    assert clips == tts_bakeoff.asked(ROWS, made["clips"]) and deadline <= time.time() + 300
    measured = capsys.readouterr().out.splitlines()
    assert measured[0] == f"recognition of run {made['run']}, attempt {attempt}: function call fc-1"
    script.tables.info.raw_f(run="run9")
    assert capsys.readouterr().out.splitlines() == measured[1:] and len(job.asked) == 2  # no job is started


@pytest.mark.torch
def test_a_batch_out_of_gpu_memory_is_made_in_halves_each_with_the_seed_of_its_first_row(tmp_path, seeds):
    import torch

    class Small(Base):  # runs out of memory above two clips at a time
        def generate_voice_clone(self, text, **rest):
            if len(text) > 1:
                self.calls.append(("out of memory", len(text)))
                raise torch.OutOfMemoryError("CUDA out of memory")
            return super().generate_voice_clone(text, **rest)

    base, saved = Small(), []
    cells = [{"name": "icl", "voice": "af1", "icl": True, "seed": 1, "rows": [R1, R2, R3]}]
    result = tts_bakeoff.synthesize(
        tmp_path, time.time() + 60, Design(), base, VOICES[:1], cells, 3, lambda *_: None, saved.append
    )
    clips = result["clips"][1:]
    assert [clip["row"] for clip in clips] == ["r1", "r2", "r3"]
    assert [clip["seed"] for clip in clips] == [1000, 1001, 1002]  # 3 -> 2 + 1 -> 1 + 1 + 1
    assert [clip["rows"] for clip in clips] == [1, 1, 1]
    assert [clip["samples"] // tts.FRAME for clip in clips] == [9, 12, 18]
    assert [call[2] for call in base.calls if call[0] != "out of memory"][:3] == [31, 34, 40]  # each its own limit
    assert result["batches"] == [1, 1] and len(saved) == 1 and result["repeat"] is True
    assert seeds == [0] + [1000, 1000, 1000, 1001, 1002] * 2  # the same pieces again for `repeat`
    # a clip that does not fit alone fails the job
    tiny = Small()
    tiny.generate_voice_clone = lambda text, **rest: Small.generate_voice_clone(tiny, text * 2, **rest)
    with pytest.raises(torch.OutOfMemoryError):
        tts_bakeoff.synthesize(tmp_path, time.time() + 60, Design(), tiny, VOICES[:1], cells, 3, *[lambda *_: None] * 2)


def test_a_batch_over_the_frame_budget_is_made_in_halves_before_it_runs(tmp_path, seeds, monkeypatch):
    monkeypatch.setattr(tts_bakeoff, "FRAMES", 2 * 34)  # r1 + r2 (limit 34) fit, r1 + r2 + r3 (limit 40) do not
    base = Base()
    cells = [{"name": "icl", "voice": "af1", "icl": True, "seed": 1, "rows": [R1, R2, R3]}]
    result = tts_bakeoff.synthesize(
        tmp_path, time.time() + 60, Design(), base, VOICES[:1], cells, 3, *[lambda *_: None] * 2
    )
    assert [(len(texts), frames) for _, texts, frames in base.calls] == [(2, 34), (1, 40)] * 2
    assert [clip["seed"] for clip in result["clips"][1:]] == [1000, 1000, 1002]
    assert [clip["rows"] for clip in result["clips"][1:]] == [2, 2, 1]
