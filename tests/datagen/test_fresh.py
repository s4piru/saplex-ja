"""The build of stage 1b: the overlap check with the evaluation, the voices and chains of the uses, the answer check,
and the folders that the loader of stage 1b reads."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.datagen import details, fresh
from saplex.datagen.encode import RATE, SAMPLES

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FACTS = json.loads((CONFIGS / "eval" / "facts_v2.json").read_text("utf-8"))
REAL = {  # a stored set of real speech: a clip, its check and a generic question
    "group": "common-voice",
    "items": [
        {
            "id": "c0",
            "voice": "cv-001",
            "clips": [{"role": "fact", "text": "駅前のパン屋さんは三百八十円のカレーパンが人気です。"}],
            "checks": [{"turn": 0, "type": "number", "answer": ["三百八十円", "380円"], "distance": "same"}],
        }
    ],
}
FOUND = fresh.marks(FACTS, [REAL], fresh.question_texts(FACTS))
SHARES = {"real": 0.45, "processed": 0.30, "plain": 0.25}


def test_a_text_that_shares_a_name_a_number_set_or_a_template_with_the_evaluation_fails_the_build():
    fact = FACTS["sealed"][0]
    named = next(f for f in FACTS["dev"] if f["type"] == "name")
    number = next(f for f in FACTS["sealed"] if f["type"] == "number")
    for text in (
        f"今日は{named['key']}さんに会いました。確認してください。",  # a name of the test
        f"お菓子を{number['key']}買いました。もう一度言ってください。",  # a number set of the test
        FACTS["real_questions"]["name"][0],  # a generic question of the test
        "駅前のパン屋さんは三百八十円のカレーパンが人気です。",  # a sentence of a real set
    ):
        with pytest.raises(ValueError, match="share"):
            fresh.guard([text], FOUND)
    assert fresh.overlaps(fact["clips"][0]["text"], FOUND)
    fresh.guard(["明日は雨が降りそうなので、もう一度確認してください。"], FOUND)  # shares nothing


def test_a_number_inside_a_longer_number_is_another_number_but_a_name_inside_a_word_is_shared():
    found = fresh.marks(FACTS)
    key = next(f["key"] for f in FACTS["dev"] if f["type"] == "time" and len(f["key"]) == 5)  # 十時十五分
    assert fresh.overlaps(f"バスは{key}に着きます。", found) == [f"time {key}"]
    assert fresh.overlaps(f"バスは二{key}に着きます。", found) == []  # a longer number
    assert fresh.overlaps(f"バスは{key}三に着きます。", found) == []
    assert fresh.overlaps("山本駅で降ります。", found) == ["name 山本"]


def test_the_facts_of_a_real_set_are_not_held_but_its_sentences_are():
    item = {"clips": [{"role": "fact", "text": "日本に行きました。"}], "checks": [{"type": "name", "answer": ["日本"]}]}
    found = fresh.marks(FACTS, [{"items": [item]}])
    assert fresh.overlaps("日本の夏は暑いです。", found) == []
    assert fresh.overlaps("日本に行きました。", found) == ["template 日本に行きました"]


def test_a_template_of_the_test_with_another_fact_is_found():
    item = next(f for f in FACTS["dev"] if f["type"] == "time" and f["distance"] == "same")
    head, _, tail = item["clips"][0]["text"].partition(item["key"])
    other = head + "十一時五十五分" + tail.split("。")[0] + "。"
    assert any(one.startswith("template") for one in fresh.overlaps(other, FOUND))


def test_the_questions_of_a_build_pass_their_own_guard():
    rows, _ = details.questions(3000, 0, lambda text: bool(fresh.overlaps(text, FOUND)))
    fresh.guard([row["text"] for row in rows], FOUND)


def test_an_answer_must_repeat_every_detail_in_any_spelling():
    found = [
        {"type": "time", "surface": "3時半", "forms": ["三時半", "3時半", "３時半"]},
        {"type": "name", "surface": "山本", "forms": ["山本", "やまもと", "ヤマモト"]},
    ]
    assert fresh.covers("三時半に山本さんと会うんですね。", found)
    assert fresh.covers("3時半に、やまもとさんですね。", found)
    assert not fresh.covers("三時半に会うんですね。", found)
    assert not fresh.covers("四時半に山本さんと会うんですね。", found)


BOX = {"type": "number", "surface": "17箱", "forms": ["十七箱", "17箱", "１７箱", "十七", "17", "１７"]}
THREE = {"type": "time", "surface": "三時", "forms": ["三時", "3時", "３時"]}
DAY = {"type": "time", "surface": "1月2日", "forms": ["一月二日", "1月2日", "１月２日"]}
PRICE = {
    "type": "number",
    "surface": "4200円",
    "forms": ["四千二百円", "4200円", "４２００円", "四千二百", "4200", "４２００"],
}
PEOPLE = {"type": "number", "surface": "3人", "forms": ["三人", "3人", "３人", "三", "3", "３"]}
OTA = {"type": "name", "surface": "太田", "forms": ["太田", "おおた", "オオタ"]}


def test_a_number_or_a_time_stands_as_that_number_with_its_counter():
    assert not fresh.covers("十三人が来るんですね。", [PEOPLE])
    assert not fresh.covers("百十七箱ですね。", [BOX])
    assert not fresh.covers("17個ですね。", [BOX])
    assert not fresh.heard("引っ越しの荷物はダンボール77箱になりました。", [BOX])
    assert fresh.says("段ボール十七箱ですね。", BOX) and fresh.says("ダンボール１７箱です。", BOX)
    assert not fresh.says("13時ですね。", THREE) and not fresh.says("三時半ですね。", THREE)
    assert not fresh.says("3時15分", THREE) and fresh.says("午後3時に出ます。", THREE)
    assert not fresh.says("十一月二日ですね。", DAY)
    assert fresh.says("4,200円までです。", PRICE)
    assert fresh.heard("来月から大田先生が担任で、予算は4,200円までです。", [OTA, PRICE])  # the name by its reading


def test_the_tokens_of_an_answer_that_copy_a_detail_are_marked_wherever_it_is_said():
    pieces = ["はい", "、", "17", "箱", "を", "三", "時", "ですね", "。", "十七", "箱", "です"]
    assert fresh.copied(pieces, [BOX]) == [0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0]  # both times, in either spelling
    assert fresh.copied(pieces, [BOX, THREE]) == [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0]
    assert fresh.copied(["1", "17", "箱", "と", "4,", "200", "円"], [BOX, PRICE]) == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
    ]  # 117箱 is not 17箱
    # The token behind a run is read too: 三時半 does not say 三時, and the 三時 behind it does.
    assert fresh.copied(["三", "時", "半", "か", "3時", "に"], [THREE]) == [0, 0, 0, 0, 1, 0]
    assert fresh.copied(["おお", "た", "さん"], [OTA]) == [1, 1, 0] and fresh.copied(["はい"], [OTA, BOX]) == [0]
    assert fresh.copied([], [BOX]) == [] and fresh.copied(["三時"], []) == [0]


def test_a_pair_has_one_voice_kind_and_chain_and_a_repeated_text_a_new_voice_and_chain_each_time():
    rows, _ = details.questions(400, 0)
    names = [f"u{n:03d}" for n in range(10)]
    uses = fresh.plan(rows, names, SHARES, 3, 7, dev=0.1)
    assert len(uses) == 1200 and fresh.reuse(uses)
    by_unit = {}
    for row in rows:
        for use in uses:
            if use["row"] == row["id"]:
                by_unit.setdefault((row["pair"] or {"id": row["id"]})["id"], {}).setdefault(use["use"], []).append(use)
    for uses_of in by_unit.values():
        for same in uses_of.values():
            assert len({(u["voice"], u["kind"], u["seed"], u["split"]) for u in same}) == 1
    assert {u["kind"] for u in uses} == {"plain", "processed"}
    assert 0 < sum(u["split"] == "dev" for u in uses) < 400
    with pytest.raises(ValueError, match="voices"):
        fresh.plan(rows, names[:2], SHARES, 3, 7)


def test_the_voices_of_a_build_are_of_the_training_split_and_a_held_out_voice_stops_it():
    names = fresh.train_voices(CONFIGS / "voices.jsonl", 40, 0)
    assert len(names) == 40 and all(name[0] == "u" and int(name[1:]) < 180 for name in names)
    with pytest.raises(ValueError, match="held-out"):
        fresh.heldout.check(["u183"])
    with pytest.raises(ValueError, match="held-out"):
        fresh.heldout.check(["ojt"])


def test_an_utterance_has_whole_frames_a_pad_and_a_chain_by_its_kind():
    cfg = {
        "processed": {"level_dbfs": [-30, -20], "voice": 1.0, "pitch_semitones": [-1, 1], "tract": [0.95, 1.05]},
        "real": {"level_dbfs": [-30, -20], "speed": 1.0, "speed_rate": [0.9, 0.9]},
    }
    wave = (0.1 * np.sin(np.arange(RATE) / 20)).astype(np.float32)
    plain, steps = fresh.utterance(wave, [0.0, 1.0], "plain", 3, cfg)
    assert steps == [] and len(plain) % SAMPLES == 0 and len(plain) >= RATE + 2 * round(fresh.PAD * RATE)
    assert not plain[: round(fresh.PAD * RATE)].any()
    done, steps = fresh.utterance(wave, [0.0, 1.0], "processed", 3, cfg)
    assert [s["step"] for s in steps][:2] == ["voice", "level"] and len(done) == len(plain)
    again, same = fresh.utterance(wave, [0.0, 1.0], "processed", 3, cfg)
    assert same == steps and np.array_equal(again, done)
    real, steps = fresh.utterance(wave, [0.0, 1.0], "real", 3, cfg)
    assert steps[0] == {"step": "speed", "rate": 0.9} and len(real) > len(plain)


def test_the_folder_of_a_shard_is_read_by_the_loader_of_stage_1b(tmp_path):
    script = pytest.importorskip("train_thinker")
    rows = [
        {"id": "q000000-0", "text": "三時に会います。", "source": "synthetic", "kind": "plain", "voice": "u001"},
        {"id": "r000001-0", "text": "山本さんです。", "source": "common-voice", "kind": "real", "voice": "cv-00001"},
    ]
    codes = [np.arange(24).reshape(3, 8).astype(np.int16), np.arange(40).reshape(5, 8).astype(np.int16)]
    fresh.write_folder(tmp_path, codes, rows, [[5, 6, 7], [8, 9]])
    tok = lambda text: SimpleNamespace(input_ids=[1, 2])  # noqa: E731
    texts, example, sizes = script.uttered([tmp_path], tok, [100], [200], "p")
    assert texts == ["三時に会います。", "山本さんです。"] and sizes == [3 + 3, 5 + 2]  # frames and ids of the answer
    made = example(1)
    assert made["prompt"] == [1, 2] and made["targets"][-2:].tolist() == [8, 9]
    assert np.array_equal(made["codes"][made["audio"]], codes[1])
    meta = json.loads((tmp_path / "meta.json").read_text("utf-8"))
    assert [m["id"] for m in meta] == ["q000000-0", "r000001-0"] and meta[1]["kind"] == "real"


def test_a_recorded_sentence_read_by_two_speakers_lands_in_one_split():
    rows = [
        {"id": "r000000", "text": "明日の三時に来てください。", "voice": "cv-001"},
        {"id": "r000001", "text": "明日の三時に来てください。", "voice": "cv-002"},
    ]
    for seed in range(50):
        one, two = fresh.recorded(rows, 1, seed, dev=0.5)
        assert one["split"] == two["split"] and one["seed"] != two["seed"]


def test_a_resumed_run_names_the_uses_spoken_in_another_voice():
    said = {"q000001-0": {"run": "x", "file": "line/u094/q000001-0.wav"}}
    assert fresh.strangers([{"id": "q000001-0", "voice": "u010"}], said) == ["q000001-0"]
    assert fresh.strangers([{"id": "q000001-0", "voice": "u094"}], said) == []


def test_the_users_audio_is_kept_at_16_khz_and_cut_by_the_ends_of_the_codes():
    seconds = np.arange(3 * SAMPLES) / RATE
    waves = [np.sin(2 * np.pi * 450 * seconds[: n * SAMPLES]).astype(np.float32) for n in (3, 1, 2)]  # whole cycles
    kept = fresh.user_audio(waves)
    ends = np.cumsum([len(w) // SAMPLES for w in waves]) * 1280  # the `ends` of train.npz, in samples at 16 kHz
    assert kept.dtype == np.float32 and len(kept) == ends[-1]
    for start, end in zip([0, *ends[:-1]], ends, strict=True):
        tone = np.sin(2 * np.pi * 450 * np.arange(end - start) / fresh.USER_RATE)
        assert np.allclose(kept[start:end], tone, atol=1e-3)
    assert np.array_equal(fresh.user_audio(waves), kept)  # the same waves give the same audio
