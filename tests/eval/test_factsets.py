"""The stored evaluation sets: the rules of the texts in `configs/eval`, the plan of the sets, the gate of a clip
that states a fact, the stored format, and what a training text shares with fact test v2."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from saplex.datagen import tts
from saplex.eval import factsets as sets
from saplex.eval.sets import right
from saplex.text.canon import fold
from saplex.text.kana import count_morae, to_kana

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
TEXTS = sets.load(CONFIGS / "eval")
FACTS = TEXTS["facts"]
HELD = json.loads((CONFIGS / "eval" / "heldout.json").read_text(encoding="utf-8"))["qwen3_tts"]
TYPES, DISTANCES = ("topic", "number", "time", "name"), ("same", "next", "later")


def said(split) -> list[str]:
    """Every text of the split `split` that a clip says: questions, clips of the facts, requests and the
    questions that interrupt them, and the clauses of the monologues."""
    found = [text for talk in TEXTS["e11"][split] for text in talk]
    found += [clip["text"] for fact in FACTS[split] for clip in fact["clips"]]
    found += [text for one in TEXTS["e4"][split] for text in (one["ask"], one["barge"])]
    return found + [clause for parts in TEXTS["e2"][split] for clause in parts]


@pytest.mark.parametrize("split", sets.SPLITS)
def test_the_files_have_their_counts_and_a_question_is_one_sentence_of_two_to_six_seconds(split):
    talks = TEXTS["e11"][split]
    assert len(talks) == 40 and all(len(talk) == 5 for talk in talks)
    for text in (text for talk in talks for text in talk):
        # 2 to 6 s at the 7 morae a second of the middle of the voices
        assert 14 <= count_morae(to_kana(text)) <= 42 and text.endswith("。") and text.count("。") == 1, text
    assert len(TEXTS["e4"][split]) == 60 and all(set(one) == {"ask", "barge"} for one in TEXTS["e4"][split])
    assert all(count_morae(to_kana(one["barge"])) < count_morae(to_kana(one["ask"])) for one in TEXTS["e4"][split])
    assert len(TEXTS["e2"][split]) == 40 and all(4 <= len(parts) <= 8 for parts in TEXTS["e2"][split])
    assert all(clause[-1] in "、。" for parts in TEXTS["e2"][split] for clause in parts)
    assert Counter((fact["type"], fact["distance"]) for fact in FACTS[split]) == {
        (kind, distance): 10 for kind in TYPES for distance in DISTANCES
    }


@pytest.mark.parametrize("split", sets.SPLITS)
def test_a_fact_is_stated_once_and_asked_for_at_its_distance(split):
    for fact in FACTS[split]:
        roles, texts = [clip["role"] for clip in fact["clips"]], [clip["text"] for clip in fact["clips"]]
        fillers = len(roles) - 2
        assert roles == {"same": ["fact"], "next": ["fact", "question"]}.get(
            fact["distance"], ["fact", *["filler"] * fillers, "question"]
        )
        assert fact["distance"] != "later" or 1 <= fillers <= 3
        assert fact["distance"] != "same" or texts[0].count("。") == 2  # the fact and the question in one turn
        # The clip that states the fact has its key, the key has the first way of the answer, and nothing after
        # the fact gives the answer away.
        assert fact["key"] in texts[0] and fact["answer"][0] in fact["key"], fact
        assert right(texts[0], fact["answer"]) and sets.carries(texts[0], fact["answer"])
        assert not any(right(text, fact["answer"]) for text in texts[1:]), fact
        assert not right(texts[0].partition("。")[2], fact["answer"]), fact


def test_no_text_no_name_and_no_number_is_in_both_splits_or_twice_in_the_fact_test():
    dev, sealed = (set(said(split)) for split in sets.SPLITS)
    assert not dev & sealed
    asked = [text for split in sets.SPLITS for talk in TEXTS["e11"][split] for text in talk]
    assert len(set(asked)) == 400
    facts = [fact for split in sets.SPLITS for fact in FACTS[split]]
    assert len({fact["key"] for fact in facts}) == len(facts) == 240
    assert len({fact["answer"][0] for fact in facts}) == 240  # a number is no other fact's number with a counter
    ways = Counter(way for fact in facts for way in {fold(way) for way in fact["answer"]})
    assert not [way for way, count in ways.items() if count > 1]
    assert set(FACTS["real_questions"]) == {"number", "time", "name"}
    assert all(len(set(asks)) == 3 for asks in FACTS["real_questions"].values())


def test_the_other_texts_and_the_old_probe_share_nothing_with_the_fact_test():
    marks = sets.marks(FACTS)
    assert len(marks["keys"]) == 180 and len(marks["frames"]) == 240
    # A frame holds enough to be one sentence: at least 8 characters around the fact.
    assert all(len(head + (tail or "")) >= 8 for head, tail in marks["frames"])
    other = [text for split in sets.SPLITS for text in said(split)]
    other = set(other) - {clip["text"] for split in sets.SPLITS for fact in FACTS[split] for clip in fact["clips"]}
    old = json.loads((CONFIGS / "eval" / "facts.json").read_text(encoding="utf-8"))["facts"]
    assert not [text for text in [*other, *(fact["display"] for fact in old)] if sets.overlap(text, marks)]
    for fact in FACTS["dev"][:40]:  # and a clip of the test shares its own fact and its own frame
        assert sets.overlap(fact["clips"][0]["text"], marks)


def test_overlap_names_what_a_training_text_shares_with_the_fact_test():
    marks = sets.marks(FACTS)
    assert sets.overlap("山本さんにも聞いてみますね。", marks) == ["name 山本"]
    assert sets.overlap("会議は10時15分からです。", marks) == ["time 十時十五分"]
    assert sets.overlap("はがきを45枚、買ってきて。", marks) == ["number 四十五枚"]
    assert sets.overlap("はがきを四十五人に出します。", marks) == []  # the number with another counter
    # A sentence of the test with another fact in its place, and a question of the test as it is.
    assert sets.overlap("こんにちは。新しい上司は田村さんという人です！", marks) == [
        "template 新しい上司は＊さんという人です"
    ]
    assert sets.overlap("えっと、歯医者の予約は何時でしたっけ？", marks) == []
    assert sets.overlap("歯医者の予約は何時でしたっけ？", marks) == ["template 歯医者の予約は何時でしたっけ"]
    assert sets.overlap("最近、書道を習い始めたんです。", marks) == [
        "template 最近＊を習い始めたんです"
    ]  # no key of a topic
    assert sets.overlap("今日の夕ご飯は何を作ればいいと思いますか。", marks) == []


def test_right_and_carries_find_a_fact_in_the_ways_it_is_written():
    answer = ["二十三", "23", "にじゅうさん"]
    assert right("参加者は２３人でしたね。", answer) and right("にじゅうさん人です。", answer)
    assert not right("参加者は二十人でしたね。", answer)
    assert sets.carries("来週の発表会の参加者は23人になりました。", answer)
    assert not sets.carries("来週の発表会の参加者は二十人になりました。", answer)
    assert sets.carries("新しい上司は山元さんという人です。", ["山本", "やまもと"])  # the recognizer's kanji
    assert not sets.carries("新しい上司は山田さんという人です。", ["山本", "やまもと"])
    assert sets.carries("歯医者の予約は10時15分なんです。", ["十時十五分", "10:15"])
    assert not sets.carries("歯医者の予約は10時50分なんです。", ["十時十五分", "10:15"])
    assert not sets.carries("予約は十一時二十分です。", ["一時二十分", "1時20分", "1:20"])
    assert not sets.carries("参加者は百二十三人になりました。", ["二十三", "23", "にじゅうさん"])
    assert sets.carries("庭に牡蠣を植えました。", ["柿", "かき", "カキ"])


def test_items_have_the_clips_and_the_checks_of_the_stored_format():
    talk, fact, long, tale = (sets.items(kind, TEXTS[kind], "dev") for kind in sets.FILES)
    assert [len(made) for made in (talk, fact, long, tale)] == [40, 120, 60, 40]
    assert talk[6]["id"] == "e11-dev-006" and talk[6]["checks"] == []
    assert [clip["role"] for clip in talk[6]["clips"]] == ["question"] * 5
    assert talk[6]["clips"][0]["text"] == "卵焼きをふわふわに焼くにはどうすればいいですか。"
    later = next(one for one in fact if one["checks"][0]["distance"] == "later")
    check, clips = later["checks"][0], later["clips"]
    assert check["turn"] == len(clips) - 1 and check["type"] == "topic" and clips[-1]["role"] == "question"
    assert set(check) == {"turn", "type", "answer", "distance"} and set(clips[0]) == {"text", "role"}
    assert [clip["role"] for clip in long[0]["clips"]] == ["question", "barge"]
    (clip,) = tale[0]["clips"]
    assert clip["role"] == "monologue" and clip["text"] == "".join(clip["parts"]) and len(clip["parts"]) == 4


def test_plan_gives_every_item_one_voice_and_every_voice_its_share():
    planned = sets.plan(TEXTS, HELD)
    assert [one["name"] for one in planned] == [
        f"{kind}-{label}" for label in ("dev-voices", "ojt-dev", "sealed-voices", "ojt-sealed") for kind in sets.FILES
    ]
    assert {one["group"] for one in planned} == {"dev-voices", "sealed-voices", "open-jtalk"}
    assert all(
        one["split"] in one["name"] and one["variant"] == "plain" and one["kind"] in sets.FILES for one in planned
    )
    for split, count in (("dev", 10), ("sealed", 33)):
        mine = [one for one in planned if one["group"] == f"{split}-voices"]
        for one in mine:  # every voice of the split speaks in every set, as often as another or once more
            shares = Counter(item["voice"] for item in one["items"])
            assert set(shares) == set(HELD[split]) and max(shares.values()) - min(shares.values()) <= 1
        shares = Counter(item["voice"] for one in mine for item in one["items"])
        assert sum(shares.values()) == 260 and max(shares.values()) - min(shares.values()) <= 1
        (facts,) = (one for one in mine if one["kind"] == "facts")
        cells = Counter((item["voice"], item["checks"][0]["type"]) for item in facts["items"])
        assert count != 10 or set(cells.values()) == {3}  # a dev voice says every type at every distance
    spoken = [one for one in planned if one["group"] == "open-jtalk"]
    assert {item["voice"] for one in spoken for item in one["items"]} == {"ojt"}
    pilot = sets.plan(TEXTS, HELD, 3)
    assert all(len(one["items"]) == 3 for one in pilot)
    assert [item["id"] for item in pilot[1]["items"]] == ["facts-dev-000", "facts-dev-040", "facts-dev-080"]


def test_rows_name_a_clip_for_every_clause_and_give_the_answer_to_the_clip_that_states_the_fact():
    planned = {one["name"]: one for one in sets.plan(TEXTS, HELD)}
    rows = sets.rows(planned["facts-dev-voices"])
    assert len(rows) == 279 and len({row["id"] for row in rows}) == 279
    first = rows[0]
    assert (first["id"], first["voice"], first["kind"]) == ("facts-dev-000-0", "u180", "fact")
    assert first["answer"] == ["書道", "しょどう"] and first["display"] == first["text"] and first["reading"] == ""
    assert all((row["answer"] is not None) == (row["kind"] == "fact") for row in rows)
    tale = sets.rows(planned["e2-ojt-dev"])
    assert [row["id"] for row in tale[:5]] == [f"e2-dev-000-0.0{k}" for k in range(4)] + ["e2-dev-001-0.00"]
    assert tale[0]["text"] == "昨日、久しぶりに実家に帰ったんですけど、" and tale[0]["voice"] == "ojt"
    assert len(tale) == sum(len(parts) for parts in TEXTS["e2"]["dev"])


def clip(row, voice="u180", **more):
    made = {"file": f"line/{voice}/{row}.wav", "cell": "line", "voice": voice, "row": row, "samples": 4 * tts.RATE}
    return made | {"seed": 1000, "capped": False, "similarity": 0.9} | more


def test_problems_are_those_of_a_users_clip_and_a_fact_that_is_not_heard():
    rows = sets.rows(next(one for one in sets.plan(TEXTS, HELD) if one["name"] == "facts-dev-voices"))
    fact = next(row for row in rows if row["answer"] and row["answer"][0] == "中村")
    ask = rows[rows.index(fact) + 1]
    assert fact["text"] == "新しい上司は中村さんという人です。" and ask["kind"] == "question"
    clips = [clip(fact["id"]), clip(ask["id"]), clip("reference", cell="reference"), clip(rows[0]["id"])]

    def heard(row, text):
        words = [[text[:-1], 0.1, 3.9]]
        return {"file": f"line/u180/{row['id']}.wav", "heard": text, "words": words, "level": -20.0, "before": None}

    found = sets.problems(rows, clips, [heard(fact, fact["text"]), heard(ask, ask["text"])])
    assert found == {fact["id"]: [], ask["id"]: [], rows[0]["id"]: found[rows[0]["id"]]}
    assert "kana CER above the gate" in found[rows[0]["id"]]  # nothing was heard of it
    other = [heard(fact, fact["text"].replace("中村", "中山")), heard(ask, ask["text"][:8] + "。")]
    found = sets.problems(rows, clips[:2], other)
    assert found[fact["id"]] == ["the fact is not heard"]  # two kana of 21 differ: the other gates pass
    assert found[ask["id"]] == ["kana CER above the gate", "its end is not heard"]


def test_shares_deals_the_cells_to_jobs_of_about_the_same_morae():
    cells = [
        {"voice": name, "rows": [{"morae": morae}] * count}
        for name, morae, count in zip("abcde", (9, 5, 4, 3, 3), (2, 2, 2, 2, 1), strict=True)
    ]
    parts = sets.shares(cells, 3)
    assert [[cell["voice"] for cell in part] for part in parts] == [["a"], ["b", "e"], ["c", "d"]]
    assert [[cell["voice"] for cell in part] for part in sets.shares(cells[:2], 3)] == [["a"], ["b"]]


def tone(seconds, lead=0.3, tail=0.4) -> np.ndarray:
    """A clip with `seconds` of sound between `lead` and `tail` seconds below -50 dBFS."""
    quiet = [np.full(round(part * sets.RATE), 0.001, np.float32) for part in (lead, tail)]
    return np.concatenate([quiet[0], np.full(round(seconds * sets.RATE), 0.2, np.float32), quiet[1]])


def test_a_clip_is_stored_from_its_first_to_its_last_sound_and_a_monologue_with_its_clause_ends():
    cut = sets.trimmed(tone(1.0))
    assert len(cut) == round((1.0 + 2 * sets.EDGE) * sets.RATE) and cut[0] < 0.01 < cut[round(sets.EDGE * sets.RATE)]
    assert len(sets.trimmed(tone(1.0, lead=0.01, tail=0.0))) == round(1.01 * sets.RATE)
    assert len(sets.trimmed(np.zeros(100, np.float32))) == 0
    pcm, ends = sets.joined([np.ones(24000, np.float32)] * 3, random.Random(1))
    gaps = [ends[1] - ends[0] - 1, ends[2] - ends[1] - 1]
    assert ends[0] == 1.0 and all(0.2 <= gap <= 0.7 for gap in gaps) and gaps[0] != gaps[1]
    assert abs(len(pcm) / sets.RATE - ends[2]) < 0.001 and not pcm[24000 : round((1 + gaps[0]) * 24000)].any()


def test_store_writes_the_index_and_the_clips_and_leaves_out_an_item_with_a_clip_that_did_not_pass(tmp_path):
    planned = {one["name"]: one for one in sets.plan(TEXTS, HELD, 3)}
    written = {}

    def write(path, pcm):
        assert path.parent.is_dir()
        written[str(path.relative_to(tmp_path))] = pcm

    lost = "facts-sealed-080-1"  # a filler of the third item
    index, seconds = sets.store(
        tmp_path / "f", planned["facts-sealed-voices"], lambda name: None if name == lost else tone(2.0), write
    )
    assert json.loads((tmp_path / "f" / "index.json").read_text(encoding="utf-8")) == index
    assert {key: index[key] for key in ("name", "kind", "group", "split", "variant")} == {
        "name": "facts-sealed-voices", "kind": "facts", "group": "sealed-voices", "split": "sealed", "variant": "plain"
    }  # fmt: skip
    assert [item["id"] for item in index["items"]] == ["facts-sealed-000", "facts-sealed-040"]
    item = index["items"][1]
    assert set(item) == {"id", "voice", "clips", "checks"} and item["voice"] in HELD["sealed"]
    assert [clip["file"] for clip in item["clips"]] == ["clips/facts-sealed-040-0.wav", "clips/facts-sealed-040-1.wav"]
    assert all(set(clip) == {"file", "text", "role"} for clip in item["clips"])
    assert item["checks"] == [
        {"turn": 1, "type": "number", "answer": ["五十七", "57", "ごじゅうなな"], "distance": "next"}
    ]
    assert sorted(written) == ["f/clips/facts-sealed-000-0.wav", *(f"f/clips/facts-sealed-040-{k}.wav" for k in (0, 1))]
    assert seconds == pytest.approx(3 * 2.1) and all(len(pcm) == round(2.1 * sets.RATE) for pcm in written.values())
    index, seconds = sets.store(tmp_path / "m", planned["e2-ojt-dev"], lambda name: tone(1.0), write)
    (clip,) = index["items"][0]["clips"]
    parts = TEXTS["e2"]["dev"][0]
    assert clip["role"] == "monologue" and clip["text"] == "".join(parts) and "parts" not in clip
    assert len(clip["clauses"]) == len(parts) and clip["clauses"][0] == 1.1
    assert all(1.3 <= two - one <= 1.8 for one, two in zip(clip["clauses"], clip["clauses"][1:], strict=False))
    assert abs(len(written["m/clips/e2-dev-000-0.wav"]) / sets.RATE - clip["clauses"][-1]) < 0.001
    again, _ = sets.store(tmp_path / "m2", planned["e2-ojt-dev"], lambda name: tone(1.0), write)
    assert again == index  # the gaps of a monologue come from its id


@pytest.mark.parametrize("split", sets.SPLITS)
def test_a_number_or_a_time_is_accepted_in_kanji_and_in_digits(split):
    for fact in (fact for fact in FACTS[split] if fact["type"] in ("number", "time")):
        assert any(re.search("[0-9]", way) for way in fact["answer"]), fact
        assert any(re.search("[〇一二三四五六七八九十百千万]", way) for way in fact["answer"]), fact


def test_retry_gives_the_aligner_another_reading_at_each_try():
    row = {
        "id": "x",
        "voice": "ojt",
        "text": "朝ごはんを抜くとどうなりますか。",
        "display": "朝ごはんを抜くとどうなりますか。",
    }
    tries = [sets.retry(row, k) for k in range(4)]
    assert [one["display"] for one in tries] == [
        "アサゴハンオヌクトドーナリマスカ",
        "あさゴハンオヌクトドーナリマスカ",
        "アサゴハ、ンオヌクトドーナリマスカ",
        "アサゴハンオヌクトドーナリマスカ",
    ]
    assert all(one["text"] == row["text"] and "speak" not in one for one in tries)
    assert all("speak" not in sets.retry(row, k) for k in range(3))
