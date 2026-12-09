"""Tests of the sets of held-out real speech on made-up rows: what asks, the details of a sentence, the clips of the
speakers that are held out, what the sets take, and the stored format. CPU only, no audio of anybody."""

import json
import wave
from hashlib import sha512

import numpy as np
import pytest

from saplex.cloud import real_sets


@pytest.mark.parametrize(
    "sentence",
    [
        "それは何ですか？",
        "誰か来たのかな",
        "本当ですかね。",
        "「どこへ行くの？」",
        "早く寝なさい。",
        "もう一度言ってくださいね。",
    ],
)
def test_a_question_or_a_request_asks(sentence):
    assert real_sets.is_question(sentence)


@pytest.mark.parametrize("sentence", ["今日は晴れです。", "とても静か。", "何か食べたい。", "そうですよね。", ""])
def test_another_sentence_does_not_ask(sentence):
    assert not real_sets.is_question(sentence)


def test_numerals_give_their_number_in_every_way_they_are_written():
    written = ["千九百四十五", "一九四五", "1945", "１９４５", "3万", "十", "一億二千万"]
    assert [real_sets.value(one) for one in written] == [1945, 1945, 1945, 1945, 30000, 10, 120_000_000]
    assert [real_sets.value(one) for one in ["〇三", "03", "abc", "", "五六", "二三十"]] == [None] * 6


def test_the_details_of_a_sentence_have_the_spellings_of_an_answer():
    assert real_sets.details("明日の会議は三時からです。") == [{"type": "time", "answer": ["三時", "3時", "３時"]}]
    assert real_sets.details("午後3時15分に出発します。") == [
        {"type": "time", "answer": ["3時15分", "三時十五分", "３時１５分"]}
    ]
    assert real_sets.details("7時半に起きる。") == [{"type": "time", "answer": ["7時半", "七時半", "７時半"]}]
    assert real_sets.details("りんごを七個買いました。") == [
        {"type": "number", "answer": ["七個", "7個", "７個", "七", "7", "７"]}
    ]
    assert real_sets.details("一九四五年に終わった。") == [
        {
            "type": "number",
            "answer": ["一九四五年", "千九百四十五年", "1945年", "１９４５年", "千九百四十五", "1945", "１９４５"],
        }
    ]
    assert real_sets.details("山田太郎は元気だ。") == [
        {"type": "name", "answer": ["山田太郎", "やまだたろう", "ヤマダタロウ"]}
    ]
    assert [one["type"] for one in real_sets.details("2019年に東京で生まれた。")] == ["number", "name"]
    assert real_sets.details("今日は晴れです。") == []
    # The bare numeral of a counted number is an answer too: 七 to 七日.
    assert "七" in real_sets.details("七日に行く。")[0]["answer"]
    # A piece of a word in katakana that the dictionary does not have is no name.
    # Only the proper names of persons and places are names.
    assert real_sets.details("トヨタは休みだ。") == []  # a company
    assert real_sets.details("ウンバッハは解放された。") == [] and real_sets.details("バッハを聞いた。") != []


@pytest.mark.parametrize(
    "sentence",
    [
        "約3.5キロ走った。",
        "二、三日かかる。",
        "二十世紀の話です。",
        "一つだけ教えてください。",
        "五六回、行ったり来たりした。",
        "四重の非常線が張られた。",  # a counter that is no quantity
        "相四つで組んだ。",
    ],
)
def test_a_number_that_cannot_be_asked_back_leaves_the_sentence_without_details(sentence):
    assert real_sets.details(sentence) == []


def speaker(name):
    return sha512(name.encode()).hexdigest()


def made_up_tables():
    """Six speakers: two of dev.tsv, three of test.tsv (one spoke a clip of the probe), one of training. Each has
    seven clips of 3 s with sentences of their own, and further rows."""
    people = ["dev-a", "dev-b", "test-a", "test-b", "probe", "train"]
    validated, number = [], 1000
    for who in people:
        for k in range(7):
            number += 1
            sentence = f"{who}の{'一二三四五六七'[k]}番目の文です。"
            validated.append({"client_id": speaker(who), "path": f"common_voice_ja_{number}.mp3", "sentence": sentence})
    more = [
        ("dev-a", 2001, "学習でも読まれる文です。"),  # the sentence of a training clip: taken, and marked
        ("train", 2002, "学習でも読まれる文です。"),
        ("dev-a", 2003, "二つの組にある文です。"),  # said in both splits
        ("test-a", 2004, "二つの組にある文です。"),
        ("dev-b", 2005, "短すぎる録音の文です。"),  # 1 s
        ("dev-b", 2006, "長い長い長い長い長い長い長い長い長い長い長い長い長い長い文です。"),  # too long for 3 s
        ("dev-b", 2007, "dev-aの一番目の文です。"),  # a sentence is taken once in a split
        ("test-b", 2008, "probeの一番目の文です。"),  # the sentence of a clip of the probe
    ]
    validated += [
        {"client_id": speaker(who), "path": f"common_voice_ja_{n}.mp3", "sentence": text} for who, n, text in more
    ]
    by = {who: [row for row in validated if row["client_id"] == speaker(who)] for who in people}
    dev, test = by["dev-a"][:2] + by["dev-b"][:1], by["test-a"][:1] + by["test-b"][:1] + by["probe"][:3]
    durations = {row["path"]: 3000 for row in validated} | {"common_voice_ja_2005.mp3": 1000}
    return validated, dev, test, {by["probe"][0]["path"]}, durations


def test_the_held_out_clips_are_grouped_by_speaker_without_a_speaker_in_them():
    validated, dev, test, probe, durations = made_up_tables()
    free = real_sets.common_voice(validated, dev, test, probe, durations)
    # dev-a has two more sentences, test-a one; dev-a or dev-b has the sentence that both say.
    assert sum(map(len, free["dev"])) == 16 and sorted(map(len, free["sealed"])) == [7, 8]
    assert all(set(row) == {"clip", "sentence", "seen"} for rows in free["dev"] + free["sealed"] for row in rows)
    stored = json.dumps(free, ensure_ascii=False)
    assert not any(row["client_id"] in stored for row in validated)
    # The rows of a group are those of one speaker, and no group is of the probe's speaker or of a training speaker.
    owner = {row["path"]: row["client_id"] for row in validated}
    for split, people in (("dev", ["dev-a", "dev-b"]), ("sealed", ["test-a", "test-b"])):
        groups = [{owner[row["clip"]] for row in rows} for rows in free[split]]
        assert all(len(group) == 1 for group in groups)
        assert set().union(*groups) == {speaker(who) for who in people}
    said = [[row["sentence"] for rows in free[split] for row in rows] for split in ("dev", "sealed")]
    assert all(len(texts) == len(set(texts)) for texts in said)
    assert not {"短すぎる録音の文です。", "probeの一番目の文です。"} & set(said[0] + said[1])
    assert not any("長い" in text for text in said[0])
    # The sentence that training reads too is marked and is the last of its speaker.
    seen = [rows[-1] for rows in free["dev"] if rows[-1]["seen"]]
    assert [row["sentence"] for row in seen] == ["学習でも読まれる文です。"]
    assert sum(row["seen"] for rows in free["dev"] + free["sealed"] for row in rows) == 1


def test_the_choice_does_not_depend_on_the_order_of_the_rows():
    validated, dev, test, probe, durations = made_up_tables()
    free = real_sets.common_voice(validated, dev, test, probe, durations)
    assert real_sets.common_voice(validated[::-1], dev[::-1], test[::-1], probe, durations) == free


def test_the_other_split_gets_no_sentence_that_the_first_took():
    validated, dev, test, probe, durations = made_up_tables()
    free = real_sets.common_voice(validated, dev, test, probe, durations)
    shared = [{"clip": "x.mp3", "sentence": "二つの組にある文です"}]  # as another clip writes it, without the mark
    left = real_sets.apart(free["sealed"], shared)
    assert sorted(map(len, left)) == [7, 7]
    assert not any("二つの組" in row["sentence"] for rows in left for row in rows)


def rows(group, sentences):
    return [{"clip": f"{group}-{k}.mp3", "sentence": text, "seen": False} for k, text in enumerate(sentences)]


GROUPS = [
    rows("a", ["晴れです。", "雨です。", "何ですか。", "曇りです。", "雪です。", "誰ですか。", "風です。"]),
    rows("b", ["いつですか。", "どこですか。", "なぜですか。", "見てください。", "行きますか。", "海です。"]),
    rows("c", ["会議は三時からです。", "りんごを七個買いました。", "山田太郎は元気だ。", "空です。"]),
    rows("d", ["集合は五時です。", "切符を四枚買った。", "東京に行った。", "九時に寝た。", "森です。"]),
    rows("e", ["大阪は遠い。"]),
]


def test_a_conversation_has_the_clips_of_one_speaker_and_questions_first():
    picked = real_sets.chosen(GROUPS, talks=2, facts=0, clips=0)
    assert [number for number, _ in picked["e11"]] == [1, 0]  # five questions, then two; the others have none
    assert picked["e11"][0][1] == GROUPS[1][:5]
    heard = [row["sentence"] for row in picked["e11"][1][1]]
    assert heard == ["晴れです。", "雨です。", "何ですか。", "曇りです。", "誰ですか。"]  # in the order of the group
    assert len(real_sets.chosen(GROUPS, talks=9, facts=0, clips=0)["e11"]) == 3  # c and e have fewer than five clips


def test_fact_rows_have_one_detail_and_the_types_take_turns():
    picked = real_sets.chosen(GROUPS, talks=0, facts=5, clips=3)
    told = [(number, row["sentence"], detail["type"]) for number, row, detail in picked["facts"]]
    assert told == [
        (2, "りんごを七個買いました。", "number"),
        (2, "会議は三時からです。", "time"),  # the name of this speaker would be a third clip
        (3, "切符を四枚買った。", "number"),
        (3, "集合は五時です。", "time"),
        (4, "大阪は遠い。", "name"),
    ]
    assert picked["facts"][0][2]["answer"] == ["七個", "7個", "７個", "七", "7", "７"]
    # The clips for the character error rate: the first free clip of every speaker, none of a fact item.
    assert [row["clip"] for _, row in picked["cer"]] == ["a-0.mp3", "b-0.mp3", "c-2.mp3"]


def test_single_clips_with_a_sentence_that_training_has_not_seen_come_first():
    groups = [[row | {"seen": row["clip"] != "d-4.mp3"} for row in rows] for rows in GROUPS]
    picked = real_sets.chosen(groups, talks=0, facts=0, clips=3)
    assert [row["clip"] for _, row in picked["cer"]] == ["d-4.mp3", "a-0.mp3", "b-0.mp3"]


def test_no_clip_is_taken_twice_and_a_speaker_gives_two_single_clips_at_most():
    picked = real_sets.chosen(GROUPS, talks=1, facts=9, clips=9)
    assert [number for number, _ in picked["e11"]] == [1]
    groups = [number for number, _ in picked["cer"]]
    assert groups == [0, 1, 2, 3, 0, 2, 3] and max(map(groups.count, groups)) == 2  # b has one clip left
    taken = [row["clip"] for _, rows in picked["e11"] for row in rows]
    taken += [one[1]["clip"] for one in picked["facts"] + picked["cer"]]
    assert len(taken) == len(set(taken)) == sum(map(len, real_sets.taken(picked).values())) == 5 + 5 + 7


RATE = real_sets.RATE
QUESTIONS = {kind: [f"{kind}の質問{k}です。" for k in range(3)] for kind in real_sets.KINDS}


def test_a_stored_clip_keeps_a_tenth_of_a_second_around_its_sound():
    pcm = np.zeros(3 * RATE, np.float32)
    pcm[RATE : 2 * RATE] = 0.5
    cut = real_sets.edged(pcm)
    assert len(cut) == RATE + 2 * RATE // 10 and cut[RATE // 10 - 1] == 0 and cut[RATE // 10] == 0.5
    assert len(real_sets.edged(pcm[RATE:])) == RATE + RATE // 10  # nothing in front of a sound at the start
    pcm[RATE : RATE + 100] = 0.03  # a quiet onset, above a twentieth of the level of the speech
    pcm[RATE + 500] = 1.0  # a click: it is not the measure of what sounds
    assert len(real_sets.edged(pcm)) == RATE + 2 * RATE // 10


def test_the_sets_are_stored_in_the_format_of_the_plan(tmp_path):
    picked = real_sets.chosen(GROUPS, talks=1, facts=4, clips=2)
    clips = sorted(row["clip"] for rows in real_sets.taken(picked).values() for row in rows)
    waves = {clip: np.full(RATE + 100 * k, 0.5, np.float32) for k, clip in enumerate(clips)}
    asked = {text: np.full(RATE // 2, 0.25, np.float32) for texts in QUESTIONS.values() for text in texts}
    made = real_sets.sets(picked, waves, asked, QUESTIONS, "common-voice", "dev")
    assert list(made) == ["e11-common-voice-dev", "facts-common-voice-dev", "cer-common-voice-dev"]
    talks, files = made["e11-common-voice-dev"]
    head = {"name": "e11-common-voice-dev", "kind": "e11", "group": "common-voice", "split": "dev", "variant": "plain"}
    assert {key: talks[key] for key in head} == head and len(talks["items"]) == 1
    talk = talks["items"][0]
    assert talk["id"] == "e11-common-voice-dev-000" and talk["voice"] == "cv-d000" and talk["checks"] == []
    assert [clip["file"] for clip in talk["clips"]] == [f"clips/e11-common-voice-dev-000-{k}.wav" for k in range(5)]
    assert [clip["role"] for clip in talk["clips"]] == ["question"] * 5 and list(files) == [
        c["file"] for c in talk["clips"]
    ]
    assert [clip["text"] for clip in talk["clips"]] == [row["sentence"] for row in GROUPS[1][:5]]

    facts, files = made["facts-common-voice-dev"]
    same, behind = facts["items"][0], facts["items"][1]
    question = QUESTIONS["number"][0]
    assert same["clips"] == [
        {
            "file": "clips/facts-common-voice-dev-000-0.wav",
            "text": "りんごを七個買いました。" + question,
            "role": "fact",
        }
    ]
    assert same["checks"] == [
        {"turn": 0, "type": "number", "answer": ["七個", "7個", "７個", "七", "7", "７"], "distance": "same"}
    ]
    joined = files["clips/facts-common-voice-dev-000-0.wav"]
    said = len(waves["c-1.mp3"])
    assert len(joined) == said + round(0.4 * RATE) + RATE // 2
    assert not joined[said : said + round(0.4 * RATE)].any() and joined[-1] == 0.25
    assert [(clip["text"], clip["role"]) for clip in behind["clips"]] == [
        ("会議は三時からです。", "fact"),
        (QUESTIONS["time"][0], "question"),  # the second item: the question as a second clip, in the next turn
    ]
    assert behind["checks"] == [{"turn": 1, "type": "time", "answer": ["三時", "3時", "３時"], "distance": "next"}]
    assert [item["checks"][0]["distance"] for item in facts["items"]] == ["same", "next", "next", "same"]

    # A voice is a counter, the same for a speaker in every set, and no name of a clip or of a speaker.
    voices = {item["id"]: item["voice"] for index, _ in made.values() for item in index["items"]}
    assert set(voices.values()) == {f"cv-d{k:03d}" for k in range(4)}
    assert voices["facts-common-voice-dev-000"] == voices["facts-common-voice-dev-001"]  # both of the speaker c
    assert voices["cer-common-voice-dev-001"] == "cv-d000"  # the sixth clip of the speaker of the conversation

    counts = real_sets.write(tmp_path, made)
    assert counts["e11-common-voice-dev"] == {
        "items": 1,
        "clips": 5,
        "seconds": round(sum(map(len, made["e11-common-voice-dev"][1].values())) / RATE, 1),
        "shortest": 1.0,
        "longest": 1.0,
        "voices": 1,
        "questions": 5,
        "checks": {},
    }
    assert counts["facts-common-voice-dev"]["checks"] == {
        "number same": 1,
        "number next": 1,
        "time same": 1,
        "time next": 1,
    }
    assert counts["facts-common-voice-dev"]["clips"] == 6 and counts["cer-common-voice-dev"]["items"] == 2
    for name, (index, files) in made.items():
        assert json.loads((tmp_path / name / "index.json").read_text(encoding="utf-8")) == index
        assert sorted(path.name for path in (tmp_path / name / "clips").iterdir()) == sorted(f[6:] for f in files)
    with wave.open(str(tmp_path / "facts-common-voice-dev" / "clips" / "facts-common-voice-dev-000-0.wav")) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, RATE)
        stored = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
    assert len(stored) == len(joined) and stored[0] == 16384 and stored[-1] == 8192

    # A set that is written again has the clips of the new build only.
    (tmp_path / "cer-common-voice-dev" / "clips" / "old.wav").write_bytes(b"old")
    real_sets.write(tmp_path, {"cer-common-voice-dev": made["cer-common-voice-dev"]})
    assert len(list((tmp_path / "cer-common-voice-dev" / "clips").iterdir())) == 2


def test_a_stored_set_is_read_back_with_its_wrong_and_its_too_short_clips(tmp_path):
    picked = real_sets.chosen(GROUPS, talks=0, facts=0, clips=3)
    waves = {row["clip"]: np.full(2 * RATE, 0.5, np.float32) for _, row in picked["cer"]}
    made = real_sets.sets(picked, waves, {}, QUESTIONS, "common-voice", "sealed")
    real_sets.write(tmp_path, made)
    folder = tmp_path / "cer-common-voice-sealed"
    assert real_sets.stored(folder) == {"items": 3, "clips": 3, "wrong": 0, "fast": 0}
    first, second, _ = sorted((folder / "clips").iterdir())
    first.unlink()
    with wave.open(str(second), "wb") as out:  # a tenth of a second for a sentence of five morae, at 16 kHz
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(bytes(2 * 1600))
    assert real_sets.stored(folder) == {"items": 3, "clips": 3, "wrong": 2, "fast": 1}


@pytest.mark.parametrize(
    "sentence",
    [
        "日本語の誤りを指摘する",  # 日本 inside a word
        "万年筆",  # a numeral inside a word
        "十分理由のある",  # 十分 is enough
        "二度と会い得ない",
        "私の名前は鈴木詩万です",  # a given name that the dictionary does not have
        "千葉県には東京ディズニーリゾートなどの観光地があります",  # a second name in katakana
        "ピットマンはニュージャージー州の自治区形式で管理されている。",
    ],
)
def test_a_detail_in_doubt_is_kept_only_when_the_details_need_not_be_sure(sentence):
    assert real_sets.details(sentence) != [] and real_sets.details(sentence, True) == []


@pytest.mark.parametrize(
    "sentence",
    ["千葉県に住んでいます。", "大野さん、警戒していますね。", "日本全体は温帯に属する", "気温が二度下がった。"]
    + ["九時十分に出発します。", "りんごを七個買いました。"],
)
def test_a_sure_detail_is_the_same_either_way(sentence):
    assert real_sets.details(sentence, True) == real_sets.details(sentence) != []


def test_a_fact_item_takes_no_detail_in_doubt():
    picked = real_sets.chosen([rows("a", ["日本語の誤りを指摘する", "大阪は遠い。"])], talks=0, facts=5, clips=0)
    assert [row["sentence"] for _, row, _ in picked["facts"]] == ["大阪は遠い。"]


QUESTIONS = {kind: [f"{kind}{k}は何でしたか。" for k in range(3)] for kind in real_sets.KINDS}


def fact_index(name, sentences):
    """A stored fact set of `sentences` (text, distance), each checked for its first detail."""
    items = []
    for k, (text, far) in enumerate(sentences):
        detail, item = real_sets.details(text)[0], f"{name}-{k:03d}"
        question = QUESTIONS[detail["type"]][k % 3]
        said = [(text + question, "fact")] if far == "same" else [(text, "fact"), (question, "question")]
        clips = [{"file": f"clips/{item}-{n}.wav", "text": one, "role": role} for n, (one, role) in enumerate(said)]
        check = {"turn": len(clips) - 1, **detail, "distance": far}
        items.append({"id": item, "voice": f"cv-d{k:03d}", "clips": clips, "checks": [check]})
    return {"name": name, "kind": "facts", "group": "common-voice", "split": "dev", "variant": "plain", "items": items}


FACTS = [("日本語の誤りを指摘する", "same"), ("集合は五時です。", "next"), ("大阪は遠い。", "same")]


def test_a_stored_fact_set_is_pruned_of_the_items_in_doubt_and_keeps_its_ids():
    index = fact_index("facts-common-voice-dev", FACTS)
    kept = real_sets.pruned(index, QUESTIONS)
    assert [item["id"] for item in kept["items"]] == ["facts-common-voice-dev-001", "facts-common-voice-dev-002"]
    assert kept["items"] == index["items"][1:] and kept["name"] == index["name"]


def test_a_sentence_with_a_reading_in_brackets_is_not_taken():
    assert not real_sets.fits("宿は鎌倉でも辺鄙（へんぴ）な方角にあった。", 5000)
    assert real_sets.fits("宿は鎌倉でも辺鄙な方角にあった。", 5000)
