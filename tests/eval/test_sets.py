"""Tests of `saplex.eval.sets`: the format of a stored set, reading one, and the record of a sealed one's uses."""

import copy
import json

import numpy as np
import pytest

from saplex.eval import sets


def clip(name, k, role="question", text="", **more):
    return {"file": f"clips/{name}-{k}.wav", "text": text, "role": role} | more


def made(kind="e11", split="dev"):
    """A set of two items of `kind`, as the format has them."""
    roles = {"e11": ["question"] * 5, "facts": ["fact", "filler", "question"], "e4": ["question", "barge"]}
    roles |= {"e2": ["monologue"], "cer": ["statement"], "e1": ["statement"]}
    items = []
    for name in ("a-0", "a-1"):
        clips = [clip(name, k, role, "明日は晴れです。") for k, role in enumerate(roles[kind])]
        if kind == "e2":
            clips[0]["clauses"] = [0.5, 1.25]
        if kind == "e1":
            clips[0] |= {"speech": [0.15, 2.4], "pause": [0.9, 1.7]}
        check = {"turn": 2, "type": "number", "answer": ["三時", "3時"], "distance": "later"}
        items.append({"id": name, "voice": "u183", "clips": clips, "checks": [check] if kind == "facts" else []})
    return {"name": f"{kind}-made", "kind": kind, "group": "dev-voices", "split": split, "variant": "plain"} | {
        "items": items
    }


def written(tmp_path, index):
    clips = {
        one["file"]: np.linspace(-0.5, 0.5, 4800, dtype=np.float32) for item in index["items"] for one in item["clips"]
    }
    sets.write(tmp_path / index["name"], index, clips)
    return tmp_path / index["name"]


@pytest.mark.parametrize("kind", list(sets.CLIPS))
def test_a_set_of_every_kind_as_the_format_has_it_is_accepted(kind):
    sets.check(made(kind))


def wrong(kind, change):
    index = copy.deepcopy(made(kind))
    change(index)
    return index


@pytest.mark.parametrize(
    ("kind", "change", "said"),
    [
        ("e11", lambda index: index.update(kind="e12"), "kind is 'e12'"),
        ("e11", lambda index: index.update(group="emilia"), "group is 'emilia'"),
        ("e11", lambda index: index.update(split="train"), "split is 'train'"),
        ("e11", lambda index: index.pop("variant"), "no name or no variant"),
        ("e11", lambda index: index.update(items=[]), "no items"),
        ("e11", lambda index: index["items"][1].update(id="a-0"), "two items have one id"),
        ("e11", lambda index: index["items"][0].update(voice=""), "no id or voice"),
        ("e11", lambda index: index["items"][0].pop("checks"), "a-0: no clips or no checks"),
        ("e11", lambda index: index["items"][0]["clips"].pop(), "a-0: 4 clips for the kind e11"),
        ("e11", lambda index: index["items"][0]["clips"][1].update(file="clips/a-0-2.wav"), "clip 1 is the file"),
        ("e11", lambda index: index["items"][0]["clips"][0].update(role="answer"), "clip 0: text or role"),
        ("e11", lambda index: index["items"][0]["clips"][0].update(clauses=[1.0]), "clauses are of a monologue alone"),
        ("e2", lambda index: index["items"][0]["clips"][0].update(clauses=[1.5, 0.5]), "clause ends are not in order"),
        ("e2", lambda index: index["items"][0]["clips"][0].update(clauses=[]), "a-0: no monologue"),
        (
            "e4",
            lambda index: index["items"][1]["clips"][1].update(role="question"),
            "a-1: the second clip is no barge-in",
        ),
        ("cer", lambda index: index["items"][0]["clips"][0].update(text=""), "a-0: no reference text"),
        ("facts", lambda index: index["items"][0].update(checks=[]), "a-0: 0 checks for an item of facts"),
        ("facts", lambda index: index["items"][0]["checks"][0].update(turn=3), "a check behind the turn 3"),
        ("facts", lambda index: index["items"][0]["checks"][0].update(type="date"), "type or distance of a check"),
        ("facts", lambda index: index["items"][0]["checks"][0].update(distance="far"), "type or distance of a check"),
        ("facts", lambda index: index["items"][0]["checks"][0].update(answer=[]), "a-0: answer"),
    ],
)
def test_a_wrong_index_is_rejected_with_what_is_wrong(kind, change, said):
    with pytest.raises(ValueError, match=f"set '{kind}-made': .*{said}"):
        sets.check(wrong(kind, change))


def test_a_set_is_read_as_it_was_written_with_the_samples_of_every_clip(tmp_path, used):
    folder = written(tmp_path, made("facts"))
    index = sets.load(folder)
    first = index["items"][0]["clips"][0].pop("pcm")
    assert first.dtype == np.float32 and np.abs(first - np.linspace(-0.5, 0.5, 4800)).max() < 1 / 32768
    assert all("pcm" in one for item in index["items"] for one in item["clips"][1:])
    assert index["items"][0]["checks"] == made("facts")["items"][0]["checks"]
    assert not used.exists()  # a set of dev is read without a record
    with pytest.raises(FileExistsError):
        written(tmp_path, made("facts"))  # a set is written once


def test_a_set_with_a_wrong_index_or_a_clip_of_another_format_is_not_read(tmp_path, monkeypatch):
    folder = written(tmp_path, made("e4"))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    (folder / "index.json").write_text(json.dumps(index | {"kind": "e2"}), encoding="utf-8")
    with pytest.raises(ValueError, match="a-0: 2 clips for the kind e2"):
        sets.load(folder)
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr(sets, "RATE", 16000)
    with pytest.raises(ValueError, match=r"clips/a-0-0.wav: \(1, 2, 24000\), expected mono, 16 bits and 16000 Hz"):
        sets.load(folder)


def test_a_sealed_set_is_read_at_a_gate_alone_and_every_use_is_on_record(tmp_path, used):
    folder = written(tmp_path, made("e11", "sealed"))
    for gate in (None, 2, 3, 5):  # 3 was the gate of release 1, dropped: the evaluation of stage C reads no sealed set
        with pytest.raises(PermissionError, match=r"set 'e11-made' is sealed: it is read at the gate 4 alone"):
            sets.load(folder, gate)
    assert not used.exists()
    assert sets.load(folder, 4, "M7-D5/20261230T000000Z")["split"] == "sealed"
    used_rows = [json.loads(line) for line in used.read_text(encoding="utf-8").splitlines()]
    assert [(one["set"], one["gate"], one["run"]) for one in used_rows] == [("e11-made", 4, "M7-D5/20261230T000000Z")]
    assert all(one["at"].startswith("20") and one["at"].endswith("Z") for one in used_rows)


def test_a_set_is_found_by_its_name_in_the_first_home_that_has_it(tmp_path, monkeypatch):
    monkeypatch.setattr(sets, "HOMES", (str(tmp_path / "runs"), str(tmp_path / "voices")))
    written(tmp_path / "voices", made("e11"))
    assert sets.find("e11-made") == tmp_path / "voices" / "e11-made"
    written(tmp_path / "runs", made("e11"))
    assert sets.find("e11-made") == tmp_path / "runs" / "e11-made"
    assert sets.find("/data/sets/other") == sets.Path("/data/sets/other")  # a folder is taken as it is
    with pytest.raises(FileNotFoundError, match="no set 'e2-made' below"):
        sets.find("e2-made")


def test_a_reply_is_right_when_it_has_one_spelling_in_kanji_or_in_digits_of_any_width():
    for reply in ("五時半です", "5時半です", "５時半です"):
        assert sets.right(reply, ["5時半"]) and sets.right(reply, ["五時半"]) and sets.right(reply, ["５時半"])
    assert sets.right("二十分後です", ["20分"]) and sets.right("20分後です", ["二十分"])
    assert sets.right("三百円です", ["300円"]) and sets.right("三〇〇円です", ["三百円"])
    assert [sets.numbers(text) for text in ("十", "百五", "千二百三十四", "一万二千", "二〇二四年", "零時")] == [
        "10",
        "105",
        "1234",
        "12000",
        "2024年",
        "0時",
    ]
    assert (
        not sets.right("六時半です", ["5時半"])
        and not sets.right("二十五分です", ["20分"])
        and not sets.right("", ["七"])
    )
    assert sets.right("ﾐﾙｸですね", ["ミルク"])  # the fold of `saplex.text.canon` stays


def test_a_reply_is_right_in_katakana_or_in_hiragana():
    assert sets.right("カブキを見に行く予定でしたね。", ["歌舞伎", "かぶき"])
    assert sets.right("ヒャクハチジュウグラム使ったね。", ["百八十", "180", "ひゃくはちじゅう"])
    assert sets.right("そらちゃんですね", ["ソラ"])
    assert not sets.right("カブトムシです", ["かぶき"])


def test_a_numeral_is_not_matched_inside_a_longer_number():
    assert not sets.right("二十メートルくらいでした", ["二メートル", "2メートル", "二", "2"])
    assert not sets.right("十九時です", ["九時", "9時"]) and not sets.right("12個", ["2"])
    assert sets.right("二メートルです", ["二"]) and sets.right("九時〇〇分です", ["九時"])
    assert sets.right("3日目", ["3"])


def test_digits_with_a_kanji_unit_and_thousands_commas_are_one_number():
    texts = ("100万回", "3万円", "1万2千円", "1,500円", "12,000円")
    assert [sets.numbers(text) for text in texts] == ["1000000回", "30000円", "12000円", "1500円", "12000円"]
    assert sets.right("100万回です", ["百万回"]) and sets.right("1,500円です", ["千五百円"])


def test_the_leak_check_reads_the_lengths_of_a_sealed_set_from_its_spans_or_headers_on_record(tmp_path, used):
    run = "M7-C8/20261210T000000Z"
    found, opened = sets.lengths(written(tmp_path, made("e1", "sealed")), run, 0.1)  # the stored spans of speech
    assert [clip["seconds"] for item in found["items"] for clip in item["clips"]] == [[pytest.approx(2.25)] * 2] * 2
    assert opened == 0 and all("pcm" not in clip for item in found["items"] for clip in item["clips"])
    folder = written(tmp_path, made("cer", "sealed"))  # no span: the length of the file less an edge at each end,
    found, opened = sets.lengths(folder, run, 0.025)  # or less none, where the recording left no room for one
    assert [clip["seconds"] for item in found["items"] for clip in item["clips"]] == [pytest.approx([0.15, 0.2])] * 2
    assert opened == 2 and all("pcm" not in clip for item in found["items"] for clip in item["clips"])
    rows = [json.loads(line) for line in used.read_text(encoding="utf-8").splitlines()]
    assert [(one["set"], one["gate"], one["run"]) for one in rows] == [
        ("e1-made", "leak", run),
        ("cer-made", "leak", run),
    ]
    with pytest.raises(PermissionError):  # its audio is still read at the gate 4 alone
        sets.load(folder)
    sets.lengths(written(tmp_path, made("cer", "dev") | {"name": "cer-dev"}), run, 0.025)
    assert len(used.read_text(encoding="utf-8").splitlines()) == 2  # a set of dev leaves no line
